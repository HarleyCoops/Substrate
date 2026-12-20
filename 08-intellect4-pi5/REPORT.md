# Substrate Pi 5 v2 (`08-intellect4-pi5`) Validation Report

The ARM64 engine is a freestanding Linux executable. The tokenizer, renderer, local tools and session manager run in Python. Functional results below use synthetic weights. A full-checkpoint tool turn, native NVMe performance and memory use on a physical Pi remain unverified.

Configuration values are `measured` from the pinned sources and test settings. Hardware projections are `estimated`.

---

## 1. Architecture and System Overview

```mermaid
flowchart TD
    subgraph Host["Large Connected Host (Gate 2)"]
        HF["PrimeIntellect/INTELLECT-4-BF16 (43 layers, 256 experts, measured)"] --> CONV["store/convert_intellect4.py"]
        CONV --> GGUF["Oracle GGUF (I4-IQ1S-Q8, 67.76 GB estimated)"]
        GGUF --> PACK["store/pack.py (streaming 4 MiB chunks)"]
        PACK --> STORE["SUBI4ST v1 .store (4 KiB-aligned extents)"]
        STORE --> VER["store/verify.py (per-tensor SHA-256)"]
    end

    subgraph Pi5["Offline Raspberry Pi 5 - 16 GB RAM, 4x Cortex-A76, 1 TB NVMe (Gates 1 & 3)"]
        GGUF --> ORACLE["Pinned llama.cpp i4-oracle (reference only)"]
        STORE --> URING["io_uring + O_DIRECT (mmap/pread64 fallback)"]
        URING --> CACHE["Fixed-Budget LRU Expert Cache (5,120 MiB initial estimate)"]
        STORE --> RES["Resident mmap Shared Weights (6.85 GiB estimated)"]
        CACHE --> ASM["Handwritten ARMv8.2-A + dotprod Assembly Engine (build/intellect4-pi5)"]
        RES --> ASM
        ASM --> SOCK["Unix Socket / Pipe Token-ID Interface + NVMe KV Save/Load"]
    end
```

---

## 2. Implementation and Test Scope

| Deliverable | Directory / Files | Status |
|---|---|---|
| Step 0 Primary-Source Verification and Plan | `08-intellect4-pi5/PLAN.md`, `08-intellect4-pi5/.gitignore` | Complete |
| Gate 1 On-Pi Baseline Build, Demand-Paged Measurement, and Runbook | `baseline/build.sh`, `baseline/patch_llama.py`, `baseline/oracle_cli.cpp`, `baseline/measure.py`, `baseline/run.sh`, `baseline/test_measure.py`, `baseline/RUNBOOK.md` | Complete |
| Gate 2 Streaming Expert Store Specification, Converter, Repacker, and Verifier | `store/FORMAT.md`, `store/convert_intellect4.py`, `store/pack.py`, `store/verify.py`, `tests/test_store.py` | Synthetic tests only |
| Gate 3 Handwritten ARM64 Assembly Engine (Freestanding Linux AArch64 Static ELF, Zero `libc`) | `engine/constants.inc`, `engine/syscalls.S`, `engine/math.S`, `engine/iq_tables.S`, `engine/kernels_q8.S`, `engine/kernels_iq.S`, `engine/hc.S`, `engine/store.S`, `engine/uring.S`, `engine/cache.S`, `engine/router.S`, `engine/attention.S`, `engine/kv_state.S`, `engine/sampler.S`, `engine/main.S`, `Makefile` | Complete |
| Gate 3 Synthetic Tiny Model, NumPy Kernel Unit Tests, and `llama.cpp` Oracle Parity Suite | `tests/make_tiny_intellect4.py`, `tests/iq_tables_ref.py`, `tests/test_kernels.S`, `tests/test_kernels.py`, `tests/test_parity.py` | Complete |
| Gate 3 On-Pi Experiment Harness and Runbook | `pi/experiment.py`, `pi/RUNBOOK.md` | Complete |
| Gate 4 Engine Residency Steering (`WARM`, `PIN` <= 50% slots, `UNPIN_ALL`, `DUMP_LOGITS`) | `engine/constants.inc`, `engine/cache.S`, `engine/main.S` | Complete |
| Gate 4 Offline `PrimeIntellect-ai/renderers` Bridge, Dual-Horizon Residency Harness, Prime Agent RLM CLI, Staging Script, Plate Plotter, and Runbook | `agent/__init__.py`, `agent/renderer_bridge.py`, `agent/residency_harness.py`, `agent/prime_pi5.py`, `agent/stage_offline.sh`, `agent/plot_plates.py`, `agent/RUNBOOK.md`, `tests/test_gate4_agent.py`, `tests/test_intellect4_renderer.py` | Scripted tool calls verified |
| GitHub Actions ARM64 / QEMU Cortex-A76 CI Workflow | `.github/workflows/pi5-v2-intellect4.yml` | Complete |
| Frozen Pi 5 v1 Preservation (`00-engine/inkling2/pi5`) | Untouched (`0` modified files `measured`) | Complete |

---

## 3. What Is Measured

### 3.1 Primary-Source `INTELLECT-4` Architecture and GGUF Audits

| Quantity | Value | Source | Label |
|---|---|---|---|
| Transformer layers, hidden size, vocabulary | `43`, `4,096`, `129,280` | [Frozen config](https://huggingface.co/PrimeIntellect/INTELLECT-4/blob/443d0b7be99c37a3fd7a7bbdce1fb29ccb8c3a57/config.json) | `measured` |
| Routed experts / active per token / shared | `256` / `6` / `1` | Frozen config | `measured` |
| MoE intermediate size / SwiGLU clamp | `2,048` / `10.0` | Frozen config | `measured` |
| Hash-routed / learned layers | `3` (layers `0..2`) / `40` | Frozen config | `measured` |
| Attention heads / head dim / partial RoPE dim | `64` / `512` / `64` | Frozen config | `measured` |
| Q-LoRA rank / grouped output LoRA | `1,024` / `8 × 1,024` | Frozen config | `measured` |
| SWA / CSA / HCA layers | `2` / `21` / `20` | Frozen config, compress ratios | `measured` |
| Sliding window / indexer heads, dimension, top-k | `128` / `64`, `128`, `512` | Frozen config | `measured` |
| Hyper-connections / Sinkhorn iterations | `4` / `20` | Frozen config | `measured` |
| BOS / stopping IDs | `0` / `1`, `128016` | [Generation config](https://huggingface.co/PrimeIntellect/INTELLECT-4/blob/443d0b7be99c37a3fd7a7bbdce1fb29ccb8c3a57/generation_config.json) | `measured` |
| BF16 source weights | `568.75 GB`, `44` shards | [Checkpoint index audit](PLAN.md) | `measured` |

### 3.2 Handwritten ARM64 Assembly Engine and Verification Suite

The local tests used Cortex-A76 QEMU and a pinned x86-64 reference build. The native Linux AArch64 CI job also passed the offline wheel installation, full-vocabulary fixture and default experiment on [the bridge update](https://github.com/HarleyCoops/Substrate/actions/runs/50635949875/job/156245102547).

| Metric | Value | Verification Command | Label |
|---|---|---|---|
| Handwritten ARMv8.2-A assembly source lines (`engine/` + `tests/test_kernels.S`) | `9,986` lines (`9,162` engine + `824` kernel harness) | `wc -l` | `measured` |
| Freestanding static ELF binary size (`build/intellect4-pi5`) | `159,352` bytes (`155.62 KiB`) | `stat -c %s` | `measured` |
| Dynamic library dependencies (`readelf -d` `NEEDED` entries) | `0` | `make check` | `measured` |
| Disallowed instructions checked by the Makefile (`smmla`/`ummla`/`usmmla`, `bfdot`/`bfmmla`/`bfcvt`) | `0` | `make check` (`objdump -d`) | `measured` |
| Synthetic 4-layer `INTELLECT-4` GGUF / `SUBI4ST` v1 `.store` size (`145` tensors, `64` expert extents) | `5,982,976` B (`5.71 MiB`) / `6,348,800` B (`6.05 MiB`) | `tests/make_tiny_intellect4.py` | `measured` |
| Gate 1 `baseline/test_measure.py` unit tests | `6 / 6` passed (`0.008 s`) | `make test-measure` | `measured` |
| Gate 2 `tests/test_store.py` pack, SHA-256 verify, 4 KiB alignment, and corruption-rejection tests | `4 / 4` passed (`0.397 s`) | `make test-store` | `measured` |
| Gate 3 `tests/test_kernels.py` NumPy kernel unit tests + 18-register AAPCS64 (`x19-x28`, `d8-d15`) canary checks | `9 / 9` passed (`0.109 s`) | `make test-kernels` | `measured` |
| Gate 3 `tests/test_parity.py` vs. compiled `llama.cpp` (`165d8a2f`) `i4-oracle` | `4 / 4` passed (`8.149 s`) | `make test-parity` | `measured` |
| Output logit `max_abs_diff` vs. `i4-oracle` (`single_bos`, `short_csa_boundary`, `swa_eviction_10`, `csa_lid_topk_18`) | `2.38e-7` to `4.77e-7` | `tests/test_parity.py` | `measured` |
| Output logit `max_abs_diff` vs. `i4-oracle` across 128-token HCA block compression (`hca_block_128`, 131 forwarded positions) | `0.0701` (`100%` greedy token match `[411, 85, 408, 172]`) | `tests/test_parity.py` | `measured` |
| MoE selected expert ID agreement (`--routes` vs. `SUBSTRATE_ROUTES` across `84` `(step, layer)` rows) | `100%` (`84 / 84` exact set match) | `tests/test_parity.py` | `measured` |
| Logit byte difference under forced LRU eviction (`--cache-mib 1`, `>20` evictions vs. `--cache-mib 64`, `0` evictions) across `auto`, `mmap`, and `pread` under QEMU | `0` bytes (`bit-identical`) | `tests/test_parity.py` | `measured` |
| Mid-sequence file-backed KV + compressor state snapshot (`SAVE_KV` at `pos=10` -> `RESET` -> `LOAD_KV` -> `GEN`) token match | `100%` (`bit-identical` token sequence) | `tests/test_parity.py`, `pi/experiment.py` | `measured` |
| Gate 4 `tests/test_gate4_agent.py` residency steering, `renderers` bridge, multi-turn RLM loop, KV snapshot resume, and plate generation suite | `4 / 4` passed (`35.181 s`) | `make test-agent` | `measured` |
| `WARM` / `PIN` (`50%` slot cap: `11 / 23` slots on `1 MiB` slab) / `UNPIN_ALL` logit byte difference and greedy token agreement vs. unsteered cold LRU | `0` bytes (`100%` identical greedy token IDs) | `tests/test_gate4_agent.py` | `measured` |
| Live `GEN 1` token-by-token suffix streaming (`full_ids[cur_pos:]`) agreement vs. one-shot batch `GEN N` | `100%` identical token IDs (`0` re-tokenized prefix tokens) | `tests/test_gate4_agent.py` | `measured` |
| `SUBI4ST` binary-descriptor `tid2eid` lookahead (`StoreHashLookahead`) agreement vs. assembly `--routes` CSV on hash-routed layers | `100%` exact `(layer, expert)` brick set match | `tests/test_gate4_agent.py` | `measured` |
| Offline native-format tests, including scripted calls with a full-vocabulary tiny store and ARM64 socket | `2 / 2` passed | `make test-renderer` with frozen assets under Cortex-A76 QEMU | `measured` |
| System-and-tools prefix used for KV restore | `353` IDs | Agent defaults and staged tokenizer | `measured` |

### Additional parity checks

The steering comparison holds the model and arithmetic constant. Comparing the assembly engine to a separate x86-64 llama.cpp build is a different test. The following results were reproduced before and after the bridge change with the pinned reference, sequential prefill, seed `20260417` and FP16 KV (`measured`).

| Probe | ARM64 engine under QEMU | x86-64 reference | Label |
|---|---|---|---|
| `pi/experiment.py` prompt `prompt_swa_9`, first five samples | `25,81,384,399,478` | `25,466,156,116,173` | `measured` |
| `tests/test_parity.py` prompt `hca_block_128`, extended by one sample | `411,85,408,172,156` | `411,85,408,172,298` | `measured` |

For the longer prompt the first differing expert set occurs at zero-based position `70`, layer `2` (`measured`). The checked-in test compares the first `4` samples (`measured`). The cause of the longer-run discrepancy remains open.

## 4. Pi Memory and I/O Projections

| Quantity | Value | Basis | Label |
|---|---|---|---|
| Full oracle GGUF / store | `67.76 GB` / `67.81 GB` | [Quantization plan](PLAN.md), subject to conversion and packing | `estimated` |
| One routed expert | `5,439,488 B` (`5.1875 MiB`) | `4096 × 2048 / 256 × (50 + 50 + 66)` | `estimated` |
| Active shared trunk | `6.85 GiB` | Demand-paged embeddings and shared weights per [PLAN.md](PLAN.md) | `estimated` |
| Initial expert slab | `5 GiB` | `--cache-mib 5120` in the runbook, about `986` slots | `estimated` |
| All-miss expert reads per token | `1,403,387,904 B` | `43 × 6 × 5,439,488` | `estimated` |
| Cold read time alone | `1.75 s` at `800 MB/s`, `3.51 s` at `400 MB/s` | Excludes compute, queue and tool overhead | `estimated` |

## 5. Conversion and Validation Limits

The pinned llama.cpp converter imports the DeepSeek implementation from `conversion.deepseek` and requires the model subclass to declare its architecture. The [offline converter smoke test](tests/check_converter.py) with `2` experts produced `3` correctly stacked expert projections, an integer routing table and a normalization tensor (`measured`). Full-model quantization requires a calibrated importance matrix. See the [conversion runbook](pi/RUNBOOK.md) for the host requirements.

## 6. Offline Prime Agent

The [agent runbook](agent/RUNBOOK.md) covers staging, isolated Python execution, session capture and plate generation. Only tokenizer and wheel downloads require the connected workstation. Runtime uses local files and the engine's Unix socket.

The renderer uses untagged reasoning and a `<｜user｜>` block for visible answers. It parses and validates all tool calls when a complete `<｜return｜>` arrives. Before forwarding a suffix, the streamer checks the engine position and committed IDs against the saved prompt and original samples. This includes the pending sample exactly once. System snapshots stop before the first user block.

The harness looks up exact hash routes before prefill and scores observed routes over `256` and `65,536` positions (`measured` configuration). It sends `WARM` and `PIN` during tool and idle windows. The physical NVMe restore target of `< 0.35 s` is `estimated`. Measure both cold and warm restore times, total read traffic, elapsed time, available RAM and swap before publishing device results.
