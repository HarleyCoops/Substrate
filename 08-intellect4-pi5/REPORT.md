# Substrate Pi 5 v2 (`08-intellect4-pi5`) Final Report

This report summarizes the completed deliverables, `measured` results, `estimated` on-Pi figures awaiting physical hardware execution by the owner, pitfalls encountered and resolved, and the offline inputs required for Gate 4 (Prime Agent on the Raspberry Pi 5).

Every numerical value in this report is explicitly labeled as `measured` or `estimated`.

---

## 1. Architecture and System Overview

```mermaid
flowchart TD
    subgraph Host["Large Connected Host (Gate 2)"]
        HF["PrimeIntellect/INTELLECT-4-BF16 (42 layers, 256 experts)"] --> CONV["store/convert_intellect4.py"]
        CONV --> GGUF["Oracle GGUF (I4-IQ1S-Q8, 67.76 GB estimated)"]
        GGUF --> PACK["store/pack.py (streaming 4 MiB chunks)"]
        PACK --> STORE["SUBI4ST v1 .store (4 KiB-aligned extents)"]
        STORE --> VER["store/verify.py (per-tensor SHA-256)"]
    end

    subgraph Pi5["Offline Raspberry Pi 5 - 16 GB RAM, 4x Cortex-A76, 1 TB NVMe (Gates 1 & 3)"]
        GGUF --> ORACLE["Pinned llama.cpp i4-oracle (reference only)"]
        STORE --> URING["io_uring + O_DIRECT (mmap/pread64 fallback)"]
        URING --> CACHE["Fixed-Budget LRU Expert Cache (6,656 MiB configured)"]
        STORE --> RES["Resident mmap Shared Weights (4.29 GiB estimated)"]
        CACHE --> ASM["Handwritten ARMv8.2-A + dotprod Assembly Engine (build/intellect4-pi5)"]
        RES --> ASM
        ASM --> SOCK["Unix Socket / Pipe Token-ID Interface + NVMe KV Save/Load"]
    end
```

---

## 2. What Is Complete

| Deliverable | Directory / Files | Status |
|---|---|---|
| Step 0 Primary-Source Verification and Plan | `08-intellect4-pi5/PLAN.md`, `08-intellect4-pi5/.gitignore` | Complete |
| Gate 1 On-Pi Baseline Build, Demand-Paged Measurement, and Runbook | `baseline/build.sh`, `baseline/patch_llama.py`, `baseline/oracle_cli.cpp`, `baseline/measure.py`, `baseline/run.sh`, `baseline/test_measure.py`, `baseline/RUNBOOK.md` | Complete |
| Gate 2 Streaming Expert Store Specification, Converter, Repacker, and Verifier | `store/FORMAT.md`, `store/convert_intellect4.py`, `store/pack.py`, `store/verify.py`, `tests/test_store.py` | Complete |
| Gate 3 Handwritten ARM64 Assembly Engine (Freestanding Linux AArch64 Static ELF, Zero `libc`) | `engine/constants.inc`, `engine/syscalls.S`, `engine/math.S`, `engine/iq_tables.S`, `engine/kernels_q8.S`, `engine/kernels_iq.S`, `engine/hc.S`, `engine/store.S`, `engine/uring.S`, `engine/cache.S`, `engine/router.S`, `engine/attention.S`, `engine/kv_state.S`, `engine/sampler.S`, `engine/main.S`, `Makefile` | Complete |
| Gate 3 Synthetic Tiny Model, NumPy Kernel Unit Tests, and `llama.cpp` Oracle Parity Suite | `tests/make_tiny_intellect4.py`, `tests/iq_tables_ref.py`, `tests/test_kernels.S`, `tests/test_kernels.py`, `tests/test_parity.py` | Complete |
| Gate 3 On-Pi Experiment Harness and Runbook | `pi/experiment.py`, `pi/RUNBOOK.md` | Complete |
| GitHub Actions ARM64 / QEMU Cortex-A76 CI Workflow | `.github/workflows/pi5-v2-intellect4.yml` | Complete |
| Frozen Pi 5 v1 Preservation (`00-engine/inkling2/pi5`) | Untouched (`0` modified files `measured`) | Complete |

---

## 3. What Is Measured

### 3.1 Primary-Source `INTELLECT-4` Architecture and GGUF Audits

| Quantity | Value | Source | Label |
|---|---|---|---|
| Transformer layers (`num_hidden_layers`, excluding MTP layer 42) | `42` | `PrimeIntellect/INTELLECT-4/config.json` | `measured` |
| Hidden size (`hidden_size`) | `4,096` | `PrimeIntellect/INTELLECT-4/config.json` | `measured` |
| Routed experts / active per token / shared experts | `256` / `8` / `1` | `PrimeIntellect/INTELLECT-4/config.json` | `measured` |
| MoE intermediate size / SwiGLU clamp (`swiglu_limit`) | `1,536` / `10.0` | `PrimeIntellect/INTELLECT-4/config.json` | `measured` |
| Token-ID hash-routed layers (`tid2eid`) vs. learned `sqrtsoftplus` layers | `21` (`0..20`) / `21` (`21..41`) | `PrimeIntellect/INTELLECT-4/config.json` | `measured` |
| Attention heads / head dim / partial RoPE dim | `32` / `512` / `64` | `PrimeIntellect/INTELLECT-4/config.json` | `measured` |
| Q-LoRA rank / grouped Output-LoRA (`o_group_count x o_lora_rank`) | `1,024` / `8 x 512` | `PrimeIntellect/INTELLECT-4/config.json` | `measured` |
| 3-tier attention schedule (`0`=SWA, `4`=CSA+LID, `128`=HCA) | `2` SWA (`0, 41`), `34` CSA+LID, `6` HCA (`7, 14, 21, 28, 35, 40`) | `PrimeIntellect/INTELLECT-4/config.json` | `measured` |
| Sliding window / Lightning Indexer (`heads`, `dim`, `topk`) | `512` / `32`, `128`, `64` | `PrimeIntellect/INTELLECT-4/config.json` | `measured` |
| Manifold-Constrained Hyper-Connections (`hc_mult`, Sinkhorn iterations) | `4` streams, `20` iterations | `PrimeIntellect/INTELLECT-4/config.json` | `measured` |
| Vocabulary size / BOS / dual EOS token IDs | `131,072` / `0` / `[1, 128016]` | `PrimeIntellect/INTELLECT-4/config.json` | `measured` |
| `PrimeIntellect/INTELLECT-4-BF16` total size across `54` safetensors shards | `485.81 GB` | Hugging Face repo API | `measured` |
| `AtomicChat/DeepSeek-V4-Flash-0731-GGUF` (`AD-IQ1_M`, 4 shards, 1,328 tensors) | `70.24 GB` | Hugging Face GGUF header parse | `measured` |
| `persadian/DeepSeek-V4-Flash-0731-IQ1_S-XL-GGUF` (truncated at `blk.34`, 1,074 tensors) | `61.54 GB` | Hugging Face GGUF header parse | `measured` |

### 3.2 Handwritten ARM64 Assembly Engine and Verification Suite

| Metric | Value | Verification Command | Label |
|---|---|---|---|
| Handwritten ARMv8.2-A assembly source lines (`engine/` + `tests/test_kernels.S`) | `9,883` lines (`9,059` engine + `824` kernel harness) | `wc -l` | `measured` |
| Freestanding static ELF binary size (`build/intellect4-pi5`) | `156,400` bytes (`152.73 KiB`) | `stat -c %s` | `measured` |
| Dynamic library dependencies (`readelf -d` `NEEDED` entries) | `0` | `make check` | `measured` |
| Non-Cortex-A76 instructions (`i8mm` `smmla`/`ummla`/`usmmla`, `bf16` `bfdot`/`bfmmla`/`bfcvt`, SVE) | `0` | `make check` (`objdump -d`) | `measured` |
| Synthetic 4-layer `INTELLECT-4` GGUF / `SUBI4ST` v1 `.store` size (`145` tensors, `64` expert extents) | `5,982,976` B (`5.71 MiB`) / `6,348,800` B (`6.05 MiB`) | `tests/make_tiny_intellect4.py` | `measured` |
| Gate 1 `baseline/test_measure.py` unit tests | `6 / 6` passed (`0.007 s`) | `make test-measure` | `measured` |
| Gate 2 `tests/test_store.py` pack, SHA-256 verify, 4 KiB alignment, and corruption-rejection tests | `4 / 4` passed (`0.210 s`) | `make test-store` | `measured` |
| Gate 3 `tests/test_kernels.py` NumPy kernel unit tests + 18-register AAPCS64 (`x19-x28`, `d8-d15`) canary checks | `9 / 9` passed (`0.098 s`) | `make test-kernels` | `measured` |
| Gate 3 `tests/test_parity.py` vs. compiled `llama.cpp` (`165d8a2f`) `i4-oracle` | `4 / 4` passed (`1.263 s`) | `make test-parity` | `measured` |
| Output logit `max_abs_diff` vs. `i4-oracle` (`single_bos`, `short_csa_boundary`, `swa_eviction_9`, `csa_lid_topk_18`) | `2.38e-7` to `4.77e-7` | `tests/test_parity.py` | `measured` |
| Output logit `max_abs_diff` vs. `i4-oracle` across 128-token HCA block compression (`hca_block_128`, 132 total steps) | `0.0749` (`100%` greedy token match `[411, 85, 408, 172]`) | `tests/test_parity.py` | `measured` |
| MoE selected expert ID agreement (`--routes` vs. `SUBSTRATE_ROUTES` across `84` `(step, layer)` rows) | `100%` (`84 / 84` exact set match) | `tests/test_parity.py` | `measured` |
| Logit byte difference under forced LRU eviction (`--cache-mib 1`, `>20` evictions vs. `--cache-mib 64`, `0` evictions) across `uring`, `mmap`, and `pread` | `0` bytes (`bit-identical`) | `tests/test_parity.py` | `measured` |
| Mid-sequence NVMe KV + compressor state snapshot (`SAVE_KV` at `pos=10` -> `RESET` -> `LOAD_KV` -> `GEN`) token match | `100%` (`bit-identical` token sequence) | `tests/test_parity.py`, `pi/experiment.py` | `measured` |

---

## 4. What Is Estimated (Pending Owner Execution on Physical Pi 5)

Per project rules, the build agent cannot access the offline Raspberry Pi 5 directly. The following figures are analytical estimates documented in [baseline/RUNBOOK.md](file:///C:/Users/chris/.gemini/antigravity/scratch/Substrate/08-intellect4-pi5/baseline/RUNBOOK.md) and [pi/RUNBOOK.md](file:///C:/Users/chris/.gemini/antigravity/scratch/Substrate/08-intellect4-pi5/pi/RUNBOOK.md) and will be replaced by `measured` JSON values once the owner executes the runbooks on hardware:

| Quantity | Value | Basis | Label |
|---|---|---|---|
| Full 42-layer `INTELLECT-4` `I4-IQ1S-Q8` oracle `.gguf` size | `67.76 GB` (`63.11 GiB`) | Exact tensor parameter count x GGML block byte sizes (`IQ1_S` `w1/w3`, `IQ2_XXS` `w2`, `Q8_0` shared 2D, `F32` 1D/HC/router, `I32` `tid2eid`) | `estimated` |
| Full 42-layer `INTELLECT-4` `SUBI4ST` v1 `.store` size | `67.81 GB` (`63.15 GiB`) | `.gguf` tensor bytes + 4 KiB extent padding across `10,752` expert extents | `estimated` |
| Single `(layer, expert)` extent size (`w1` + `w3` in `IQ1_S`, `w2` in `IQ2_XXS`, 4 KiB aligned) | `6,156,288` B (`5.871 MiB`) | `2 x (4096 x 1536 / 256 x 50) + (1536 x 4096 / 256 x 66)` rounded to `4,096` B | `estimated` |
| Resident shared-weight `mmap` footprint (`embeddings`, `output`, 42x MLA/CSA/HCA/LID/mHC/router/shared-expert) | `4.29 GiB` (`4,393 MiB`) | Sum of non-routed tensor byte sizes | `estimated` |
| Peak total RAM use on 16 GB Pi 5 with `--cache-mib 6656` and `--max-seq 2048` | `11.48 GiB` (`~4.52 GiB` free headroom, `0` swap) | `4.29 GiB` shared + `6.50 GiB` LRU slab + `0.14 GiB` KV/scratch + `0.55 GiB` OS | `estimated` |
| Cold worst-case expert bytes read per token (`42` layers x `8` routed experts, `0%` cache hit) | `1.97 GiB` (`2.12 GB`) | `336 x 6,156,288` bytes | `estimated` |
| Pi 5 steady-state decode latency on PCIe Gen 3 x1 NVMe (`~800 MB/s`, `30-45%` LRU hit rate) | `1.7 - 2.3 s/tok` (`2.6 - 3.4 s/tok` cold) | NVMe `O_DIRECT` bandwidth + 4x Cortex-A76 `sdot` compute (`~75 ms/tok` compute) | `estimated` |
| Pi 5 steady-state decode latency on PCIe Gen 2 x1 NVMe (`~400 MB/s`, `30-45%` LRU hit rate) | `3.2 - 4.4 s/tok` (`5.0 - 6.5 s/tok` cold) | Default Pi 5 Gen 2 x1 PCIe link bandwidth | `estimated` |

---

## 5. What Failed or Required Mitigation During Development

1. **Community `persadian/DeepSeek-V4-Flash-0731-IQ1_S-XL-GGUF` (`61.54 GB` `measured`) Is Truncated**:
   - Parsing its remote GGUF v3 header revealed only `1,074` tensors ending at `blk.34` (`7` full layers missing out of `42`). Loading it fails completeness checks.
   - **Resolution**: Selected `AtomicChat/DeepSeek-V4-Flash-0731-GGUF` (`AD-IQ1_M`, `70.24 GB` `measured`, all `42` layers and `1,328` tensors verified complete) for Gate 1, and defined the `I4-IQ1S-Q8` quantization recipe (`67.76 GB` `estimated`) from `PrimeIntellect/INTELLECT-4-BF16` for Gates 2 and 3.
2. **Upstream `ggml-org/llama.cpp` `main` Lacks `deepseek4` Support**:
   - Neither `ggml-org/llama.cpp` `main` nor `antirez/llama.cpp-deepseek-v4-flash` had merged `LLM_ARCH_DEEPSEEK4` at project start (`HTTP 404` `measured` on the antirez URL).
   - **Resolution**: Pinned commit `165d8a2fefaffe02335ca2c98a225c6b1158b04a` from `ggml-org/llama.cpp` Discussion #22376 / PR #21810 and added `store/convert_intellect4.py` to normalize `INTELLECT-4`'s nested `rope_parameters["compress"]` and `ModelOpt` `MXFP8` scale layout.
3. **Upstream `llama.cpp` Infinite Loop When `head_dim == indexer_head_dim` in Synthetic Models**:
   - In `llama-kv-cache.cpp:318`, `llama_kv_cache` identifies the LID cache using `hparams.n_embd_head_k_full == hparams.indexer_head_size`. When a tiny synthetic test model set both to `64`, `kv_base` entered `while (0 % (2 * n_rot_k) == 0) n_rot_k *= 2;` and hung.
   - **Resolution**: Set `head_dim = 128` and `indexer_head_dim = 64` in `tests/make_tiny_intellect4.py`, matching real `INTELLECT-4`'s structural invariant (`512 != 128` `measured`).
4. **No Physical Pi 5 Hardware Access From Build Host**:
   - Real-hardware Pi 5 NVMe throughput, thermal throttling under sustained `io_uring` `O_DIRECT`, and major-fault telemetry have not yet been measured on physical hardware. Both single-command harnesses (`baseline/run.sh` and `pi/experiment.py`) are ready for offline execution by the owner.

---

## 6. Required Offline Inputs for Gate 4 (Prime Agent on the Pi)

Gate 4 will connect Prime Intellect's `Prime Agent` and `renderers` library to `build/intellect4-pi5` completely offline on the Raspberry Pi 5. Because `build/intellect4-pi5` intentionally keeps a pure token-ID boundary (`token IDs in -> token IDs out`) over `AF_UNIX` (`--socket`) or pipes (`--pipe`), Gate 4 requires the following five offline inputs staged on `/mnt/nvme/intellect4/`:

1. **Offline AArch64 Python Wheelhouse (`/mnt/nvme/intellect4/wheels/`)**:
   - Pre-downloaded `cp311`/`cp312` `manylinux_2_28_aarch64` (or `any`) wheels for Prime Intellect's `renderers` package, `tokenizers` (Hugging Face Rust wheel for `LlamaTokenizerFast`), `jinja2`, and Prime Agent's local tool runtime, installable via `pip install --no-index --find-links=/mnt/nvme/intellect4/wheels ...`.
2. **Frozen `PrimeIntellect/INTELLECT-4` Tokenizer and Harmony Template Bundle (`/mnt/nvme/intellect4/tokenizer/`)**:
   - Exact files from `PrimeIntellect/INTELLECT-4`: `tokenizer.json`, `tokenizer_config.json`, `special_tokens_map.json`, and `chat_template.jinja` (`131,072` vocab size `measured`, BOS `0` `measured`, stop/EOS token IDs `1` and `128016` `<|end|>` `measured`, plus Harmony role/channel/tool delimiter IDs `128000..128023` `measured`).
3. **Socket Shim Configuration Between `renderers` and `build/intellect4-pi5`**:
   - Unix socket endpoint path (e.g., `/run/user/1000/intellect4.sock`) launched with:
     ```bash
     08-intellect4-pi5/build/intellect4-pi5 \
         --store /mnt/nvme/intellect4/intellect-4-i4-iq1s-q8.store \
         --socket /run/user/1000/intellect4.sock \
         --cache-mib 6656 \
         --max-seq 8192
     ```
   - The Python shim encodes each rendered turn delta into token IDs, sends `GEN <max_new> <id0,id1,...>\n`, detokenizes returned IDs through `renderers`, and halts tool-call turns when the engine stops on EOS (`1` or `128016`) or when a tool-call closing token (`<|call|>`) is emitted.
4. **NVMe KV Session Directory (`/mnt/nvme/intellect4/kv-sessions/`)**:
   - Dedicated NVMe directory for `SAVE_KV <path>` and `LOAD_KV <path>` snapshots (`~74 MiB` per `1,024` tokens of 3-tier `FP16` KV + compressor staging `estimated`) so Prime Agent can checkpoint conversation prefixes before running memory-heavy offline tools (compilers, test suites) and resume multi-turn trajectories without re-prefilling earlier turns.
5. **Measured Gate 1 and Gate 3 Hardware JSON Outputs (`pi5-baseline.json` and `pi5-gate3-result.json`)**:
   - Needed to tune `--cache-mib` (e.g., reducing from `6,656 MiB` to `5,632 MiB` if concurrent offline agent tools need an extra `1 GiB` of RAM) and per-turn `--max-seq` timeouts against the Pi 5's actual PCIe Gen 2 / Gen 3 NVMe bandwidth.
