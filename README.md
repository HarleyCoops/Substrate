# Substrate

From handwritten ARM64 assembly to autonomous local agents: running **Prime Intellect's 284.33B-parameter `INTELLECT-4`** completely offline on a **16 GB Raspberry Pi 5** backed by a **1 TB external NVMe SSD**, with **zero GPU, zero cloud inference APIs, zero `libc`, and behavior-adaptive RAM residency**.

[Pi 5 v2 Architecture Plan](08-intellect4-pi5/PLAN.md) · [`SUBI4ST` Expert Store Spec](08-intellect4-pi5/store/FORMAT.md) · [Pi 5 Baseline Runbook](08-intellect4-pi5/baseline/RUNBOOK.md) · [Early Hardware Proof (`Inkling 2 Mini`)](#early-hardware-proof-thinking-machines-inkling-2-mini-frozen-v1) · [Hugging Face Companion](https://huggingface.co/HarleyCooper/Substrate-Pi5)

![Live Pi server and Hermes session. The model called multiply with 17 and 23, returned 391 and recalled both inputs on the next turn.](assets/pi5-hermes.png)

*Local inference and multi-turn tool execution on a 16 GB Raspberry Pi 5: the terminal is on the laptop; every weight fetch, router score, and generated token executes locally off the Pi's NVMe SSD.*

---

## Why `INTELLECT-4`'s MoE Architecture Makes Custom Inference Easier When You Divide Weight Storage

Trying to run a monolithic `284.33B`-parameter **dense** checkpoint (`~67.76 GB` / `63.11 GiB` quantized, estimated) on a `16.00 GiB` (measured) device is an engineering nightmare: every single matrix multiply overflows physical RAM, every token must stream over `50 GB` (estimated) off flash (`~70` to `85 s/token` of raw PCIe Gen 3 x1 I/O alone, estimated) with a `0%` LRU cache hit rate, and kernels stall mid-loop waiting on OS page faults.

[**Prime Intellect's `INTELLECT-4`**](https://huggingface.co/PrimeIntellect/INTELLECT-4) ([`INTELLECT-4-BF16`](https://huggingface.co/PrimeIntellect/INTELLECT-4-BF16) — `284,332,230,231` total parameters, `568.75 GB` in `BF16`, `296.28 GB` in `MXFP8`, all measured) flips that problem on its head. Once you **stop treating the checkpoint as one undifferentiated `mmap()` blob** and instead **divide weight storage along the MoE boundary across RAM and NVMe**, writing a freestanding handwritten ARM64 assembly engine (`08-intellect4-pi5/`) becomes dramatically simpler and cleaner:

```mermaid
flowchart TB
    subgraph GGUF["Monolithic GGUF via Raw OS mmap() (Why Naive Paging Thrash Happens)"]
        G1["w1 (gate_exps), w3 (up_exps), w2 (down_exps) scattered gigabytes apart"] --> G2["3 separate page-fault stalls per expert mid-matmul"]
        G2 --> G3["Streaming experts share Linux page cache with shared attention & routers -> evicts hot trunk"]
    end

    subgraph SUB["Substrate Divided Memory Architecture (SUBI4ST + 16.00 GiB Pi 5 RAM)"]
        T1["Tier 1 · Pinned Shared Trunk in RAM (~6.85 GiB, estimated) · 7.31B params = 2.57% of model (measured)"]
        T2["Tier 2 · 11,008 Identical Expert Bricks on NVMe (~59.88 GB, estimated) · 277.03B params = 97.43% of model (measured)"]
        T3["Tier 3 · Fixed 1,282-Slot O_DIRECT RAM Slab (6.50 GiB, estimated) · 5.1875 MiB = 1,328 pages per brick (estimated)"]
        T4["Tier 4 · Single-KV-Head Compressed Context (~0.25 GiB @ 4K ctx, estimated) · SWA + 4:1 CSA + 128:1 HCA"]
        T2 -->|"1 contiguous io_uring DMA per missed expert (6 of 256 active/layer, measured)"| T3
        T1 --> K["Freestanding ARMv8.2-A NEON + sdot Kernels · 100% RAM-to-Register Loops, Zero Mid-Kernel Faults"]
        T3 --> K
        T4 --> K
    end
```

### Five Reasons Dividing MoE Weight Storage Simplifies Custom Assembly

1. **Every Complex Operator Lives 100% Permanently in RAM (`Tier 1: ~6.85 GiB`, estimated)**:
   - Only `7,306,839,639` parameters (`7.31B`, or **`2.57%` of the model** — measured) belong to the always-active shared trunk: Q/KV/O-LoRA attention, `4`-stream `20`-iteration Sinkhorn Hyper-Connections (`hc_mult = 4`, measured), `CSA`/`HCA` token compressors, the `64`-head Walsh-Hadamard Lightning Indexer (`top-512`, measured), router gates, `tid2eid` lookup tables, and the `1` shared expert per layer (`ffn_shexp`).
   - Kept in `Q8_0` and `F32`, that entire shared trunk fits permanently inside `~6.85 GiB` of RAM (estimated; `~3.70 GiB` estimated with optional `Q4_0` shared 2D projections). **None of those complex operators ever touch disk I/O or handle asynchronous page faults** — their assembly routines are pure, linear pointer-to-register math running at LPDDR4X memory speed (`~15` to `20 GB/s`, estimated).
2. **97.43% of the Model Collapses into `11,008` Identical, Self-Contained `5.1875 MiB` Bricks (`Tier 2 -> Tier 3`)**:
   - The remaining `277,025,390,592` parameters (`277.03B`, measured) are `43` layers x `256` routed experts = `11,008` structurally identical SwiGLU blocks, of which only **`6` per layer (`2.34%`, measured)** fire on a token (`13.80B` total active parameters per token — measured).
   - In standard GGUF, a single expert's `w1`, `w3`, and `w2` matrices sit in three separate multi-gigabyte tensors, causing scattered seeks. [`store/pack.py`](08-intellect4-pi5/store/pack.py) repacks each `(layer, expert)` triplet byte-for-byte (`[w1 (IQ1_S) | w3 (IQ1_S) | w2 (IQ2_XXS)]`) into **one contiguous `5,439,488`-byte (`5.1875 MiB` = exact `1,328` x `4 KiB` pages, `0` bytes padding — estimated) [`SUBI4ST`](08-intellect4-pi5/store/FORMAT.md) extent**.
3. **Zero `malloc`, Zero Fragmentation, and `O(1)` Assembly Addressing**:
   - Because all `11,008` (measured) expert bricks have the exact same byte length (`5,439,488` B, estimated), the freestanding engine needs **no dynamic heap allocator and no variable-size eviction logic** in assembly.
   - `engine/cache.S` manages a flat `6.50 GiB` (`1,282`-slot, estimated) `MAP_ANONYMOUS` slab where every slot is `5,439,488` bytes, resolving any `(layer, expert)` NVMe address in one multiply-add (`experts_offset + (layer * 256 + expert) * 5439488`) and transferring misses via `io_uring` + `O_DIRECT` without polluting the Linux page cache or evicting `Tier 1`.
4. **Compute Only Launches on Complete RAM-Resident Bricks (Zero Mid-Kernel I/O Stalls)**:
   - Layers `0..2` (`num_hash_layers = 3`, measured) select their `6` experts from a static `[129280, 6]` `I32` `tid2eid` table (`8.88 MiB` in RAM, measured), letting `uring.S` prefetch all `18` early-layer bricks **before layer `0` even starts**.
   - Layers `3..42` (`40` learned `sqrtsoftplus` layers, measured) submit `io_uring` reads for any of the `6` selected bricks missing from the `1,282`-slot slab **before** evaluating the resident shared expert (`ffn_shexp`), overlapping PCIe NVMe DMA (`~800 MB/s` on PCIe Gen 3 x1, estimated) with Cortex-A76 NEON `sdot` compute. By the time `gemv_iq1_s_q8_1` and `gemv_iq2_xxs_q8_1` run, all `6` bricks sit contiguously in RAM.
5. **Single-Head Compressed Context Isolates Conversation Growth (`Tier 4: ~0.25 GiB`, estimated)**:
   - Standard multi-head KV caches balloon with sequence length and squeeze out weight caches. `INTELLECT-4` shares **`1` `512`-dim KV vector (`K == V`, measured)** compressed via a `128`-token sliding window (`layers 0, 1`), `4:1` CSA (`21` even layers), and `128:1` HCA (`20` odd layers — all measured), keeping the entire `4,096`-token state + `4`-stream mHC scratch inside `~0.25 GiB` (estimated) and leaving `~1.50 GiB` for Linux plus `~0.90 GiB` free safety headroom inside `16.00 GiB` (measured).

| Pi 5 Memory / Storage Tier | Physical Device | Capacity / Footprint | What Lives There & Why It Simplifies Inference |
| --- | --- | ---: | --- |
| **Backing Expert Store** | `1 TB` PCIe x1 NVMe SSD | `~67.76 GB` / `63.11 GiB` (estimated) | Complete [`SUBI4ST`](08-intellect4-pi5/store/FORMAT.md) single-file store (`< 7%` of `1 TB` drive — estimated), SHA-256 verified byte-for-byte against the reference `llama.cpp` oracle GGUF. |
| **Tier 1 — Pinned Shared Trunk** | Pi 5 LPDDR4X RAM | `~6.85 GiB` (estimated) | All `43` layers of attention, Sinkhorn mHC, compressors, Lightning Indexers, routers, `tid2eid`, and shared experts (`7.31B` params — measured). Always hot; zero disk I/O. |
| **Tier 2/3 — Fixed Expert Slab** | NVMe -> LPDDR4X RAM | `6.50 GiB` (`1,282` bricks, estimated) | Uniform `5.1875 MiB` (`1,328`-page, estimated) `(layer, expert)` slots populated via `io_uring` `O_DIRECT`. Worst-case cold token reads `<= 1.31 GiB` (`258` bricks, estimated); decode target `~2.0` to `4.8 s/token` on PCIe Gen 3 x1 (estimated). |
| **Tier 4 — Compressed Context** | LPDDR4X RAM <-> NVMe | `~0.25 GiB` @ `4,096` ctx (estimated) | Single-head SWA + `4:1` CSA + `128:1` HCA + LID caches; `SAVE_KV` / `LOAD_KV` snapshots dump or restore full `4,096`-token state in `< 0.35 s` (estimated). |
| **Kernel + Free Safety Margin** | Pi 5 LPDDR4X RAM | `~2.40 GiB` (`1.50 + 0.90`, estimated) | Linux AArch64 kernel, `io_uring` SQ/CQ rings, and free headroom preventing OOM or swap thrashing inside `16.00 GiB` (measured). |

---

## Closed-Loop Harness Adaptation: Steering Divided Memory from User Behavior

Dividing memory into explicit tiers unlocks something an opaque OS page cache cannot do: **the agent harness can observe live routing and user behavior, then actively reshape which expert bricks and KV states sit in RAM**.

Slow local inference has a distinct physical cadence. Multi-minute model generation phases alternate with tool executions, file reads, and user reading/typing pauses (`Plate V`), while a concentrated subset of `(layer, expert)` bricks recurs across related turns (`Plate VI`):

![One question, three phases on the Pi 5: 74.36 seconds model-to-tool, 2.09 seconds GitHub lookup, and 217.48 seconds model reply.](assets/pi5-phases.png)

![Top five layer and expert pairs in rank order across runs, with repeated pairs highlighted in red.](assets/pi5-experts.png)

*Measured Pi 5 execution cadence (`Plate V`, `293.93 s` across `454` positions) and recurring `(layer, expert)` rankings (`Plate VI`, rolling profile estimates). Because routing math (`Tier 1`) and brick residency (`Tier 3`) are decoupled, steering the cache changes latency and SSD reads while keeping greedy logits and token IDs `100%` bit-identical.*

```mermaid
flowchart LR
    BEHAV["User & Agent Behavior · Active File Type, Tool Call, Prompt Mode, Idle Window"] --> HARN["Adaptive Python Harness · Per-Mode Brick Profiles + KV Snapshot Manager"]
    ENG["Freestanding ARM64 Engine · 1,282-Brick Slab + 0.25 GiB KV Tier (estimated)"] -->|"Live Route CSV (layer, pos, e0..e5) + /proc/diskstats Bytes"| HARN
    HARN -->|"1. WARM / PIN top (layer, expert) bricks during tool & user pauses"| DMA["io_uring O_DIRECT · ~800 MB/s PCIe Gen 3 x1 (estimated)"]
    DMA --> ENG
    HARN -->|"2. SAVE_KV / LOAD_KV workspace prefix (< 0.35 s, estimated)"| SNAP["NVMe Context Snapshots · < 0.25 GiB @ 4K ctx (estimated)"]
    SNAP --> ENG
```

1. **Workflow-Clustered Brick Profiles (`profile_<mode>.json`)**: Extending v1's two-horizon rolling profiler ([`00-engine/inkling2/pi5/live.py`](00-engine/inkling2/pi5/live.py), `256`- and `65,536`-position half-lives — measured), the harness clusters observed `(layer, pos, e0..e5)` traces by user activity (Python RLM coding, shell diagnostics, JSON tool calls, prose Q&A) and pre-stages the matching `(layer, expert)` bricks on mode switch.
2. **Free-Window NVMe Prefetching During Tool Runs and User Think-Time**: While external tools execute or the user reads output and types a follow-up, CPU cores and PCIe Gen 3 x1 bandwidth (`~800 MB/s`, estimated) sit completely idle. Just `2.0 seconds` (estimated) of pause time streams `~300` predicted `5.1875 MiB` (estimated) bricks (`~1.52 GiB`, estimated) into cold slab slots before the next prompt arrives.
3. **Segmented Pinning Inside the `1,282`-Brick Slab**: A `1`-bit protected tier pins the user's highest-hit habitual `(layer, expert)` bricks (`256` to `512` slots = `1.30` to `2.59 GiB`, estimated) so pasting a noisy log cannot flush core syntax and reasoning bricks, while `770` to `1,026` dynamic LRU slots (`3.91` to `5.20 GiB`, estimated) absorb transient misses.
4. **Incremental `tid2eid` Staging and Sub-Second `SAVE_KV` / `LOAD_KV` Swaps**: Tokenizing incoming user text or tool stdout immediately reveals `100%` of layers `0..2` (`3` hash-routed layers, measured) via `tid2eid` before `PROMPT` dispatch, while `LOAD_KV` swaps pre-computed `4,096`-token project prefixes (`< 0.25 GiB`, estimated) from NVMe into `Tier 4` in **`< 0.35 seconds` (estimated)** — bypassing minutes of prompt prefill I/O.

---

## Production Rollout Gates & Tooling ([`08-intellect4-pi5/`](08-intellect4-pi5/PLAN.md))

All v2 components are designed for air-gapped on-Pi verification (one command returning one JSON telemetry report per hardware gate) paired with deterministic tiny-model parity tests under `qemu-aarch64` / ARM64 CI:

| Gate | Tooling & Specs in `08-intellect4-pi5/` | Verification Contract |
| --- | --- | --- |
| **Step 0 — Architecture & Memory Plan** | [`PLAN.md`](08-intellect4-pi5/PLAN.md) | Primary-source verification of `INTELLECT-4` (`43` layers, `284.33B` total / `13.80B` active — measured), converter patches, rejection of incomplete community shard `persadian/DeepSeek-V4-Flash-IQ1_S-XL` (`61.54 GB`, missing layers `35..42` — measured), and `16.00 GiB` tiered RAM budget. |
| **Gate 1 — On-Pi Demand-Paged Baseline** | [`baseline/RUNBOOK.md`](08-intellect4-pi5/baseline/RUNBOOK.md) · [`baseline/build.sh`](08-intellect4-pi5/baseline/build.sh) · [`baseline/measure.py`](08-intellect4-pi5/baseline/measure.py) · [`baseline/run.sh`](08-intellect4-pi5/baseline/run.sh) | Builds pinned CPU-only `llama.cpp` (`165d8a2f`, `armv8.2-a+dotprod`) offline with whole-file prefetch disabled; records greedy token IDs, prompt/decode `s/tok`, major faults, `/proc/diskstats` NVMe read bytes, peak RSS, swap delta, and PCIe link speed into `baseline.json`. |
| **Gate 2 — Converter & `SUBI4ST` Packer** | [`store/FORMAT.md`](08-intellect4-pi5/store/FORMAT.md) · [`store/convert_intellect4.py`](08-intellect4-pi5/store/convert_intellect4.py) · [`store/pack.py`](08-intellect4-pi5/store/pack.py) · [`store/verify.py`](08-intellect4-pi5/store/verify.py) · [`tests/test_store.py`](08-intellect4-pi5/tests/test_store.py) | Converts `INTELLECT-4-BF16` (`rope_parameters["compress"]` YaRN + `BF16`/`MXFP8` expert stacking) and stream-repacks (`<= 64 MiB` buffer — estimated) byte-identical quantized weights into `Tier 1` shared tensors and `11,008` `4 KiB`-aligned `Tier 2` expert bricks with SHA-256 verification. |
| **Gate 3 — Freestanding ARM64 Engine** | `engine/*.S` · [`tests/make_tiny_intellect4.py`](08-intellect4-pi5/tests/make_tiny_intellect4.py) · `pi/experiment.py` · `pi/RUNBOOK.md` | Freestanding static ELF (`0` `libc`, verified via `readelf -d`) implementing `IQ1_S`, `IQ2_XXS`, and `Q8_0` NEON + `sdot` kernels, `20`-step Sinkhorn mHC, SWA/CSA/HCA + Lightning Indexer, `io_uring` `O_DIRECT` slab cache, `SAVE_KV`/`LOAD_KV`, NumPy kernel tests, and `100%` greedy token parity (`PASS token agreement`). |

---

## Early Hardware Proof: Thinking Machines' Inkling 2 Mini (Frozen v1)

Before redesigning the entire runtime into freestanding ARM64 assembly and `SUBI4ST` expert bricks for `INTELLECT-4`, Substrate v1 ([`00-engine/inkling2/pi5/`](00-engine/inkling2/pi5/README.md), frozen baseline) validated local NVMe-backed MoE inference and router observation on the same 16 GB Raspberry Pi 5 + 1 TB Lexar NVMe SSD using [Thinking Machines' `Inkling 2 Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (`10.32 GB` `IQ2_XXS` GGUF — measured):

- **Deterministic cross-platform smoke test (December 15, 2026)**: Two Cortex-A76 CPU workers running [`00-engine/inkling2/pi5/build.sh`](00-engine/inkling2/pi5/build.sh) (custom `llama.cpp` with whole-file prefetch disabled via [`install.py`](00-engine/inkling2/pi5/install.py) and ARM64 `48`-visit recurrent layer scheduling + BPE merges in [`mini_arm64.S`](00-engine/inkling2/snapdragon/mini_arm64.S)) generated ` Ottawa. The` (`[220, 37429, 13, 149917]` — measured) on `"The capital of Canada is"`, matching the Snapdragon X Elite reference token-for-token.
- **Offline multi-turn tool execution**: Paired with [Hermes Agent](https://github.com/NousResearch/hermes-agent) over an SSH tunnel, the Pi completed multi-turn arithmetic (`17 * 23 = 391` and input recall in `assets/pi5-hermes.png`), single-repo push verification (`293.93 s` across `454` evaluated positions — measured), and a two-repository timestamp diff (`728.11 s` across `1,018` positions and `390,912` routed expert selections — measured in [`assets/pi5-github-phases.json`](assets/pi5-github-phases.json)).
- **First closed-loop residency test**: Observing `10` positions on a France prompt ([`assets/pi5-first-run.json`](assets/pi5-first-run.json)) selected `46` of `3,072` physical expert sets under a `128 MiB` `POSIX_FADV_WILLNEED` budget ([`residency.py`](00-engine/inkling2/pi5/residency.py)), covering `21.93%` of Canada selections (measured) with identical routes and tokens (`PASS token and observed route agreement`). Controlled `312`-prompt follow-up traces (`16,866` positions — measured) in [`00-engine/inkling2/e124/`](00-engine/inkling2/e124/README.md) ([`assets/Expert-124.png`](assets/Expert-124.png)) showed `42.395%` pass-aware coverage across repeated layers (`56.249%` in Layer `17` — measured), directly motivating v2's dedicated `O_DIRECT` expert slab.

<details>
<summary>Reproduce the frozen Pi 5 v1 Inkling 2 Mini smoke test & explore earlier platforms</summary>

Place `Inkling-2-Mini-IQ2_XXS.gguf` ([`bartowski/Inkling-2-Mini-GGUF`](https://huggingface.co/bartowski/Inkling-2-Mini-GGUF)) on the Pi's NVMe drive and run from [`00-engine/inkling2/pi5/`](00-engine/inkling2/pi5/README.md):

```bash
set -e
umask 077
model="$HOME/substrate-pi5/Inkling-2-Mini-IQ2_XXS.gguf"
echo "bd4eb9ded7cabdafe9d94051fb75df947a75086f0575e09f69e61971e9029432  $model" | sha256sum -c -
bash build.sh "$HOME/substrate-pi5/bin"
python3 experiment.py --server "$HOME/substrate-pi5/bin/inkling-pi5" --model "$model" --learn --mib 128
```

![Inkling IQ2_XXS at 30% during the SSH transfer to the Pi NVMe](assets/pi5-transfer.png)

- **Pi 5 v1 guide & `systemd` service**: [`00-engine/inkling2/pi5/README.md`](00-engine/inkling2/pi5/README.md) · [Frozen v1 commit](https://github.com/HarleyCoops/Substrate/tree/0623d3b99d165e83fd046dfc883269f6a93b167b) · [Deployed ARM64 build](https://github.com/HarleyCoops/Substrate/actions/runs/49553556723)
- **Layer 17, Expert 124 routing study**: [`00-engine/inkling2/e124/README.md`](00-engine/inkling2/e124/README.md) · [Colab routing notebook](https://colab.research.google.com/github/HarleyCoops/Substrate/blob/main/00-engine/inkling2/e124/Expert124.ipynb)
- **Other platforms in this repo**: [Windows ARM64 + Snapdragon Adreno OpenCL](00-engine/inkling2/snapdragon/README.md) · [Hermes on NVIDIA L4 (`COLAB.md`)](COLAB.md) · [L4 stock comparison (`L4-results.md`)](L4-results.md) · [Freestanding `llm.asm` upstream phases (`01`–`07`, `UPSTREAM.md`)](UPSTREAM.md)

</details>

---

## Credits

Substrate began as a fork of [alesha-pro/llm.asm](https://github.com/alesha-pro/llm.asm) ([`UPSTREAM.md`](UPSTREAM.md)). Following the early Pi 5 v1 NVMe proof on [Thinking Machines' `Inkling 2 Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) with [llama.cpp](https://github.com/ggml-org/llama.cpp) and [Hermes Agent](https://github.com/NousResearch/hermes-agent), Pi 5 v2 ([`08-intellect4-pi5/`](08-intellect4-pi5/PLAN.md)) rebuilds local NVMe-streamed MoE inference from scratch in freestanding ARM64 assembly for [Prime Intellect's `INTELLECT-4`](https://huggingface.co/PrimeIntellect/INTELLECT-4).
