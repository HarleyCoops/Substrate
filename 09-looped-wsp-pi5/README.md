# `09-looped-wsp-pi5` · Substrate Freestanding ARM64 Engine for Looped Weight-Space Programming

A from-scratch, freestanding, zero-`libc` ARMv8.2-A assembly inference engine (`wsp-pi5`, **42,112 bytes** static ELF, **3,812 lines** of `.S` / `.inc`) and custom sparse binary container (`SUBWSP1` v1) applying the Substrate Pi 5 engine architecture ([`08-intellect4-pi5`](../08-intellect4-pi5/)) to **Looped Weight-Space Programming: LLM-Written Transformers for Long Algorithmic Reasoning** ([arXiv:2612.41432](https://arxiv.org/abs/2612.41432), [`mbzuai-oryx/LoopedWSP`](https://github.com/mbzuai-oryx/LoopedWSP)).

One 42 KiB ARM64 binary executes **both** LoopedWSP model families (`networks/` and `more_networks/`) natively on a **Raspberry Pi 5** (4x Cortex-A76, ARMv8.2-A + NEON, zero `libc`, zero `libm`, zero dynamic sections) with full IEEE-754 binary64 (`f64`) precision, exact fixed-point early stopping, per-loop neural hidden-state trace capture, and live Section 8 **Weight-Space Surgery** without retraining.

<p align="center">
  <img src="assets/maze-wave-pi5.gif" width="76%" alt="Animated 30x30 Maze-Hard neural hidden-state BFS wave (cyan, dims 7-9) expanding from Goal G to Start S and pointer-traced shortest path (orange, dim 14) filling itself in across 150 loops on Raspberry Pi 5 ARM64 assembly (wsp-pi5).">
</p>

*Real per-loop neural hidden-state capture (`--trace-frames`) from `build/wsp-pi5` on Raspberry Pi 5 (`432.8 ms` measured, early-stopped at loop `150 / 1,800`, `28 KiB` sparse store with `922` nonzeros). Cyan cells show the transformer's internal distance-mod-3 BFS wavefront (residual dims `7–9`) expanding from Goal `G` until reaching Start `S` at loop `74`; orange cells show the pointer-traced shortest path (dim `14`) filling itself in back to `G`.*

<p align="center">
  <img src="assets/maze-wave-progression.png" width="100%" alt="Five-panel progression strip of 30x30 Maze-Hard at loops 0, 38, 74, 112, and 150 captured from wsp-pi5 on Raspberry Pi 5.">
</p>

```mermaid
flowchart LR
    SRC["LoopedWSP .npz + .json<br/>(networks/ & more_networks/)"] --> PACK["store/pack.py + verify.py<br/>(CSR/CSC FP64 Sparse Repack)"]
    SRC --> SURG["store/surgery.py<br/>(4, 6, 72-weight edits)"]
    SURG --> STORE
    PACK --> STORE["SUBWSP1 v1 (.wsp)<br/>4 KiB-Aligned Binary Store"]
    STORE --> ENG["build/wsp-pi5 (42,112 B)<br/>Freestanding ARMv8.2-A ELF<br/>Zero libc · Native FP64 NEON"]
    ENG --> OUT["Exact Verified Answers<br/>+ --trace-frames Replay<br/>+ JSON Telemetry"]
    ENG --> SRV["pi/server.py (HTTP API + UI)<br/>Live Pi 5 Demo & rfp-gym Toolset"]
```

---

## Why LoopedWSP Fits Substrate

1. **Zero-`libc` Freestanding ARMv8.2-A Execution**: Reuses Substrate's direct Linux AArch64 `svc #0` syscall layer, overflow-safe 64-bit store validator, AAPCS64 18-register (`x19-x28`, `d8-d15`) canary kernel harness, and `readelf -d` / `objdump -d` static ISA gates.
2. **True 0.5-ULP IEEE-754 FP64 Precision**: LoopedWSP attention scores reach `1e13` and weights reach `2e10` (`web_of_lies`, `shuffled_objects`, `clrs_mst_prim`), where FP32 loses mantissa precision and breaks snapping margins. `engine/math.S` implements Cody-Waite `LN2_HI`/`LN2_LO` range reduction with a degree-13 Horner polynomial and exact underflow (`<= -708.3964 -> +0.0`) matching NumPy `np.exp` to `< 1e-15` relative error.
3. **Exploiting 95%–99.97% Structural Sparsity + ReLU Gating**:
   - All embedding tables are packed as row-sparse CSR (`store/FORMAT.md`).
   - All linear projections (`Wq`, `Wk`, `Wv`, `Wo`, `W_out`) execute via 2-token unrolled CSC FP64 SpMM (`engine/kernels_sp.S`), skipping empty columns and halving weight/index loads.
   - `wsp_mlp_fused_f64` fuses `h + ReLU(h W1 + b1) W2 + b2` directly from CSC `W1` into CSR `W2` in registers with **zero `[N, d_ff]` intermediate buffer allocation**, skipping the entire `W2` row whenever a ReLU unit evaluates `<= 0.0`.
   - `wsp_attn_head_f64` includes a scalar `dk == 1` fast path (`hanoi`, `checker`), NEON `fmla.2d` dot products/accumulators, incremental KV caching (`causal` and `prefix` masks), and exact zero-weight skip (`p == 0.0`) after softmax.
   - `wsp_attn_grid5x5_f64` implements the exact 5x5 local neighborhood shortcut for 2D grids (`maze`), mathematically bit-identical to full attention (`< e^-400` outside 5x5).
   - `wsp_memeq_u64` detects bit-exact fixed-point convergence (`h_{t+1} == h_t`), stopping bidirectional blocks the exact loop they stabilize (`sudoku_extreme` converges at loop `649 / 40,000` in **2.01 s** on Pi 5).
4. **Weight-Space Surgery Meets Substrate**: Directly implements the paper's Section 8 closed-form edits (`4`, `6`, and `72` weights in `store/surgery.py`) inside `SUBWSP1` stores and verifies 100% accuracy under each modified algorithm with zero retraining.

---

## Measured Raspberry Pi 5 Results (`2026-12-27`)

Measured natively on **Raspberry Pi 5 Model B Rev 1.1** (`wa-pi5-christian-01`, `aarch64`, 4x Cortex-A76, 16 GB RAM, kernel `6.18.65+rpt-rpi-2712`) using `build/wsp-pi5` (`42,112` B, `zero_libc = true`, SHA-256 `0e7a23a5862bd865825ffd188294d87119df715887df3da85846c4fc46394c3e`). Full verified JSON records, transcript, and interactive HTML5 trace replay live in [`pi/results/2026-12-27-pi5-demo/`](pi/results/2026-12-27-pi5-demo/).

### Head-to-Head Benchmarks (`wsp-pi5` Single-Core ARM64 Assembly vs. Official NumPy Runners)

| Benchmark | Store Size | Nonzeros | Loops / Moves | `wsp-pi5` ARM64 (measured) | NumPy Ref (measured) | Speedup | Verified |
|---|---:|---:|---|---:|---:|---:|---|
| `maze` 30x30 (5x5 grid) | 28 KiB | 922 | 150 / 1,800 (74 steps) | **467.9 ms** | 4,795.6 ms | **10.3x** | PASS |
| `maze` 30x30 (full attn) | 28 KiB | 922 | 150 / 1,800 (74 steps) | **7.93 s** | > 330 s* | **> 40x** | PASS |
| `maze` 64x64 (OOD, 4,096 cells) | 28 KiB | 922 | 714 / 8,192 (356 steps) | **11.82 s** | 82.75 s | **7.0x** | PASS |
| `maze` 128x128 (OOD, 16,384 cells) | 28 KiB | 922 | 2,294 / 32,768 (1,146 steps) | **130.4–149.5 s** | — | — | PASS |
| `hanoi` N=10 (KV-cached) | 72 KiB | 3,686 | 1,023 optimal moves | **63.4 ms** | 575.8 ms | **9.1x** | PASS |
| `hanoi` N=14 (KV-cached) | 72 KiB | 3,686 | 16,383 optimal moves | **14.04–19.93 s** | — | — | PASS |
| `checker` N=8 (KV-cached) | 212 KiB | 11,062 | 80 optimal moves | **7.20 ms** | 105.7 ms | **14.7x** | PASS |
| `parity` (128 bits) | 128 KiB | 8,227 | 128 loops | **11.45 ms** | 82.4 ms | **7.2x** | PASS |
| `chains` (8 hops) | 28 KiB | 698 | 9 loops | **0.044 ms** | 1.40 ms | **31.6x** | PASS |
| `graph` (13 edges) | 32 KiB | 642 | 27 loops | **0.92 ms** | 64.5 ms | **69.8x** | PASS |
| `boolean_expressions` (BBH) | 108 KiB | 6,756 | 80–83 loops/tok | **19.85 ms** | 1,459.3 ms | **73.5x** | PASS |
| `dyck_languages` (BBH) | 128 KiB | 8,491 | 12 loops/tok | **24.53 ms** | 189.2 ms | **7.7x** | PASS |
| `shuffled_objects` (BBEH) | 628 KiB | 40,316 | 10 loops (prefix KV) | **57.47 ms** | 923.7 ms | **16.1x** | PASS |
| `web_of_lies` (BBEH, 27 layers) | 836 KiB | 44,550 | 16 loops (prefix KV) | **80.66 ms** | 2,081.1 ms | **25.8x** | PASS |
| `sudoku_extreme` (`more_networks`) | 268 KiB | 17,014 | 649 / 40,000 (early stop) | **2.01–2.02 s** | — | — | PASS |
| `maze_size_1k` (928 total weights) | 16 KiB | 136 | 1,170 / 1,415 | **24.62–26.33 s** | — | — | PASS |
| `clrs_lcs_length` (`more_networks`) | 3,964 KiB | 334,313 | 2 / 12 (early stop) | **3.6–4.1 ms** | 560.8 ms | **138.1x** | PASS |
| `satlib` (3-SAT, `more_networks`) | 384 KiB | 27,228 | 716 / 716 | **53.79–57.54 s** | 97.25 s | **1.7x** | PASS |
| `planbench_blocksworld` (`more_networks`) | 5,752 KiB | 482,146 | 11 / 16 (n=2,398, 14 heads) | **129.75 s** | 53.42 s** | **0.41x** | PASS |

\* Full-attention Python `run.py` on 30x30 maze exceeded 333 s wall time (17m29s multi-core CPU time) before cancellation; `wsp-pi5` full-attention finished in `7.93 s`.
\*\* `planbench_blocksworld` (`n = 2,398`, `14` heads) is dominated by dense `O(N^2)` attention where NumPy dispatches 4-thread OpenBLAS GEMM while `wsp-pi5` runs single-threaded.

### Substrate Weight-Space Surgery Audit (20 Connected 30x30 Mazes on Pi 5)

<p align="center">
  <img src="assets/maze-surgery-4panel.png" width="100%" alt="Four-panel comparison of Weight-Space Surgery on Raspberry Pi 5: Baseline (0 weights), Reverse Wave (4 weights), Wall Phase crossing 6 walls (6 weights), and Reverse Tie-Break taking an alternate equal-length shortest corridor (72 weights).">
</p>

*Direct closed-form edits applied inside the packed `SUBWSP1` store with zero training (`store/surgery.py`). Every variant executes on the same `42,112`-byte ARM64 binary and scores `20 / 20 (100.0%)` exact under its modified target specification.*

| Variant | Weights Edited | Exact Under Target Rule | Diverged vs. Baseline | Mean Pi 5 ARM64 Latency |
|---|---:|---:|---:|---:|
| `baseline` | 0 | **20 / 20 (100.0%)** | 0 / 20 | 436.20 ms |
| `reverse_origin` (wave from `S`, path from `G`) | 4 | **20 / 20 (100.0%)** | 0 / 20 | 443.26 ms |
| `wall_phase` (ghost mode through walls) | 6 | **20 / 20 (100.0%)** | 20 / 20 | **264.40 ms** |
| `reverse_tiebreak` (`U < R < L < D`) | 72 | **20 / 20 (100.0%)** | 12 / 20 | 437.17 ms |

---

## Live Pi 5 Web Demo Server, Dakota1890 Engine & Prime Intellect `rfp-gym` Integration

### Dakota1890 Weight-Space Programming (`dakota/`, Full Riggs Lexicon Binary + `132 KiB` Rule Models, \$0 Training)

1. **Option 2 — Full Riggs (1890) Lexicon Graph (`dakota_lexicon.wsp` + standalone zero-`libc` `build/dakota-riggs-pi5`)**: Compiles all **`15,057` Dakota headwords (`16,227` entries)**, **`6,211` English headwords (`6,579` senses)**, and **`3,348` acyclic `derived_from` morphological graph edges** (up to 5 hops deep) into a `4.88 MiB` `SUBWSP1` Looped Transformer (`391,406` nonzeros) and links it into one standalone `13.2 MiB` zero-`libc` ARMv8.2-A executable (`build/dakota-riggs-pi5`, SHA-256 `a2e9bfd32c3e...`, `9/9` bit-exact parity with unchanged `42,112` B `build/wsp-pi5`). Achieves **`99.95%` exact (`0.9996` reward)** across all **5,884 LexGym tasks** in `7.05 s` (`1.085 ms` median, `835.2 q/s`), traverses 5-hop etymology chains (`wićoćaŋtahde -> ćaŋtahde -> ahde -> ahda -> hda -> ya` in `3.43 ms` / `7` loops), and supports live **1-weight edge surgery** (`sever_single_edge_ahda`, `nnz 391,406 -> 391,405`). Full verified JSON & `SHA256SUMS` live in [`pi/results/2026-12-27-dakota-lexicon/`](pi/results/2026-12-27-dakota-lexicon/).

<p align="center">
  <img src="assets/riggs-lexicon-pi5.png" width="100%" alt="Full Riggs 1890 Lexicon Graph compiled into one zero-libc Pi 5 ARM64 binary: 99.95% exact across 5,884 LexGym tasks in 1.085 ms median, 5-hop looped etymology walk, and 1-weight edge surgery.">
</p>

2. **Option 1 — Pure-Rule Zero-Memorization Dakota1890 Models (`132 KiB` total, unseen word families)**: Three analytically compiled `SUBWSP1` models (`dakota_ortho.wsp` `20 KiB`, `dakota_syllabify.wsp` `48 KiB`, `dakota_morph.wsp` `64 KiB`) run real Riggs (1890) Dakota orthography, syllabification, verb conjugation, and live Dakota↔Lakota / `-pi` / ablaut Weight-Space Surgery directly on the **unchanged `42,112`-byte `build/wsp-pi5` binary** (`83.20%` exact / `0.9289` reward / `98.35%` boundary F1 across all `1,446` unseen held-out Riggs words in `0.555 ms/word`, `39.00%` exact / `0.4630` F1 reward across all `482` unseen held-out verbs in `1.444 ms/verb`). Full verified JSON & `SHA256SUMS` live in [`pi/results/2026-12-27-dakota-wsp/`](pi/results/2026-12-27-dakota-wsp/).

<p align="center">
  <img src="assets/dakota-wsp-pi5.png" width="100%" alt="Dakota1890 Weight-Space Programming measured benchmarks and live surgical edits on Raspberry Pi 5 ARM64.">
</p>

> **Scope note (29 December 2026):** All Dakota1890 Weight-Space Programs above (`dakota_lexicon.wsp` and the `132 KiB` rule models) are **standalone `SUBWSP1` sparse FP64 models** — they were **not** weight-edited into `INTELLECT-4`. The separate Dec 27–28 attempt to run Muon full-parameter SFT of `PrimeIntellect/INTELLECT-4-bf16` on the `138,206`-row Dakota Omnicorpus produced `0` steps and `0` checkpoints across `8` blocked Prime Hosted Training runs; see [`dakota_prime/README.md`](dakota_prime/README.md) for the complete verified record.

### Live Pi 5 Web Workbench & `rfp-gym` Integration

Beyond offline benchmarks, `pi/server.py` exposes `build/wsp-pi5` directly on the Raspberry Pi 5 as a live interactive web UI (Dakota1890 Language Engine, Interactive Maze Studio, and Algorithmic Co-Processor Workbench) and JSON API (`/api/health`, `/api/solve`):

<p align="center">
  <img src="assets/live-workbench-pi5.png" width="100%" alt="Live Raspberry Pi 5 Looped-Transformer Workbench executing 17-clue Sudoku-Extreme on wsp-pi5 in 2041.663 ms (649 / 40000 loops, 268 KiB / 17014 nonzeros, Verified PASS).">
</p>

*Live Pi 5 web workbench (`pi/server.py`) executing 17-clue `sudoku_extreme` directly on `build/wsp-pi5` (`2,041.66 ms`, early-stopped at loop `649 / 40,000`, `268 KiB` store, `Verified PASS`).*

- **Interactive Maze Studio + Live Weight-Space Surgery:** Paint or erase walls on a clickable grid, generate random solvable mazes, toggle `baseline`, `reverse_origin` (4w), `wall_phase` (6w), and `reverse_tiebreak` (72w), and watch real `--trace-frames` neural wave execution from the Pi 5 ARM64 engine.
- **Multi-Task Algorithmic Workbench:** Run real-time ARM64 looped-transformer verification for `boolean_expressions` (`6.54 ms`), `chains` (`0.017 ms`), `graph` (`0.147 ms`), `dyck_languages` (`22.19 ms`), `parity`, `satlib` (4-var 3-SAT `162.6 ms`, early-stopped at loop `6 / 376`), `sudoku_extreme` (`2.04 s`), and `hanoi` (`1.20 ms` for N=6).
- **Prime Intellect RL Gym Toolset (`rfp-gym` Pattern 1):** Wired into `rfp-gym`'s `verifiers v1` taskset as `LoopedWspToolset` (`wsp_*` MCP tools: `wsp_check_mandatory_gate`, `wsp_solve_adjustment_chain`, `wsp_shortest_dependency_hops`, `wsp_check_clause_nesting`, `wsp_solve_constraints_3sat`, `wsp_engine_status`), allowing an RL agent to offload exact symbolic checks over HTTP to the Pi 5 `wsp-pi5` engine (`RFP_GYM_WSP_URL=http://<pi5-ip>:8766`) while falling back cleanly in offline hosted evals (`51 / 51` selftest and `10 / 10` live Pi 5 `pytest` PASS).

---

## Directory Layout

| Path | Role |
|---|---|
| [`Makefile`](Makefile) | Builds `build/wsp-pi5` and `build/test_kernels`; runs `check`, `test-store`, `test-kernels`, `test-parity` |
| [`store/FORMAT.md`](store/FORMAT.md) | Normative byte-level specification of `SUBWSP1` v1 |
| [`store/pack.py`](store/pack.py) | Packs any `LoopedWSP` `networks/` or `more_networks/` model into `.wsp` |
| [`store/verify.py`](store/verify.py) | Independent `.wsp` structural, SHA-256, and bit-exact source verifier |
| [`store/surgery.py`](store/surgery.py) | Applies Section 8 closed-form edits (`4`, `6`, `72` weights) to `maze` |
| [`engine/constants.inc`](engine/constants.inc) | Linux AArch64 syscalls, `SUBWSP1` header/descriptor offsets, `wsp_ctx_t` |
| [`engine/syscalls.S`](engine/syscalls.S) | Direct `svc #0` wrappers, monotonic clock, zero-`libc` CLI/JSON helpers |
| [`engine/math.S`](engine/math.S) | 0.5-ULP `wsp_exp_f64`, `wsp_softmax_f64`, `wsp_argmax_f64`, `wsp_memeq_u64`, `wsp_compute_loops` |
| [`engine/store.S`](engine/store.S) | Overflow-safe 64-bit `SUBWSP1` validator (`wsp_store_check`) and loader |
| [`engine/kernels_sp.S`](engine/kernels_sp.S) | CSR sparse embedding, 2-token CSC SpMM, bias add, ReLU-gated fused sparse MLP |
| [`engine/attention.S`](engine/attention.S) | General/causal/KV-cached NEON FP64 attention + exact 5x5 local-grid attention |
| [`engine/main.S`](engine/main.S) | Freestanding `_start`, workspace/KV allocator, looped forward/decode engine, trace writer |
| [`engine/dakota_riggs_main.S`](engine/dakota_riggs_main.S) | Standalone zero-`libc` ARMv8.2-A `dakota-riggs-pi5` CLI/batch binary embedding `dakota_lexicon.wsp` + Riggs payload |
| [`dakota/`](dakota/) | Analytical compilers & Pi 5 evaluators for Dakota1890 (`compile_ortho.py`, `compile_syllabify.py`, `compile_morph.py`, `compile_lexicon.py`, `eval_dakota_wsp.py`, `eval_riggs_lexicon.py`) |
| [`dakota_prime/`](dakota_prime/) | Forensic record (`README.md`), `138,206`-row Dakota1890 Omnicorpus builder (`build_omnicorpus.py`), and `prime-rl` full-weight SFT config (`intellect4_dakota_sft.toml`) for the blocked Dec 27–28 `INTELLECT-4` SFT attempt |
| [`tests/test_store.py`](tests/test_store.py) | Packer, verifier, surgery counts, and corruption rejection tests |
| [`tests/test_kernels.S`](tests/test_kernels.S) / [`test_kernels.py`](tests/test_kernels.py) | AAPCS64 18-register canary unit tests for all 9 assembly kernels |
| [`tests/test_parity.py`](tests/test_parity.py) | End-to-end exact parity against official `LoopedWSP` runners (15 models + 3 surgery variants) |
| [`pi/demo.py`](pi/demo.py) | Live 4-act Substrate Pi 5 terminal demo + standalone HTML5 trace replay generator |
| [`pi/server.py`](pi/server.py) | Live Pi 5 interactive web UI and JSON API (`/api/health`, `/api/solve`) wrapping `build/wsp-pi5` |
| [`pi/render_assets.py`](pi/render_assets.py) | Generates `assets/maze-wave-pi5.gif`, `maze-wave-progression.png`, and `maze-surgery-4panel.png` from real Pi 5 replay data |
| [`pi/benchmark.py`](pi/benchmark.py) | Head-to-head ARM64 vs. NumPy benchmark and 20-maze surgery audit |
| [`pi/RUNBOOK.md`](pi/RUNBOOK.md) | Step-by-step Raspberry Pi 5 reproduction runbook (including live web server & `rfp-gym` wiring) |
| [`assets/`](assets/) | Real Pi 5 animated maze GIF, 5-frame progression strip, and 4-panel weight-space surgery figure |
| [`pi/results/2026-12-27-pi5-demo/`](pi/results/2026-12-27-pi5-demo/) | Verified Pi 5 JSONs, demo transcript, HTML5 interactive trace replay, and `SHA256SUMS` |

---

## Quickstart on Raspberry Pi 5

See [`pi/RUNBOOK.md`](pi/RUNBOOK.md) for complete instructions. On `wa-pi5`:

```bash
cd ~/substrate-looped-wsp/09-looped-wsp-pi5
make all check
LOOPED_WSP_WEIGHTS=~/substrate-looped-wsp/LoopedWSP/weights \
  make PYTHON=/home/christian/substrate-pi5-v2/venv/bin/python test
/home/christian/substrate-pi5-v2/venv/bin/python pi/demo.py \
  --weights ~/substrate-looped-wsp/LoopedWSP/weights --animate
/home/christian/substrate-pi5-v2/venv/bin/python pi/server.py \
  --weights ~/substrate-looped-wsp/LoopedWSP/weights --host 0.0.0.0 --port 8766
```
