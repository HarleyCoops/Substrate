# X / Twitter Launch Thread: Substrate `wsp-pi5` on Raspberry Pi 5 (`2026-12-27`)

All metrics verified natively on Raspberry Pi 5 against [`device.json`](device.json), [`benchmarks.json`](benchmarks.json), [`surgery_checks.json`](surgery_checks.json), [`demo_transcript.txt`](demo_transcript.txt), and the live Pi 5 `pi/server.py` + `rfp-gym` test suite. Every post fits within 280 characters (URLs count as 23 chars on X).

## Ready-to-Attach Media Files
- Post 1: `09-looped-wsp-pi5/assets/maze-wave-pi5.gif` (animated 30x30 neural BFS wave & shortest path filling itself in)
- Post 4: `09-looped-wsp-pi5/assets/maze-wave-progression.png` (5-frame neural hidden-state progression strip)
- Post 7: `09-looped-wsp-pi5/assets/maze-surgery-4panel.png` (4-panel Weight-Space Surgery: 0w, 4w, 6w Wall Phase, 72w Tie-Break)
- Post 9: `09-looped-wsp-pi5/assets/live-workbench-pi5.png` (live Raspberry Pi 5 web workbench solving 17-clue Sudoku-Extreme in 2.04 s)

---

### Post 1/10 (270 chars)
*Attach: `maze-wave-pi5.gif`*

We ported Substrate's freestanding Raspberry Pi 5 ARM64 engine to Looped Weight-Space Programming (arXiv:2612.41432, MBZUAI).

One 42 KiB zero-libc ARMv8.2-A assembly binary runs LLM-written looped transformers natively on a Pi 5 — 7x to 138x faster than NumPy.

---

### Post 2/10 (275 chars)
Same Raspberry Pi 5, opposite ends of weight space:

Last week: 284B INTELLECT-4 needed 67.91 GB on NVMe + 13 min to call multiply(17, 23).

Today: a 28 KiB written looped transformer solves 30x30 Maze-Hard in 468 ms and scales to 128x128 (16,384 cells) on 922 nonzeros.

---

### Post 3/10 (273 chars)
Zero maze, Sudoku, or Hanoi code exists in the engine.

wsp-pi5 is 3,812 lines of ARM64 assembly (42,112 B, zero dynamic libs) running only standard transformer ops: embeddings, Q/K/V, FP64 softmax attention, ReLU MLP, readout.

Swap the .wsp store, swap the algorithm.

---

### Post 4/10 (276 chars)
*Attach: `maze-wave-progression.png`*

Why it runs 7x-138x faster than the paper's NumPy runners with <1e-10 FP64 logit parity:

- 0.5-ULP Cody-Waite FP64 exp (safe to 1e13 scores)
- CSR/CSC sparsity (95-99.97% zeros)
- Zero-alloc ReLU-gated fused MLP
- Exact p=0 attention skip + bit-exact early stop

---

### Post 5/10 (274 chars)
Measured on Raspberry Pi 5 (single-core ARM64 vs. NumPy):

- CLRS LCS: 4.1 ms (138.1x)
- BBH Boolean: 19.9 ms (73.5x)
- Graph BFS: 0.92 ms (69.8x)
- Web of Lies (27L): 80.7 ms (25.8x)
- Checker: 7.2 ms (14.7x)
- Maze 30x30: 467.9 ms (10.3x)
- Hanoi 10d: 63.4 ms (9.1x)

---

### Post 6/10 (271 chars)
Longer-horizon benchmarks on the same 42 KiB binary on Pi 5:

- Sudoku-Extreme (268 KiB store, 17K nonzeros): 2.01 s (fixed point at loop 649/40,000)
- Hanoi 14 disks (16,383 moves, KV-cached): 14.0-19.9 s, zero errors
- 928-weight maze_size_1k (16 KiB store): 24.6 s

---

### Post 7/10 (278 chars)
*Attach: `maze-surgery-4panel.png`*

Live Substrate Weight-Space Surgery (zero training, Section 8) across 20 connected 30x30 mazes on Pi 5:

- 4 weights edited (reverse BFS origin): 20/20 exact
- 6 weights edited (phase through walls): 20/20 exact, 264 ms mean
- 72 weights edited (flip tie-break): 20/20 exact

---

### Post 8/10 (274 chars)
Honest limits:

- A 30-line C BFS still beats any transformer on mazes; the point is running real transformer weights in <3 MiB RAM.
- PlanBench Blocksworld (2,398 tokens, 14 dense heads) is 0.41x vs 4-thread OpenBLAS NumPy because wsp-pi5 is currently single-threaded.

---

### Post 9/10 (278 chars)
*Attach: `live-workbench-pi5.png`*

It already does real work: pi/server.py exposes the 42 KiB Pi 5 binary as a live web workbench + HTTP API wired into our Prime Intellect verifiers v1 RL gym (rfp-gym).

Live Pi 5 tool latencies: 0.017 ms chains, 0.15 ms graphs, 6.5 ms boolean gates, 162.6 ms 3-SAT.

---

### Post 10/10 (278 chars)
Everything is open, reproducible, and merged to main on GitHub: full ARM64 assembly, SUBWSP1 packer/verifier, 20-maze surgery audit, live Pi 5 web server, and verified JSON results.

Code & results: https://github.com/HarleyCoops/Substrate/tree/main/09-looped-wsp-pi5
Paper: https://arxiv.org/abs/2612.41432
