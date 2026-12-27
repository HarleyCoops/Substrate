# Raspberry Pi 5 Measured Demo & Benchmark Results (`2026-12-27`)

All measurements recorded natively on **Raspberry Pi 5 Model B Rev 1.1** (`wa-pi5-christian-01`, `aarch64`, 4x Cortex-A76, 16 GB RAM, Linux `6.18.65+rpt-rpi-2712`) executing freestanding static ELF `build/wsp-pi5` (`42,112` bytes, `zero_libc = true`, SHA-256 `0e7a23a5862bd865825ffd188294d87119df715887df3da85846c4fc46394c3e`).

## Verified Artifacts

- [`device.json`](device.json): Hardware, OS, Python/NumPy versions, binary size, SHA-256, and `readelf -d` zero-`libc` confirmation.
- [`benchmarks.json`](benchmarks.json): 19 measured benchmarks across all 10 `networks/`, 5 `more_networks/`, and out-of-distribution 64x64 / 128x128 maze & 14-disk Hanoi scaling.
- [`surgery_checks.json`](surgery_checks.json): 20/20 (100.0%) verified accuracy across all 4 Maze Weight-Space Surgery variants (`0`, `4`, `6`, and `72` weights modified).
- [`demo_transcript.txt`](demo_transcript.txt): Full captured output of the 4-act live Pi 5 Substrate demo (`pi/demo.py`).
- [`demo_replay.html`](demo_replay.html): Standalone interactive HTML5 Canvas replay built directly from the real Pi 5 `--trace-frames` hidden-state capture (151 frames of 30x30 Maze-Hard wave propagation + all 4 surgical edits).
- [`SHA256SUMS`](SHA256SUMS): SHA-256 digests of `device.json`, `benchmarks.json`, and `surgery_checks.json`.

## Summary Highlights (Measured)

- **Verification**: `make check` PASS (zero `NEEDED`, strict ARMv8.2-A), `test-store` 2/2 PASS, `test-kernels` 9/9 PASS (0.051 s, 18-register AAPCS64 canaries clean), `test-parity` 4/4 PASS (all 10 core networks, 5 `more_networks`, 3 surgery variants, malformed store rejection).
- **Peak speedups over NumPy on Pi 5**: `clrs_lcs_length` **138.1x** (`4.1 ms` vs `560.8 ms`), `boolean_expressions` **73.5x** (`19.85 ms` vs `1,459.3 ms`), `graph` **69.8x** (`0.92 ms` vs `64.5 ms`), `chains` **31.6x** (`0.044 ms` vs `1.40 ms`), `web_of_lies` **25.8x** (`80.66 ms` vs `2,081.1 ms`), `shuffled_objects` **16.1x** (`57.47 ms` vs `923.7 ms`), `checker` **14.7x** (`7.20 ms` vs `105.7 ms`), `maze` 30x30 5x5 grid **10.3x** (`467.9 ms` vs `4,795.6 ms`), `hanoi` N=10 **9.1x** (`63.4 ms` vs `575.8 ms`).
- **Backtracking & long-horizon on Pi 5**: `sudoku_extreme` solved in **2.02 s** (converged at loop `649 / 40,000`), `hanoi` N=14 (**16,383 optimal moves**) solved with zero errors in **14.04–19.93 s**, `maze` 128x128 (**16,384 cells, 1,146-step path**) solved in **130.4–149.5 s** using the identical 28 KiB / 922-nonzero store.
- **Weight-Space Surgery**: **20/20 (100.0%)** across baseline, `reverse_origin` (4w), `wall_phase` (6w, `264.40 ms/maze`, `20/20` diverged), and `reverse_tiebreak` (72w, `12/20` diverged).
