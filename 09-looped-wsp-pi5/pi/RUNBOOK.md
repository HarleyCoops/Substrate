# Raspberry Pi 5 Runbook: Substrate Looped Weight-Space Programming (`wsp-pi5`)

Run the freestanding zero-`libc` ARMv8.2-A assembly inference engine for `arXiv:2612.41432` (**Looped Weight-Space Programming**) directly on a Raspberry Pi 5 (4x Cortex-A76, ARMv8.2-A + NEON).

---

## 1. Build & Static ELF/ISA Verification

```bash
cd ~/substrate-looped-wsp/09-looped-wsp-pi5
make clean && make all check
ls -lh build/wsp-pi5
readelf -d build/wsp-pi5
```

Expected:
- `build/wsp-pi5` links cleanly as a static ~42 KiB ELF64 binary.
- `readelf -d build/wsp-pi5` reports `There is no dynamic section in this file.` (zero `libc`, zero `libm`, zero dynamic dependencies).
- `objdump -d` contains strictly ARMv8.2-A instructions compatible with Cortex-A76.

---

## 2. Run Store, AAPCS64 Kernel Canary, and End-to-End Parity Suites

```bash
PY=/home/christian/substrate-pi5-v2/venv/bin/python
LOOPED_WSP_WEIGHTS=~/substrate-looped-wsp/LoopedWSP/weights \
  make PYTHON=$PY test
```

This runs:
1. `test-store`: packs and bit-exact verifies `SUBWSP1` v1 stores across all 10 `networks/`, 5 `more_networks/`, all 3 Section 8 surgical edits (`4`, `6`, and `72` weights), and corruption rejection.
2. `test-kernels`: verifies all 9 ARM64 FP64 assembly kernels (`wsp_exp_f64`, `wsp_softmax_f64`, `wsp_argmax_f64`, `wsp_memeq_u64`, `wsp_spmm_csc_f64`, `wsp_mlp_fused_f64`, `wsp_attn_head_f64`, `wsp_attn_grid5x5_f64`, `wsp_store_check`) with full 18-register (`x19-x28`, `d8-d15`) AAPCS64 canary checks.
3. `test-parity`: end-to-end exact parity against official `LoopedWSP` Python/NumPy runners across all 10 `networks/`, 5 `more_networks/` (including 40,000-loop `sudoku_extreme` and 928-weight `maze_size_1k`), and all 3 Section 8 Weight-Space Surgery edits.

---

## 3. Run the Live Pi 5 Substrate Demo

Interactive ANSI wave animation in the Pi terminal:

```bash
$PY pi/demo.py --weights ~/substrate-looped-wsp/LoopedWSP/weights --animate
```

Non-interactive capture + standalone interactive HTML5 Canvas trace replay:

```bash
$PY pi/demo.py \
  --weights ~/substrate-looped-wsp/LoopedWSP/weights \
  --no-color \
  --html-out pi/results/2026-12-27-pi5-demo/demo_replay.html
```

---

## 4. Run Head-to-Head Benchmarks (ARM64 Assembly vs. Python/NumPy on Pi 5)

```bash
$PY pi/benchmark.py \
  --weights ~/substrate-looped-wsp/LoopedWSP/weights \
  --out-dir pi/results/2026-12-27-pi5-demo
```

Outputs `device.json`, `benchmarks.json`, `surgery_checks.json`, and `SHA256SUMS`.

---

## 5. Run the Live Pi 5 Web Demo & JSON API Server (Pattern 1 Co-Processor for `rfp-gym`)

Start the live interactive Maze Studio, Weight-Space Surgery UI, and `/api/solve` JSON endpoint on port `8766`:

```bash
cd ~/substrate-looped-wsp/09-looped-wsp-pi5
$PY pi/server.py \
  --weights ~/substrate-looped-wsp/LoopedWSP/weights \
  --host 0.0.0.0 --port 8766
```

To run it persistently in the background on `wa-pi5`:

```bash
nohup $PY pi/server.py \
  --weights ~/substrate-looped-wsp/LoopedWSP/weights \
  --host 0.0.0.0 --port 8766 \
  > ~/substrate-looped-wsp/server.log 2>&1 < /dev/null &
echo $! > ~/substrate-looped-wsp/server.pid
```

Open `http://<pi5-tailscale-ip>:8766/` in a browser, or point Prime Intellect's `rfp-gym` (`LoopedWspToolset`) at the live Pi 5 ARM64 binary:

```bash
export RFP_GYM_WSP_URL=http://<pi5-tailscale-ip>:8766
pytest tests/test_rfp_gym.py tests/test_wsp_toolset.py
```
