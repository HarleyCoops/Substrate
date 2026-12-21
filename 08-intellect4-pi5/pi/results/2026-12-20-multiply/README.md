# INTELLECT-4 on a Raspberry Pi 5: first 43-layer tool call

On 20 December 2026, from 23:14 to 23:37 UTC, the full 43-layer INTELLECT-4 store ran offline on a 16 GB Raspberry Pi 5 with a 1 TB NVMe drive. It called a `multiply` tool for 17 × 23, answered 391, and then recalled both inputs in a second turn. All three checks in `checks.json` passed.

## Setup

| Item | Value |
| --- | --- |
| Board | Raspberry Pi 5 Model B Rev 1.1, kernel 6.18.65+rpt-rpi-2712 |
| Store | `intellect-4-i4-iq1s-q8.store`, 67,912,630,272 bytes, 43 layers |
| Store SHA-256 (conversion manifest) | `2a8e33453322bea68efe7fa2f8fc4f1d30dde7827d50ea94388fb9a33a3584b6` |
| Engine SHA-256 | `57d47e28f28b17f4f56d012fa6ed1552ec7c27b00f7aa688102f1fd22cc14cf2` |
| Harness SHA-256 | `7548964716d2d4b3d5984f0bf252094fd7d9a21c5fa49b276f9c1327413ff34c` (`harness/multiply43.py`) |
| Engine settings | 2 GiB expert cache, F32 KV, `pread`, max sequence 1024, 192 new tokens per turn, two tool rounds, no residency steering, prefetch off |
| Network | `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1` |

The engine is the source on this branch. It was first built from commit `46cbdb0` with the same assembly changes applied, and rebuilding from this branch gives the same SHA-256.

## Measured

| Phase | Prefill tokens | Generated tokens | Seconds | s/token | Cache hit rate | NVMe read |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Prompt to tool call | 103 | 47 | 790.0 | 5.30 | 39.4% | 150.5 GiB |
| After tool result | 25 | 29 | 282.8 | 5.34 | 38.3% | 51.3 GiB |
| Recall turn | 14 | 43 | 300.4 | 5.36 | 35.7% | 55.2 GiB |

In total, the engine read 235.95 GB (about 3.5 times the store size) over 258 positions.

## Files

- `exchange.jsonl`: settings, inputs, tool call, tool result and model replies, in log order. Model turns are logged after the tool runs.
- `checks.json`: the harness's three pass/fail checks.
- `phases.jsonl`, `summary.json`: per-phase timing, cache and I/O counters. Local paths were removed from `summary.json`.
- `device.json`: board, kernel, store size and hashes. The local source path was removed.
- `hardware.csv`: temperature, memory, swap and NVMe counters every 2 s.
- `routes.csv`: routed experts per layer and position (`layer, batch, offset, six expert ids`).
- `to-tool.csv`, `to-tool.jsonl`, `plot.py`: the first phase only, used for the README figure.
- `tool-exchange.png`: the exchange as a figure.
- `harness/multiply43.py`: the exact script that ran. It checks the original machine's hostname and home-directory layout, so adapt it before running it elsewhere.

`hardware.csv`, `routes.csv`, `checks.json` and `phases.jsonl` match the original capture byte for byte.

## Not yet verified

- This is one short prompt. The 43-layer output has not been compared against the llama.cpp oracle (`summary.json` has `interpretation_verified: false`).
- The harness's two plot images came out blank and are not included.
