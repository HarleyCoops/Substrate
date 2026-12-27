# Dakota1890 Weight-Space Programming on Raspberry Pi 5 (`2026-12-27`)

All results measured natively on **Raspberry Pi 5 Model B Rev 1.1** (`aarch64`, 4x Cortex-A76, 16 GB RAM) running the **unchanged `42,112`-byte zero-`libc` ARMv8.2-A assembly binary `build/wsp-pi5`** (`SHA-256: 0e7a23a5862bd865825ffd188294d87119df715887df3da85846c4fc46394c3e`) — zero training, zero gradient descent, \$0.00 compute.

Evaluated on completely unseen held-out Riggs (1890) word families from `Dakota1890/data/lexgym_tasks/eval_heldout_rule.jsonl` (`1,446` `syllabify` words, `482` `inflect` verbs), scored with the exact `Dakota1890/lexgym/scoring.py` verifiers.

## Verified Summary

| Model / Variant | Store | NNZ | Edits | Held-Out Benchmark | Exact | LexGym Reward | Key Metric | Pi 5 ARM64 Latency |
|---|---:|---:|---:|---|---:|---:|---|---:|
| `dakota_ortho.wsp` (baseline) | 20 KiB | 390 | 0w | 310 Riggs + VLM strings | **100.00%** | — | `canon()` bit-exact | **0.019 ms** |
| `dakota_syllabify.wsp` (baseline) | 48 KiB | 2,005 | 0w | **1,446 unseen Riggs words** | **83.20%** | **0.9289** | `98.35%` boundary F1, `100%` letters_ok | **0.555 ms** (`10.7` loops) |
| `dakota_syllabify` (`disable_onset_clusters`) | 48 KiB | 1,825 | 180w | 1,446 unseen Riggs words | 48.20% | 0.7024 | `77.40%` boundary F1 (`-21.0 pp`) | 0.536 ms |
| `dakota_syllabify` (`stress_initial_2w`) | 48 KiB | 2,005 | **2w** | 1,446 unseen Riggs words | 17.57% | 0.6614 | `98.35%` boundary F1 (invariant!), `18.05%` stress | 0.548 ms |
| `dakota_morph.wsp` (baseline, 1SG) | 64 KiB | 2,050 | 0w | **482 unseen Riggs verbs** | **39.00%** | **0.4630** | `50.83%` gold-form hit (`18/18` paradigms) | **1.444 ms** |
| Reference: Base `Inkling-2-Small` (LLM) | multi-GB | — | — | LexGym heldout `syllabify` / `inflect` | 32.7% / 0.0% | 0.572 / 0.017 | Cloud endpoint | — |
| Reference: Tinker SFT Pass 3 (\$33.70) | multi-GB | — | — | LexGym heldout `syllabify` / `inflect` | 90.7% / 49.3% | 0.961 / 0.613 | Cloud endpoint | — |

## Live Indigenous Language Weight-Space Surgery (Zero Retraining)

All 8 surgical edits verified `100%` exact natively on Pi 5 `build/wsp-pi5`:
- `dakota_ortho`: `riggs_to_slo` (`10w`), `loose_ng` (`2w`), `dakota_to_lakota` (`16w`: `ahdata -> aglata`, `bduha -> bluha`, `mda -> mna`, `dakota -> lakota`).
- `dakota_syllabify`: `disable_onset_clusters` (`180w` across 45 onset pairs, `-35.0 pp` exact causal drop), `stress_initial_2w` (`2w`, flips peninitial -> initial stress with `0.00%` boundary drift).
- `dakota_morph`: `dakota_to_lakota` (`22w`: `yuha -> bluha/luha`, `ahdata -> awaglata`, `waći -> wačipi`), `disable_animate_pi` (`4w`: `manipi -> mani`, `waćipi -> waći` — exact analytical twin of the Dec 26 `INTELLECT-4` `-pi` ablation), `disable_ablaut` (`1w`: `sapeśni -> sapaśni`, `yutekta -> yutakta`).

## Artifacts
- [`dakota_wsp_results.json`](dakota_wsp_results.json)
- [`SHA256SUMS`](SHA256SUMS) (`a5cc4befb496a2e35c720aef8090763ec292ac16f2068a6988d36fd6e9a32c15`)
