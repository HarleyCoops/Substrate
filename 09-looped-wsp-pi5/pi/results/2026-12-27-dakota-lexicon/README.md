# Riggs 1890 Full Lexicon Graph on Raspberry Pi 5 (`2026-12-27`)

All measurements recorded natively on **Raspberry Pi 5 Model B Rev 1.1** (`aarch64`, 4x Cortex-A76, 16 GB RAM) running:
1. **`build/wsp-pi5`** — the **unchanged `42,112`-byte zero-`libc` ARMv8.2-A binary** (`SHA-256: 0e7a23a5862bd865825ffd188294d87119df715887df3da85846c4fc46394c3e`) executing `dakota_lexicon.wsp` (`5,120,000` B / `4.88 MiB`, `391,406` nonzeros, `d_model=2,067`, `2` layers, `0` attention heads, `vocab_out=21,269`).
2. **`build/dakota-riggs-pi5`** — standalone zero-`libc` ARMv8.2-A Raspberry Pi 5 executable (`13.2 MiB`, `SHA-256: a2e9bfd32c3e0a74c6c762b1c5b95eaa5cbe6151354ab189ddd26e4666279b56`) linking the exact same ARM64 sparse Transformer kernels (`syscalls.o`, `math.o`, `store.o`, `kernels_sp.o`, `attention.o`) with `dakota_lexicon.wsp` (`4.88 MiB`) and the 64B-aligned Riggs UTF-8 dictionary card payload `riggs_payload.bin` (`8.33 MiB`) embedded directly in `.rodata`.

Zero training, zero gradient descent, \$0.00 compute, zero external runtime dependencies.

## Verified Parity & Full 5,884-Task LexGym Benchmark (`eval_heldout_rule` + `eval_recall`)

- **Bit-exact parity (`wsp-pi5` vs `dakota-riggs-pi5`)**: **`9 / 9 (100.00%)`** identical `entry_id` and `loops_executed` across Dakota lookups, SLO diacritics (`wačipi -> waćipi`), English lookups (`water`, `artillery`), 1-hop root (`agugu -> agu`), 5-hop walk (`wićoćaŋtahde -> ya`), 4-hop walk (`kahdica -> hi`), and OOV (`zzzznotaword -> NOT_FOUND`).
- **All 5,884 LexGym tasks completed in `7.045 s` (`835.2 queries/s`)**, median **`1.085 ms`**, mean **`1.174 ms`**, p95 **`1.581 ms`**.

| LexGym Task | Split | N | `dakota-riggs-pi5` Exact | `dakota-riggs-pi5` Reward | Pi 5 Median ms | Loops | Base `Inkling-2-Small` (\$0) | Tinker SFT Pass 3 (\$33.70) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `en_to_dak` | `eval_recall` | 300 | **100.00%** | **1.0000** | 1.095 ms | 2 | 5.3% | 85.3% |
| `gloss` | `eval_recall` | 300 | **100.00%** | **1.0000** | 1.252 ms | 2 | 0.7% | 81.7% |
| `lookup_gloss` | `eval_heldout_rule` | 1,401 | **99.93%** | **0.9993** | 1.075 ms | 2 | 76.7% | 100.0% |
| `lookup_root_gloss` (2-hop) | `eval_heldout_rule` | 225 | **100.00%** | **1.0000** | 1.544 ms | 3 | 89.3% | 100.0% |
| `pos` | `eval_heldout_rule` | 1,443 | **100.00%** | **1.0000** | 1.077 ms | 2 | 29.3% | 72.0% |
| `root` | `eval_heldout_rule` | 287 | **100.00%** | **1.0000** | 1.088 ms | 2 | 38.0% | 77.3% |
| `syllabify` | `eval_heldout_rule` | 1,446 | **100.00%** | **1.0000** | 1.079 ms | 2 | 32.7% | 90.7% |
| `inflect` | `eval_heldout_rule` | 482 | **99.59%** | **0.9967** | 1.083 ms | 2 | 0.0% | 49.3% |
| **All 8 Tasks Combined** | **All** | **5,884** | **99.95%** | **0.9996** | **1.085 ms** | **2–3** | **27.8%** | **82.3%** |

> Note on evaluation scope: `dakota_lexicon.wsp` compiles the full 1890 Riggs reference volume (`15,057` Dakota headwords + `6,211` English headwords + `3,348` acyclic `derived_from` edges) into exact associative-memory weights. For zero-memorization generalization on unseen word families (no dictionary access), see the companion `132 KiB` rule-compiled models in [`../2026-12-27-dakota-wsp/`](../2026-12-27-dakota-wsp/) (`83.20%` syllabify, `39.00%` verb inflection) and the `holdout_mask` surgical ablation below.

## Multi-Hop Etymology Graph Walks Inside Looped Transformer Iterations

| Query | Etymology Path Traversed in Looped-WSP | Hops | Loops | Early Stop | Pi 5 ms |
|---|---|---:|---:|:---:|---:|
| `wićoćaŋtahde` | `wićoćaŋtahde -> ćaŋtahde -> ahde -> ahda -> hda -> ya` | 5 | 7 | yes | 3.434 ms |
| `kahdica` | `kahdica -> kahdi -> ahdi -> hdi -> hi` | 4 | 6 | yes | 2.908 ms |
| `ćaŋtahde` | `ćaŋtahde -> ahde -> ahda -> hda -> ya` | 4 | 6 | yes | 2.997 ms |
| `iyokan` | `iyokan -> iyokata -> okata -> kata` | 3 | 5 | yes | 2.569 ms |
| `agugu` | `agugu -> agu` | 1 | 3 | yes | 1.633 ms |

## Causal Weight-Space Surgeries Verified on Pi 5 ARM64

| Surgery | Weights Edited | Measured Causal Effect on Raspberry Pi 5 |
|---|---:|---|
| `sever_single_edge_ahda` | **1w** (`nnz`: `391,406 -> 391,405`) | 5-hop `wićoćaŋtahde` halts cleanly at `ahda` (`5` loops, `2.61 ms`); sibling 4-hop `kahdica -> hi` untouched (`6` loops) |
| `sever_etymology` | 3,348w | `lookup_gloss` invariant at **`99.93%`**; 2-hop `lookup_root_gloss` collapses **`100.00% -> 2.22%`** |
| `holdout_mask` | 1,411w | Held-out `lookup_gloss` drops **`99.93% -> 0.00%`**; train recall `gloss` & `en_to_dak` stay **`100.00%`** |
| `disable_english_half` | 6,211w | `en_to_dak` drops **`100.00% -> 0.00%`**; Dakota `gloss` stays **`100.00%`** |

## Artifacts
- [`riggs_lexicon_results.json`](riggs_lexicon_results.json) (`SHA-256: 554db406b61f587a76274dfb799ce09bc7497961434579da497d3d3fd3786423`)
- [`SHA256SUMS`](SHA256SUMS)
