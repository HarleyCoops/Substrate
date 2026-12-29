# Dakota training and weight edits on INTELLECT-4

**29 December 2026, 15:40 UTC.** The [one-sentence Dakota patch](../../08-intellect4-pi5/pi/results/2026-12-29-alphaedit-pi5/patches/dakota_duha.subp) changes INTELLECT-4 predictions while loaded. The 67.91 GB Pi store remains read-only. Across the twelve INTELLECT-4 training attempts below, Prime reported no saved checkpoints. A separate Qwen run completed 240 steps.

## What changed in each experiment?

| Experiment | What changed | What the test established |
|---|---|---|
| [Quantization, Dec 20](../../INTELLECT4-NOTES.md#which-experts-did-the-probes-reach) | Four Dakota chunks supplied calibration observations for layer 41, expert 230 | Coverage for quantization, with no language training |
| [Causal interventions, Dec 26](../../08-intellect4-pi5/pi/results/2026-12-26-causal-interventions/) | Temporary hooks suppressed expert contributions during inference | Six individual ablations changed the winning token on one Dakota plural decision |
| [Riggs dictionary](../pi/results/2026-12-27-dakota-lexicon/) and [rule programs](../pi/results/2026-12-27-dakota-wsp/), Dec 27 | The compiler built independent sparse `.wsp` stores for the LoopedWSP engine | The compiled dictionary scored 99.95% on 5,884 tasks. The rule-only syllabifier scored 83.20% on 1,446 held-out words |
| Full-parameter supervised fine-tuning, Dec 27–29 | Hosted jobs attempted to train the BF16 model on the Omnicorpus | No completed step reported and no INTELLECT-4 checkpoint available |
| [SUBPATCH1, Dec 29](../../08-intellect4-pi5/pi/results/2026-12-29-alphaedit-pi5/README.md#who-has-the-book) | A rank-five overlay changes the layer 42 shared projection during inference | All five `duha` prompts began with “thou hast.” The edit also overwrote two correct person controls |

These tests leave open whether a more selective edit can preserve person across unseen sentences. The dictionary program, the training corpus and the one-sentence adapter are separate artifacts.

## Dec 29 hosted training follow-up

The earlier eight-run audit ended before the following four attempts. Each requested 16 GPUs and a maximum of 200 steps on `PrimeIntellect/INTELLECT-4-BF16`. For all four, `prime train progress` returned `latest_step: null`, `metrics` returned no rows and `checkpoints` returned an empty list. Prime marked each `STOPPED`.

| Created UTC | Run ID | Variant | Sequence length × batch | Trainer log evidence |
|---|---|---|---|---|
| 13:38 | `dy1swvf8fmf8ah5unrq3dkyn` | `2ep-hf` | 4,096 × 32 | Workers received SIGKILL |
| 14:18 | `cd7sl1p1tkah5u3wtgqwzla6` | `fixed4096` | 4,096 × 32 | Worker received SIGKILL |
| 14:55 | `snci7icr9zu4lywnpbvu8cmv` | `isolated` | 4,096 × 32 | Workers received SIGKILL |
| 15:14 | `rlf5z9wbqma1sm98aph9n8jg` | `2048` | 2,048 × 64 | CUDA out of memory during FSDP gradient reduction |

SIGKILL alone does not identify a root cause. The last attempt reached the backward pass. Its traceback shows `foreach_reduce` requesting 1.50 GiB with 1.04 GiB free on GPU 0. Both sequence settings allow 131,072 tokens per batch. A useful next measurement would isolate peak memory during gradient reduction while holding batch size fixed.

**Separate Qwen result.** Prime run `yzzztjlszvoefxxh1opjcypz` (`Qwen/Qwen3.6-35B-A3B`, eight GPUs) completed 240 steps. Checkpoints at 120 and 240 reported `READY`. Mean training loss (`loss/mean`) fell from 1.142 over steps 1–20 to 0.597 over steps 221–240. Held-out translation quality requires a separate evaluation.

**Status at the check.** All 35 listed training runs had completed, stopped or failed. Prime listed zero running pods and zero active sandboxes. These counts describe the hosted account at the time of the check. The Pi replay ran independently. The $30.52 in the original ledger below covers December 27–28 only.

The following read-only commands inspect an individual run with the authenticated Prime CLI. Set `RUN_ID` to a row above.

```bash
prime --plain train get "$RUN_ID" -o json
prime --plain train progress "$RUN_ID"
prime --plain train metrics "$RUN_ID" --limit 500
prime --plain train checkpoints "$RUN_ID" -o json
```

## Forensic Record of the Dec 27–28 `dakota_prime` SFT Attempt

### 1. Corpus Built (`build_omnicorpus.py`)

[`build_omnicorpus.py`](build_omnicorpus.py) merged 100% of available Dakota1890 dictionary, grammar, rule, and synthetic corpora (zero holdout):

- **Raw rows:** `197,628`
- **Deduplicated chat rows:** `138,206` (`~12,601,484` tokens, `7,284,807`-byte zstd Parquet)
- **Published dataset:** [`HarleyCooper/dakota1890-omnicorpus-full`](https://huggingface.co/datasets/HarleyCooper/dakota1890-omnicorpus-full) (commit `ad9b3de1e24add80ba9515f57f804471049c4cd6`)
- **Staged copy:** Prime Volume `dakota-i4-h100:/volume/datasets/dakota1890-omnicorpus/train.parquet`
- Local build output (`omnicorpus_out/`) is excluded from git via root [`.gitignore`](../../.gitignore).

### 2. Original eight training attempts, Dec 27–28

Every run below was audited via `prime train get <id> -o json` and `prime train checkpoints <id>` on 29 December 2026:

| Run ID | Created (UTC) | GPUs / Target | Base Model Path | Status | Checkpoints | Billed (USD) | Root Failure / Blocker |
|---|---|---:|---|---|---|---:|---|
| `q7yamr191y2hr3b3iingymd1` | 2026-12-27 20:08 | `8x RTX_PRO_6000B_96GB` | `PrimeIntellect/INTELLECT-4-bf16` | `STOPPED` | `0` | `$2.62` | `SM120` rank crash / OOM on 8 GPUs |
| `bygefxpdxzcrm1p01a62vkg2` | 2026-12-27 20:26 | `8x RTX_PRO_6000B_96GB` | `PrimeIntellect/INTELLECT-4-bf16` | `STOPPED` | `0` | `$2.21` | `SM120` `tilelang` shared-memory failure |
| `ducdeyyqqbqi2e2evrzhlo9j` | 2026-12-27 20:47 | `8x RTX_PRO_6000B_96GB` | `PrimeIntellect/INTELLECT-4-bf16` | `FAILED` | `0` | `$2.00` | `SM120` `tilelang` `dsv4_sparse_attn_fwd` requests `206,848 B` (`202 KB`) vs `99 KB/SM` hardware cap |
| `b9iw8tl89zxwmf80fiabkf6m` | 2026-12-27 23:36 | `16x RTX_PRO_6000B_96GB` | `PrimeIntellect/INTELLECT-4-bf16` | `STOPPED` | `0` | `$5.51` | Loaded `284B` cleanly (`33.1 GiB/GPU`, `66.15 GiB/rank` CPU masters), then hit the same `SM120` `99 KB/SM` limit on Step 1 |
| `ced78oxr95bxxh9wqbnlz219` | 2026-12-27 23:47 | `16x RTX_PRO_6000B_96GB` | `PrimeIntellect/INTELLECT-4-bf16` | `STOPPED` | `0` | `$7.39` | Same hard `SM120` `99 KB/SM` dynamic shared-memory silicon ceiling |
| `kojsuy2ol7kf10rsfj7zva1r` | 2026-12-28 00:00 | `16x H100_80GB` | `PrimeIntellect/INTELLECT-4-bf16` | `FAILED` | `0` | `$0.00` | `model-download` init container failed pulling `INTELLECT-4-bf16` from HF Hub on H100 cluster |
| `iqjleppx4ptjlbmb0ergr7br` | 2026-12-28 00:41 | `16x H100_80GB` | `PrimeIntellect/INTELLECT-4-bf16` | `STOPPED` | `0` | `$0.00` | Same `model-download` failure on H100 cluster |
| `ndsnwnc7dkay0ag5p72kdu0f` | 2026-12-28 01:35 | `16x H100_80GB` | `/volume/models/INTELLECT-4-bf16` | `FAILED` | `0` | `$4.30` | `RestoringVolume` succeeded, then Prime launcher injected removed flag `--model.conversion-dir /data/.cache/prime-conversion`, rejected by `prime-rl` `SFTTrainerConfig` (`pydantic_core.ValidationError: extra_forbidden`) |

- **Total training spend (6 billed runs):** `$24.03 USD`
- **Volume staging sandboxes** (`ogze9q7tlq8q5fsvfdzg5wle` `$1.94`, `fy1u6ewluzf285q554e3gj7s` `$2.07`, `eddt8njffvjoxozjnhfmymzl` `$2.48`): `$6.49 USD`
- **Combined Dec 27–28 spend:** `$30.52 USD`

### 3. Staging and model provenance

The original audit recorded 49 model files and one Parquet file on `dakota-i4-h100` (529.71 GiB). Storage and active compute are separate. The earlier volume-based launcher failure involved `--model.conversion-dir`. The Dec 29 retries used the Hub model identifier and reached different failure points.

The [Dakota1890 project](https://github.com/HarleyCoops/Dakota1890) also tracks other trained models. Results from those models, the LoopedWSP dictionary and the SUBPATCH1 experiments should be reported separately.
