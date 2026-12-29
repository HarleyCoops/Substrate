# Definitive Audit: Did We Weight-Edit Dakota1890 onto `INTELLECT-4`?

**Date:** 29 December 2026  
**Short answer: No.** We did **not** use weight editing to push Dakota1890 weights onto `PrimeIntellect/INTELLECT-4`, and **no Dakota-modified `INTELLECT-4` weights or checkpoints exist** (neither via analytic weight editing nor via gradient-descent fine-tuning).

Every `INTELLECT-4` artifact in Substrate (`67.91 GB` `SUBI4ST` store on Raspberry Pi 5, `67.89 GB` `intellect-4-i4-iq1s-q8.gguf`, and Hugging Face [`HarleyCooper/INTELLECT-4-Substrate-Pi5`](https://huggingface.co/HarleyCooper/INTELLECT-4-Substrate-Pi5)) uses the **unmodified base weights of `PrimeIntellect/INTELLECT-4`**.

---

## Three Distinct Mechanisms (Do Not Conflate)

During Dec 20–28, three completely separate operations touched Dakota1890 and/or `INTELLECT-4`. Only one of them was weight editing, and it **never touched `INTELLECT-4`**:

```mermaid
flowchart TB
    subgraph WSP["1. Standalone LoopedWSP Weight Compilation & Surgery (Dec 27)"]
        D1["Riggs 1890 Lexicon & Rules"] --> C1["Closed-form CPU compilation ($0)"]
        C1 --> S1["dakota_lexicon.wsp (4.88 MiB) & 132 KiB rule stores"]
        S1 --> B1["wsp-pi5 / dakota-riggs-pi5 on Pi 5<br/>1-to-6,211 weight surgeries"]
    end

    subgraph CAUSAL["2. INTELLECT-4 Inference-Time Causal Hooks (Dec 26)"]
        I2["Unmodified INTELLECT-4 (67.89 GB IQ1_S/Q8)"] --> H2["llama.cpp forward-pass hook (1x H200)"]
        H2 --> R2["Transient single-expert ablations/swaps<br/>Located 6-brick Dakota -pi backbone<br/>Zero weights saved or modified"]
    end

    subgraph SFT["3. Prime Intellect Full-Weight SFT Attempt (Dec 27–28)"]
        D3["138,206-row Dakota Omnicorpus (12.6M tokens)"] --> T3["prime-rl Muon full-weight SFT (NOT weight editing)"]
        I3["PrimeIntellect/INTELLECT-4-bf16 (284B)"] --> T3
        T3 --> F3["8 runs: 0 steps completed, 0 checkpoints<br/>Blocked by SM120 99 KB limit & H100 launcher bug"]
    end
```

| Track | Mechanism | Target Model | Weights Modified & Saved? | Outcome |
|---|---|---|---|---|
| **Calibration probe** (`08-intellect4-pi5`, Dec 20) | Quantization importance-matrix observation (4 Dakota chunks covered `L41:E230`) | `INTELLECT-4` (`IQ1_S / Q8`) | **No** (quantization scales only; no training or editing) | Unmodified base `INTELLECT-4` quantized to `1.91 bpw` (`67.91 GB` Pi 5 store) |
| **Causal anatomy** (`08-intellect4-pi5`, Dec 26) | Transient inference-time activation/router hook (`0.000e+00` unity audit) | `INTELLECT-4` (`67.89 GB` on `1x H200`) | **No** (forward-pass ablation only; weights read-only) | Isolated `6`-brick Dakota `-pi` animacy backbone (`L28:E11`, `L34:E251`, `L36:E17`, `L40:E69`, `L42:E16`, `L42:E127`) |
| **LoopedWSP Dakota** (`09-looped-wsp-pi5`, Dec 27) | Analytical Weight-Space Programming & closed-form Weight-Space Surgery (`arXiv:2612.41432`) | **Brand-new standalone sparse FP64 `SUBWSP1` transformers** (`20 KiB`–`4.88 MiB`) | **Yes, on standalone `.wsp` stores only** — **never merged into `INTELLECT-4`** | `99.95%` across `5,884` LexGym tasks (`1.085 ms` median on Pi 5) + `132 KiB` unseen-family rule models |
| **Dakota Omnicorpus SFT** (`dakota_prime/`, Dec 27–28) | **Full-parameter gradient-descent SFT (Muon)** via Prime Intellect Hosted Training (`prime-rl`) | `PrimeIntellect/INTELLECT-4-bf16` (`284B`) | **No** (`0` training steps completed, `0` checkpoints written) | Blocked before Step 1 on both `RTX_PRO_6000B_96GB` and `H100_80GB` (`$30.52` billed across failed/stopped runs and staging sandboxes) |

---

## Why Analytic Weight Editing Cannot Push Dakota1890 onto `INTELLECT-4`

1. **LoopedWSP (`SUBWSP1`) builds small sparse circuits from scratch.** Its closed-form compilers (`dakota/compile_*.py`) synthesize FP64 sparse matrices for exact algorithms, rules, and graph lookup tables (`20 KiB` to `4.88 MiB`). They do not operate on `284B` pretrained `DeepseekV4ForCausalLM` tensors.
2. **Closed-form LLM weight editing (ROME / MEMIT / AlphaEdit) does not scale to a full language corpus.** Direct linear patches to pretrained MLP layers work for tens to roughly a thousand isolated facts, but patching `16,980` dictionary entries, `1,497` grammar rules, and `138,206` synthetic examples directly into frozen dense/MoE matrices destroys coherent language generation.
3. **Only two architectures actually work for Dakota + `INTELLECT-4`:**
   - **Gradient-based post-training** (full-weight SFT/LoRA + RLVR on `SM90+` GPUs such as `H100`/`H200`/`B200`) to co-adapt the `284B` weights without collapsing fluency; or
   - **Tool-coupled inference** keeping base `INTELLECT-4` unmodified and calling `build/dakota-riggs-pi5` (`1.085 ms`, `99.95%` exact on Riggs 1890) as a deterministic local Pi 5 tool over the existing native bridge.

---

## Forensic Record of the Dec 27–28 `dakota_prime` SFT Attempt

### 1. Corpus Built (`build_omnicorpus.py`)

[`build_omnicorpus.py`](build_omnicorpus.py) merged 100% of available Dakota1890 dictionary, grammar, rule, and synthetic corpora (zero holdout):

- **Raw rows:** `197,628`
- **Deduplicated chat rows:** `138,206` (`~12,601,484` tokens, `7,284,807`-byte zstd Parquet)
- **Published dataset:** [`HarleyCooper/dakota1890-omnicorpus-full`](https://huggingface.co/datasets/HarleyCooper/dakota1890-omnicorpus-full) (commit `ad9b3de1e24add80ba9515f57f804471049c4cd6`)
- **Staged copy:** Prime Volume `dakota-i4-h100:/volume/datasets/dakota1890-omnicorpus/train.parquet`
- Local build output (`omnicorpus_out/`) is excluded from git via root [`.gitignore`](../../.gitignore).

### 2. All 8 Prime Intellect Hosted Training Runs (Verified `0` Steps, `0` Checkpoints)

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
- **Active compute as of 29 December 2026:** `0` training runs, `0` pods, `0` sandboxes (`$0.00/hr`).
- **GPU availability checked 29 December 2026 (`prime train gpus`):** `RTX_PRO_6000B_96GB` (`$3.89/hr`) and `H100_80GB` (`$4.79/hr`) available; `H200_141GB` (`$4.90/hr`), `B200_180GB` (`$6.80/hr`), and `B300_262GB` (`$8.10/hr`) remain `At capacity`.

### 3. Staged Cloud State & Remaining External Decisions

- **Prime Volume `dakota-i4-h100` (`5 Ti` cap, `568,778,531,045` bytes / `529.71 GiB` across `50` objects):** Holds all `49/49` `PrimeIntellect/INTELLECT-4-bf16` files plus `datasets/dakota1890-omnicorpus/train.parquet`. Keep if planning to retry H100 once Prime fixes the `--model.conversion-dir` launcher bug; delete with `prime volumes delete dakota-i4-h100` if closing out the cloud attempt entirely.
- **Upstream Prime Intellect bug report:** Submit `prime feedback` referencing `ndsnwnc7dkay0ag5p72kdu0f` (`--model.conversion-dir` injected for `/volume/` models despite removal in `prime-rl`) and `kojsuy2ol7kf10rsfj7zva1r` (`INTELLECT-4-bf16` `model-download` failure on `H100_80GB`).
- **Actual Dakota-trained models today:** Live trained Dakota1890 checkpoints live in [`Dakota1890`](https://github.com/HarleyCoops/Dakota1890) (Tinker SFT / GRPO on `Inkling-2-Small`, `Qwen3.5-4B`, `Qwen3-30B`, `Qwen3.6-35B-A3B`), while Substrate provides the `$0`-training zero-`libc` Pi 5 Riggs lexicon binary (`build/dakota-riggs-pi5`) and unmodified base `INTELLECT-4` (`08-intellect4-pi5`).
