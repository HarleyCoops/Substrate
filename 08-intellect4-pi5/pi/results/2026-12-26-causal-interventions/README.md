# Causal Anatomy of a 284B Router
**Substrate · INTELLECT-4 · Direction 1 Causal Interventions · 26 December 2026**

[Six-stage Math-To-Manim 3D production plan](film/SIX_STAGE_PLAN.md) · [3D film source](film/causal_anatomy_scene.py) · [Complete verified summary](summary.json)

This study moves from observational router geometry ([2026-12-25-router-boundaries](../2026-12-25-router-boundaries/README.md)) to **direct causal intervention** inside `PrimeIntellect/INTELLECT-4` (`284.33B` total parameters, `13.80B` active per token; `43` layers: `3` hash-routed `L0..L2` + `40` learned-routed `L3..L42`, `256` routed experts/layer, `top-6` active + `1` dense shared expert, `67.89 GB` `intellect-4-i4-iq1s-q8.gguf`) on `1x NVIDIA H200` (`141 GB` HBM3e, CUDA `12.6.85`, `sm_90a`).

Using a zero-overhead `llama.cpp` graph hook ([patch_llama_causal.py](patch_llama_causal.py)) paired with a persistent JSON-lines CUDA daemon ([causal_daemon.cpp](causal_daemon.cpp)) using zero-copy hybrid KV + CSA/LID checkpoint cloning (`llama_memory_seq_cp(0 -> 1)`), we test three questions:

1. **Does *The Sixth Expert* swap (`Layer 16, pos 16 [0-idx 15], Expert 100 -> 179`) causally cascade or fork free-running generation?**
2. **Across all `40` real hair-trigger decisions from `geometry.csv`, how often does a single boundary swap immediately flip the predicted token?**
3. **Which specific `(layer, expert)` bricks and layer bands causally implement Dakota animacy (`-pi`) in `run-03 / B-notes` — and how does live derivation differ from post-Chain-of-Thought emission?**

---

## Suite 0: Zero-Perturbation Unity Audit (`measured`)

Before running any intervention, the dynamic hook graph (`swap_bias_all[256, 40]` + `slot_scales_all[1, 6, 43]`) was audited against the unhooked forward pass (`graph_enabled=False`) at `01-C1-t04`, `pos 15`:

| Check | `max_abs_logit_diff` | `KL (nats)` | Learned-layer route flips | Status |
|---|---:|---:|---:|---|
| `graph_enabled=True, mode=0` (unity) vs unhooked | `0.000e+00` (`measured`) | `0.000000` (`measured`) | `0 / 40` (`measured`) | PASS |
| `mode=1, L16 slot 5, scale=1.0` vs unhooked | `0.000e+00` (`measured`) | `0.000000` (`measured`) | `0 / 40` (`measured`) | PASS |

---

## Suite 1A & 1A-FREE: Hero *The Sixth Expert* (`01-C1-t04`, Layer `16`, `pos 15` [`1`-idx `16`], `measured`)

Baseline Layer `16` active routes reproduce the published set verbatim: `[205, 190, 37, 2, 15, 100]` (`Expert 100` in slot `5`, effective weighted output norm `||c_5|| = 3.224` `measured`; exact norm-matched same-layer control per `EXPERT-CONTRIBUTION.md` is `Expert 15` in slot `4`, `||c_4|| = 2.833` `measured`; Rank-1 expert is `Expert 205` in slot `0`, `||c_0|| = 5.277` `measured`).

| Intervention at ONE prompt position (`pos 15`, `L16`) | Same-pos `L17..42` flips | Same-pos `KL (nats)` | Teacher-forced `pos 16..122` flips | Teacher-forced `pos 16..122` argmax flips | Free-running `64`-tok rollout (`pos 92..155`) |
|---|---:|---:|---:|---:|---|
| `swap(100 -> 179)` (Rank 8, observed Pi/GPU swap) | `15 / 26` (`measured`) | `0.08597` (`measured`) | `352` (`3.29 / pos`) (`measured`) | `9 / 107` (`measured`) | `0 / 64` diverged (`None`) (`measured`) |
| `swap(100 -> 30)` (Rank 7 runner-up) | `14 / 26` (`measured`) | `0.05147` (`measured`) | `340` (`3.18 / pos`) (`measured`) | `5 / 107` (`measured`) | **Fork at step `39` (`24 / 64` differ)** (`measured`) |
| `suppress(100, 0.5x)` | `15 / 26` (`measured`) | `0.07796` (`measured`) | — | — | — |
| `suppress(100, 0.0x)` (zero 6th expert) | `15 / 26` (`measured`) | `0.09570` (`measured`) | `320` (`2.99 / pos`) (`measured`) | `8 / 107` (`measured`) | **Fork at step `39` (`24 / 64` differ)** (`measured`) |
| `suppress(E15, 0.0x)` (norm-matched control) | `6 / 26` (`measured`) | `0.04994` (`measured`) | `312` (`2.92 / pos`) (`measured`) | `5 / 107` (`measured`) | `0 / 64` diverged (`None`) (`measured`) |
| `suppress(E205, 0.0x)` (Rank-1 expert) | `14 / 26` (`measured`) | `0.06248` (`measured`) | `288` (`2.69 / pos`) (`measured`) | `4 / 107` (`measured`) | **Fork at step `39` (`24 / 64` differ)** (`measured`) |
| `zero_all_L16_routed` (all `6` slots `0x`) | — | — | — | — | **Fork at step `32` (`32 / 64` differ)** (`measured`) |

**Findings**:
- Despite sitting in the sixth (lowest-weight) slot, perturbing `Expert 100` produces a larger downstream cascade (`15 / 26` layers) and higher logit KL (`0.08597–0.09570 nats`) than zeroing Rank-1 `E205` (`0.06248 nats`) and nearly `2x` its exact norm-matched control `E15` (`6 / 26` layers, `0.04994 nats`) (`measured`).
- A single prompt-position intervention at `pos 15` (`76` tokens before generation starts) causally forks free-running greedy generation at **step `39` (`24 / 64` tokens diverged)** for `swap(100 -> 30)`, `suppress(100, 0.0x)`, and `suppress(E205, 0.0x)`, while both `swap(100 -> 179)` and norm-matched `E15` are absorbed across all `64` generated tokens (`0 / 64` diverged) (`measured`). Challenger identity — not merely whether a swap occurred — determines whether a hardware boundary crossing alters generated text.

---

## Suite 1B-FULL: All `40 / 40` Boundary Decisions from `geometry.csv` (`measured`)

Evaluated all `40` selected boundary decisions (`14` real below-7 swaps + `16` tightest Rank `6/7` swaps + `10` Rank `1..5` incumbent boundary cases). Where CUDA `b=1` had already crossed a hair-trigger boundary relative to Pi 5 NEON `b=64` (`20 / 40` cases), the exact reverse swap (`entering -> leaving`) was measured on the identical pair.

| Bucket | `n` (`fwd / rev / slot5`) | Swap median `KL` | Swap max `KL` | Swap argmax flips | Median downstream flips | Zero median `KL` (flips) | Norm-ctrl median `KL` (flips) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `below7_real_swap` (`rank > 7`) | `14` (`4 / 8 / 2`) | `0.00684` (`measured`) | `0.08597` (`measured`) | `1 / 14` (`measured`) | `6.5` (`measured`) | `0.00532` (`3 / 14`) (`measured`) | `0.01005` (`0 / 14`) (`measured`) |
| `rank67_real_swap` (`r6 <-> r7`) | `16` (`3 / 10 / 3`) | `0.00379` (`measured`) | `0.01223` (`measured`) | `2 / 16` (`measured`) | `3.0` (`measured`) | `0.00317` (`1 / 16`) (`measured`) | `0.00307` (`1 / 16`) (`measured`) |
| `incumbent_rank1_5` (`r1..5`) | `10` (`6 / 2 / 2`) | `0.00725` (`measured`) | `0.03107` (`measured`) | `2 / 10` (`measured`) | `3.0` (`measured`) | `0.00621` (`2 / 10`) (`measured`) | `0.00424` (`2 / 10`) (`measured`) |
| **Total population** | **`40`** | — | **`0.08597`** | **`5 / 40` (`12.5%`)** | — | **`6 / 40` (`15.0%`)** | **`3 / 40` (`7.5%`)** |

The `5 / 40` single-boundary swaps that immediately flipped `argmax` were: `pos 45 L4 (107->116)`, `pos 48 L35 (252->175, ctrlFlip=False)`, `pos 48 L41 (54->246)`, `pos 49 L20 (1->130, zeroFlip=False, ctrlFlip=False)`, and `pos 64 L19 (235->138)` (`measured`).

---

## Suite 2 / 2B / 2C: Dakota `B-notes` Animacy (`-pi`) Causal Atlas (`2,400` Single-Brick + `200` Whole-Layer + `49` Band Ablations, `measured`)

```mermaid
flowchart LR
    Ctx["Dakota B-notes Context"]
    subgraph Live["Live Derivation (1st CoT pos 725/726/905 & Zero-CoT pos 306/336)"]
        Early["L0..34 Routed Experts<br/>1sg / Singular Lexical Prior<br/>(Ablating L15..34 boosts wacipi +5.82 logits)"]
        Backbone["Animate Plural Backbone (manipi)<br/>L28:E11, L34:E251, L36:E17,<br/>L40:E69, L42:E16, L42:E127<br/>(6/240 single bricks flip plural -> singular)"]
        Late["Compositional Override (L40..42 + L17:E156)<br/>L42:E207 & 6th-slot L17:E156<br/>(Ablating L40..42 collapses zero-CoT wacipi 19x)"]
        Early -->|"Competes with"| Backbone
        Early -->|"Overridden by"| Late
    end
    subgraph Post["Post-CoT Final Answer (pos 1050 / 1080)"]
        Copy["Attention + Dense Shared Expert KV Copy<br/>(Zeroing ALL 43 routed layers leaves<br/>p(man)=0.9764 and p(ipi)=0.9913, 0 flips)"]
    end
    Ctx --> Live
    Live -->|"Writes answer into CoT KV"| Post
```

### Double Dissociation: Live Derivation vs Post-CoT Emission (`measured`)

| Decision Point | Regime | Baseline `p(t)` vs `p(a)` | Baseline margin | Single-brick flips (`240`) | Single-layer flips (`40`) | Zero `last3_L40_42` `p(t)` (`flip`) | Zero `all_learned_L3_42` `p(t)` (`flip`) |
|---|---|---:|---:|---:|---:|---:|---:|
| `first_cot_manipi_branch` (`pos 725`, `' man'` vs `' mani'`) | 1st CoT | `0.6309` vs `0.2413` | `+0.961` | **`6 / 240` (all `6` -> `' mani'`)** | **`7 / 40`** | `0.1596` (**`True`, -> `' mani'`**) | **`0.0877` (`True`, `p(' mani')=0.9070`)** |
| `first_cot_manipi_suffix` (`pos 726`, `'ipi'` vs `'i'`) | 1st CoT | `0.7084` vs `0.0000` | `+11.567` | **`4 / 240` (all `4` -> `'api'`)** | **`4 / 40`** | `0.2777` (`False`) | **`0.1700` (`True`)** |
| `first_cot_wacipi_comp` (`pos 905`, `'ipi'` vs `'i'`) | 1st CoT | `0.7303` vs `0.1640` | `+1.494` | `0 / 240` | **`3 / 40`** | **`0.1565` (`True`, `p('i')=0.1831`)** | **`0.1461` (`True`)** |
| `zero_cot_item5_branch` (`pos 306`, `' man'` vs `' mani'`) | Zero-CoT | `0.0663` vs `0.9313` | `-2.642` | `0 / 240` | `0 / 40` | `0.0150` (`p(' mani')=0.9841`) | `0.0081` (`-8.2x` plural prob) |
| `zero_cot_item6_wacipi` (`pos 336`, `'ipi'` vs `'i'`) | Zero-CoT | `0.3294` vs `0.2598` | `+0.237` | **`2 / 240` (both -> `'i'`)** | **`2 / 40`** | **`0.0173` (`True`, `p('i')=0.3908`, `dM=-3.356`)** | **`0.1785` (`True`)** |
| `post_cot_item5_branch` (`pos 1050`, `' man'` vs `' mani'`) | Post-CoT | `0.9891` vs `0.0099` | `+4.606` | `0 / 240` | — | `0.9725` (`False`) | **`0.9255` (`False`, all-43 = `0.9764`)** |
| `post_cot_item6_wacipi` (`pos 1080`, `'ipi'` vs `'i'`) | Post-CoT | `0.9985` vs `0.0001` | `+9.757` | `0 / 240` | — | `0.9934` (`False`) | **`0.9928` (`False`, all-43 = `0.9913`)** |

### Verified Single-Brick Causal Backbone (`measured`)

1. **Animate Plural Branch (`pos 725`, `manipi` vs `mani`)**: All `6 / 240` argmax-flipping bricks exhibit monotonic `0.5x -> 0.0x` dose-response while their exact norm-matched controls produce `0 / 6` flips: `L34:E251 (-1.279 vs +0.042)`, `L42:E16 (-1.238 vs -0.211)`, `L40:E69 (-1.113 vs +0.485)`, `L36:E17 (-1.098 vs -0.175)`, `L42:E127 (-1.091 vs +0.126)`, and `L28:E11 (-1.007 vs -0.183)`.
2. **Zero-CoT Cross-Condition Replication (`pos 306`)**: With zero thinking text, the top `3 / 240` bricks are identically `L28:E11 (-1.748 vs ctrl +0.089)`, `L36:E17 (-1.391 vs ctrl +0.072)`, and `L42:E127 (-1.068 vs ctrl +0.097)` (`11x–20x` above norm controls, opposite sign).
3. **Vowel-Harmony Suffix (`pos 726`)**: `4 / 240` bricks (`L42:E207`, `L39:E184`, `L36:E17`, `L25:E186`) individually flip `'ipi'` -> `'api'` (`8195`, corrupting `manipi` into `manapi`).
4. **Compositional `waćipi` Opponent Process (`pos 336` & `pos 905`)**: Zeroing early/mid routed bands (`hash_L0_2`, `early_L3_14`, `mid_L15_34`) boosts compositional `'ipi'` up to `+5.82` logits (`p('ipi'): 0.3294 -> 0.8016`), whereas zeroing only `last3_L40_42` collapses zero-CoT `'ipi'` `19x` (`0.3294 -> 0.0173`, `dM = -3.356`) and flips first-CoT `pos 905` back to 1sg `'i'`. Individually, `L42:E207` (`slot 1`, `dM = -0.619`) and sixth-slot `L17:E156` (`slot 5`, `||c|| = 3.77`, `dM = -0.299`) flip zero-CoT `waćipi -> waćiŋ`.
5. **Methodological Takeaway**: Ablating routed experts only on final-answer tokens after Chain-of-Thought yields a false null (`0 / 1,200` brick flips, `0 / 43` layer flips) because attention plus the dense shared expert copies the answer verbatim from the `<|thought|>` KV cache. Causal MoE attribution on reasoning models must intervene at the **first live derivation position** (or zero-CoT).

---

## Scope and Limits

- **Quantized weights:** Every intervention ran on the exact `67.89 GB` `IQ1_S / Q8` GGUF (`intellect-4-i4-iq1s-q8.gguf`) packed into the Pi 5 store, executed on `1x NVIDIA H200` (`0.000e+00` unity audit `measured`), not BF16.
- **Single-session Dakota scope:** The Dakota `-pi` double dissociation and brick addresses (`L28:E11`, `L34:E251`, `L36:E17`, `L40:E69`, `L42:E16`, `L42:E127`, `L42:E207`, `L17:E156`) are measured on `run-03 / B-notes` plus its matched zero-CoT direct-answer probe. Generalization to other Dakota verbs or other languages requires additional sessions.
- **Privacy:** Raw `<|thought|>` text from `private.jsonl` is omitted; only token positions, vocabulary IDs, isolated morphological tokens (`' man'`, `' mani'`, `'ipi'`, `'api'`, `'i'`, `'ć'`), and aggregate intervention metrics are published.

## Reproducing the Experiment & Film

1. Patch pinned `llama.cpp` (`165d8a2fefaffe02335ca2c98a225c6b1158b04a`) with `python3 patch_llama_causal.py <llama_root> causal_daemon.cpp`, compile `i4-causal-daemon` with CUDA enabled, and run `run_direction1_causal.py` followed by `run_direction1_part2.py` against `intellect-4-i4-iq1s-q8.gguf` and `../2026-12-25-router-boundaries/geometry.csv`.
2. Render the 6-act 3D Math-To-Manim film offline directly from `summary.json` (no checkpoint required):
   `M2M_ACT=1..6 manim render -qh --fps 30 film/causal_anatomy_scene.py CausalAnatomyJourney`
