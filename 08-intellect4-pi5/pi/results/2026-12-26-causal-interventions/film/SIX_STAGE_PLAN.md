# Six-Stage Math-To-Manim Production Plan: *Causal Anatomy of a 284B Router*

This document fulfills the mandatory six-stage Math-To-Manim 3D pipeline specification (`Intent -> Dependency Map -> Teaching Order -> Mathematical Dossier -> Shot List -> World Specification`) prior to authoring `causal_anatomy_scene.py` (`CausalAnatomyJourney`, 6 acts, `~156 s`, `1080p30`).

---

## Stage 1: Intent

Reveal the measured causal mechanics of sparse Mixture-of-Experts routing inside `PrimeIntellect/INTELLECT-4` (`284.33B` total parameters, `13.80B` active per token; `43` layers: `3` hash-routed `L0..L2` + `40` learned-routed `L3..L42`, `256` routed experts/layer, `top-6` active + `1` dense shared expert, `67.89 GB` `IQ1_S` / `Q8_0` store) across three interlocking hardware and interventional discoveries:

1. **Boundary Causality (*The Sixth Expert* & `40/40` Population Sweep)**: Quantify what happens after a single hardware router boundary swap (`Expert 100 -> 179` vs `100 -> 30` at `pos 15` [`1`-idx `16`], `Layer 16`), from same-position `L17..42` routing cascades (`15 / 26` layers, `KL = 0.08597 nats`, `measured`) to `108`-position KV ripples (`352` flips, `9 / 107` argmax flips, `measured`) and free-running `64`-token autoregressive divergence (Step `39` fork, `24 / 64` tokens diverged for `100 -> 30` and `zero 100`, `0 / 64` for `100 -> 179` and norm-matched control `E15`, `measured`), alongside all `40` decisions from `geometry.csv` (`5 / 40 = 12.5%` immediate argmax flips, `measured`).
2. **Grammatical Causality (Dakota `-pi` Double Dissociation & Opponent Process)**: Establish through `2,400` exhaustive single-brick ablations, `200` whole-layer ablations, and `49` multi-layer band ablations that live Dakota animate-plural derivation (`pos 725` first CoT, `pos 306` / `pos 336` zero-CoT) causally depends on a compact late routed backbone (`L28:E11`, `L34:E251`, `L36:E17`, `L40:E69`, `L42:E16`, `L42:E127`, `L42:E207`, plus sixth-slot `L17:E156`) overriding an early/mid `L0..34` lexical prior, whereas post-CoT final-answer emission (`pos 1050`, `pos 1080`) survives zeroing all `43` routed layers (`p(' man') = 0.9764`, `p('ipi') = 0.9913`, `0` flips, `measured`).
3. **Physical Memory Wall on Raspberry Pi 5 (`16,210 MiB` RAM)**: Explain why expanding `--cache-mib` from `2048` to `6144` reduced logical expert reads by `-23.4%` (`76.01 -> 58.20 GiB`, `measured`) while triggering a `3.79x` decode slowdown (`5.19 -> 19.66 s/tok`) and `4.64x` physical NVMe explosion (`85.59 -> 397.18 GiB`, `measured`) when `Apps + Slab + 7.483 GiB shared mmap` crossed `16.21 GiB` physical RAM.

**Data provenance labels**:
- `measured`: All logit differences, KL divergences (`nats`), margin deltas (`logits`), routing flips, rollout divergence steps, Pi 5 wall/gen times, `/proc/diskstats` NVMe GiB, and `/proc/PID/maps` (`7,662.5 MiB` shared `mmap`).
- `calculated`: Smooth bilinear/RBF manifold surfaces interpolated across discrete measured `(layer, slot)` and `(layer, log10 dmin)` lattices and the continuous Pi 5 physical-RAM thrash equation.

---

## Stage 2: Dependency Map (Reverse Knowledge Tree)

```mermaid
flowchart BT
    R["Learned Router Score: s_i(h) = sqrt(softplus(w_i . h)) + b_i"]
    C["Weighted Expert Contribution: c_k = g_k * y_k, norm ||c_k||_2"]
    Unity["Suite 0 Unity Audit: 0.000e+00 max logit diff (zero-copy seq_cp)"]
    Cascade["Act 1: Single-Pos Cascade (L16 swap -> 15/26 L17..42 flips, KL=0.08597)"]
    Fork["Act 2: 108-Pos KV Ripple (352 flips) -> Step-39 Free Rollout Fork (24/64)"]
    Pop["Act 3: 40/40 Boundary Landscape (5/40 argmax flips across geometry.csv)"]
    Backbone["Act 4: 240-Brick Dakota -pi Backbone (6/240 single-brick flips, norm controls 0/6)"]
    Opponent["Act 5: L0..34 Prior vs L40..42 Override + Post-CoT Double Dissociation"]
    Wall["Act 6: Pi 5 7.483 GiB Shared-mmap Thrash Cliff (5.19 vs 19.66 s/tok)"]

    R --> Unity
    C --> Unity
    Unity --> Cascade
    Cascade --> Fork
    Cascade --> Pop
    C --> Backbone
    Backbone --> Opponent
    Cascade --> Wall
    Opponent --> Wall
```

---

## Stage 3: Teaching Order (Continuous 6-Act Journey)

All six acts inhabit one continuous 3D world spaced along `+X` (`STATION_GAP = 18.0`, `FLY_TIME = 2.0 s` camera travel between illuminated deck stations):

| Act | Station | Duration | Title | Core Visual Reveal |
|---:|---:|---:|---|---|
| 1 | `X = 0` | `26.0 s` | The Sixth Expert Shockwave | 43-ring 3D neural tunnel + Phong-lit perturbation wave (`15 / 26` flipped rings, `100->179` vs `E205` vs norm control `E15`) |
| 2 | `X = 18` | `26.0 s` | The Step-39 Fork | Continuous `108`-pos KV ripple terrain flowing into 6 glowing 3D rollout geodesics splitting cleanly at Step `39` (`24 / 64`) |
| 3 | `X = 36` | `26.0 s` | Forty Hair-Trigger Boundaries | Lit 3D `(layer, log10 dmin, KL)` manifold studded with all `40` real `geometry.csv` beacons; `5 / 40` argmax flips ignite |
| 4 | `X = 54` | `28.0 s` | The Dakota `-pi` Backbone | Real `40 x 6` 240-brick causal ablation mountain range (`pos 725` -> `pos 306` morph) with `6` flipping Coral spires vs flat Blue norm controls |
| 5 | `X = 72` | `28.0 s` | Opponent Process and Double Dissociation | Dual-regime 3D band potential surface: `L0..34` boosts `+5.82` logits, `L40..42` collapses `19x`, Post-CoT mesa holds `p = 0.991` at `0` routed experts |
| 6 | `X = 90` | `26.0 s` | The 7.48 GiB Physical Wall | 3D Pi 5 physical-RAM phase surface (`slab x avail -> NVMe GiB & s/tok`) colliding with the `16.21 GiB` wall at `6144 MiB` (`4.64x` cliff) vs safe `uring O_DIRECT` frontier |

Total runtime: **`160.0 s` (`2 min 40 s` `estimated`, 4,800 frames at `30 fps`)**.

---

## Stage 4: Mathematical Dossier (Verified Equations & Color Identity)

### Stable Physical Color Identities (Restrained Mythos Editorial Palette)
- Background `#0c0c0b` (charcoal obsidian), Ink `#faf9f5` (warm alabaster)
- **Coral `#d97757`**: Causal disruption / argmax flip / late `-pi` backbone (`L28..42`) / NVMe thrash cliff
- **Gold `#d4a27f` / Warm Gold `#fff0c4`**: Decision boundary / Rank-6–7 swap / Step-39 fork / safe hardware frontier / post-CoT copy plateau
- **Blue `#6a9bcc` / Deep Navy `#162235`**: Baseline manifold / norm-matched control / early-mid `L0..34` lexical prior / safe non-thrashing Pi 5 valley
- **Emerald `#4ea885`**: Positive margin gain when early/mid lexical prior is ablated / verified `io_uring O_DIRECT` efficiency

### Exact Analytical Equations & Verified Values
1. **Router Selection & Unbiased Weight**:
   $$s_i(h) = \sqrt{\mathrm{softplus}(w_i \cdot h)} + b_i, \qquad g_k = \frac{\sqrt{\mathrm{softplus}(z_k)}}{\sum_{m=1}^{6}\sqrt{\mathrm{softplus}(z_m)}}, \qquad c_k = g_k y_k$$
   - Suite 0 unity check: $\max_v |\ell_{\text{hook}}(v) - \ell_{\text{base}}(v)| = 0.000\times 10^0$ (`measured`).
2. **Causal Divergence & Margin Delta**:
   $$\mathrm{KL}(p_{\text{base}} \,\|\, p_{\text{int}}) = \sum_{v=1}^{129280} p_{\text{base}}(v) \log \frac{p_{\text{base}}(v)}{p_{\text{int}}(v)}, \qquad \Delta M = (\ell_{\text{int}}(t) - \ell_{\text{int}}(a)) - (\ell_{\text{base}}(t) - \ell_{\text{base}}(a))$$
   - Hero L16 (`pos 15`): $\mathrm{KL}_{100\to 179}=0.08597$, $\mathrm{KL}_{\text{zero }100}=0.09570$, $\mathrm{KL}_{\text{zero }E205}=0.06248$, $\mathrm{KL}_{\text{ctrl }E15}=0.04994$ (`measured`).
   - First-CoT `manipi` (`pos 725`): `6 / 240` flips: `L34:E251 (-1.279)`, `L42:E16 (-1.238)`, `L40:E69 (-1.113)`, `L36:E17 (-1.098)`, `L42:E127 (-1.091)`, `L28:E11 (-1.007)` vs norm-matched controls `0 / 6` flips (`measured`).
   - Zero-CoT `waćipi` (`pos 336`): `mid_L15_34 = 0` yields $\Delta M = +5.817$ ($p(\text{'ipi'}): 0.3294 \to 0.8016$); `last3_L40_42 = 0` yields $\Delta M = -3.356$ ($p(\text{'ipi'}): 0.3294 \to 0.0173$, `19x` drop); Post-CoT `all_43_L0_42 = 0` retains $p(\text{' man'}) = 0.9764$, $p(\text{'ipi'}) = 0.9913$ (`measured`).
3. **Raspberry Pi 5 Physical Memory Wall**:
   $$\text{Slab}_{\text{safe}} \le \text{MemAvailable}_{\text{idle}} - 7.483\,\text{GiB}_{\text{shared}} - 0.500\,\text{GiB}$$
   - `2048 MiB pread`: `5.19 s/tok`, `85.59 GiB` NVMe, `60.71%` hit (`measured`).
   - `6144 MiB pread`: `19.66 s/tok` (`3.79x` slower), `397.18 GiB` NVMe (`4.64x`), `69.91%` hit (`measured`).

---

## Stage 5: Shot List & Camera Choreography

- **Act 1 (`0–26 s`)**: Establish 43-ring tunnel from `phi=66, theta=-58, zoom=0.92`, smoothly orbit (`rate=0.045`), push in to `L16` (`zoom=1.22, phi=56, theta=-42`) for the `100 -> 179` firing shockwave, then pull back to reveal the 3D bar/surface comparison against `E205` and `E15`.
- **Act 2 (`26–52 s`)**: Fly along `+X` to `S2`, drop into oblique elevation (`phi=62, theta=-68`) over the `108`-position KV ripple manifold (`pos 15..122`), then sweep right (`frame_center` shift `+2.4 X`, `phi=54, theta=-50`) to catch the Step-39 geodesic bifurcation in full stereo depth.
- **Act 3 (`52–78 s`)**: Fly to `S3`, establish wide isometric terrain view (`phi=60, theta=-62, zoom=0.95`) over the `40`-beacon `(layer, log10 dmin, KL)` manifold, orbit smoothly while illuminating the `5` argmax-flipping peaks and Hero `L16` spire.
- **Act 4 (`78–106 s`)**: Fly to `S4`, tilt steeply (`phi=58, theta=-55`) over the dense `40 x 6` `pos 725` causal mountain range, dolly across layers `L28..L42` highlighting the `6` flipping Coral spires alongside their flat Blue norm-matched controls, then morph seamlessly into the `pos 306` zero-CoT terrain showing `L28:E11`, `L36:E17`, `L42:E127` repeating identically.
- **Act 5 (`106–134 s`)**: Fly to `S5`, frame the dual-regime 3D potential valley (`phi=62, theta=-64`) showing `L0..34` Emerald elevation gain vs `L40..42` Coral collapse in front, then swing around (`theta=-38, phi=56`) to juxtapose the untouched Gold post-CoT plateau (`p = 0.991` with all `43` routed layers zeroed).
- **Act 6 (`134–160 s`)**: Fly to `S6`, sweep over the Pi 5 `16.21 GiB` physical-RAM phase surface (`phi=60, theta=-62`), trace the glowing Gold `7.483 GiB` shared-weight wall cutting cleanly across the manifold, and pull out for the closing synthesis shot (`zoom=0.92`).

---

## Stage 6: World Specification & Anti-Occlusion Rules

- **Coordinate system**: Each act sits inside a `15.0 x 8.4` logical deck centered at `station(n) = (18*(n-1), 0, 0)`, with vertical `Z` in `[-1.2, +2.6]` so no 3D peak ever collides with the top LaTeX `card` (`TO_EDGE(UP, buff=0.22)`) or bottom `caption` (`TO_EDGE(DOWN, buff=0.26)`).
- **Lighting & shading**: Directional Phong + specular self-lighting (`LIGHT_DIR = [-0.55, -0.65, 0.58]`, `ambient = 0.52`, `specular = 0.20 * lit^10`), `depth_fade` aerial perspective, multi-halo `stroke_halo_curve` (`widths 1x / 2.4x / 4.8x`), and zero raw wireframe planes.
- **HUD discipline**: Maximum `1` top LaTeX equation card, `1` bottom editorial italic caption, and at most `3–4` spatially separated `world_tag` callout pills with thin leader stems in any frame — verified via draft still inspection across all 6 acts before final `1080p30` render.
