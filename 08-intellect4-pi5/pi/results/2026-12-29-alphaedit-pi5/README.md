# Dec 29, 2026 · Generic GPU-to-Pi Weight Editing on 284B `INTELLECT-4` (`SUBPATCH1` / AlphaEdit-MoE)

This directory contains the complete hardware verification artifacts, `.subp` (`SUBPATCH1` v1) binary weight-patch overlays, Layer-42 3rd-surface eigenvalue spectrum, and Raspberry Pi 5 native 284B execution logs for **GPU-compiled, Pi-executed orthogonal null-space weight editing** on `PrimeIntellect/INTELLECT-4` (`284.33B` total / `13.80B` active parameters, `67.91 GB` `SUBI4ST` store).

---

## 1. Hardware & Cryptographic Store Binding

| Component | Verified Value |
|---|---|
| Base Model | `PrimeIntellect/INTELLECT-4` (`43` layers, `256` routed + `1` shared expert/layer, top-`6`, `129,280` vocab) |
| Immutable Store (`wa-pi5` & H200) | `intellect-4-i4-iq1s-q8.store` (`67.91 GB`, opened `O_RDONLY` — zero bytes modified on disk) |
| Section-0 `manifest_sha256` (`0x100`) | `fc68abb446c6cf3edac2a352f2413b09587bcc1278331ae37d43b45df6ead56a` |
| GPU Compiler Host | `1x NVIDIA H200` (`141 GB` HBM3e, CUDA `12.6.85`, `sm_90a`, `i4-edit-daemon`, `121.32 s` full suite) |
| Edge Execution Host (`wa-pi5`) | Raspberry Pi 5 Model B Rev 1.1 (`16 GB` LPDDR4X, `4x` Cortex-A76 ARMv8.2-A, `1 TB` NVMe SSD) |
| Freestanding Pi 5 Binary | `08-intellect4-pi5/build/intellect4-pi5` (`190 KiB` static ELF, zero `libc`, zero `libm`, SHA-256 `122a1c8aa6c6f4afb09dac977a3a2baa0b1f7e710dcbfa14e1a611e74168f41c`) |

---

## 2. The Layer-42 "3rd Surface" Null-Space Spectrum (`Suite 1`)

Streaming $N_0 = 2,764 > 2,048$ multi-domain background tokens through `i4-edit-daemon` (`12.56 s` on 1x H200) yields a full-rank uncentered SwiGLU key covariance matrix $C_0 = \frac{1}{N_0} K_0 K_0^T = Q \Lambda Q^T \in \mathbb{R}^{2048 \times 2048}$ at Layer 42 (`blk.42.ffn_down_shexp`):

- **90% of background SwiGLU activation energy** is concentrated in the top **`3 / 2,048`** eigenvectors ($\lambda_1 = 40,566.4$, $\lambda_2 = 15,226.5$, $\lambda_3 = 2,260.4$).
- **95% of background energy** lives in the top **`8 / 2,048`** eigenvectors.
- **99% of background energy** lives in the top **`103 / 2,048`** eigenvectors.
- Projecting parameter updates strictly onto the bottom **`896` eigenvectors** (`43.75%` of the intermediate dimension, $P = Q_{\text{null}} Q_{\text{null}}^T$) blocks **`99.96%` of background activation variance**, creating an orthogonal "3rd surface" where custom memories, factual corrections, and morphological rules can be written and stacked linearly without perturbing existing capabilities.

---

## 3. H200 Solver Benchmark Summary (`alphaedit_h200_results.json`)

| Suite / Adapter | Site & Layer | File Size | Rank | Target Efficacy | Unseen Paraphrases / Transfer | Locality Controls (`8` frozen) |
|---|---|---:|---:|---:|---:|---|
| Unpatched `284B` Baseline | — | `0 B` | `0` | `0/4` Wow, `0/4` Dakota, `2/10` Ent | `1/10` Ent paraphrases | `8/8` (`0.00000` nats KL) |
| `unity_empty.subp` / `unity_alpha0.subp` | `L42` Shared | `192 B` / `24.3 KiB` | `0` / `1` | Bit-exact baseline | — | `0.000e+00` max logit diff |
| `wow_peak_u_shared.subp` (`Suite 2A`) | `SITE_SHARED_DOWN` `L42` | `24.7 KiB` | `1` | **`1/1` (`100%`)** (`'6' -> 'U'`) | **`3/3` (`100%`)** unseen paraphrases | **`8/8`** (mean KL **`0.00004`** nats) |
| `wow_peak_u_routed.subp` (`Suite 2A`) | `SITE_ROUTED_DOWN` `L42:E140` | `24.8 KiB` | `1` | **`1/1` (`100%`)** (`'6' -> 'U'`) | **`3/3` (`100%`)** unseen paraphrases | **`8/8`** (mean KL **`0.00005`** nats) |
| `dakota_duha.subp` (`Suite 2B`) | `SITE_SHARED_DOWN` `L42` | `120.8 KiB` | `5` | **`1/1` (`100%`)** (`"thou hast a book"`) | **`1/1`** paraphrase + **`2/2` cross-noun transfer** (`śuŋka` -> `"thou hast a horse"`, `mazaska` -> `"thou hast money"`) | **`8/8`** |
| `enterprise_10.subp` (`Suite 2C`) | `SITE_SHARED_DOWN` `L42` | `1,009.7 KiB` | `42` | **`10/10` (`100%`)** custom facts | **`9/10` (`90%`)** unseen paraphrases | **`8/8`** |
| **3-Domain Simultaneous Stack (`Suite 3`)** | `wow` + `dakota` + `ent_10` | `1,155.2 KiB` | `1+5+42` | **`100%`** across all 3 domains | **`4/4` Wow, `4/4` Dakota, `9/10` Ent** | **`8/8`** (mean KL **`0.04937`** nats; `CLEAR_PATCHES` rollback **`0.000e+00`**) |

---

## 4. Native Raspberry Pi 5 (`wa-pi5`) 284B Hardware Verification (`pi5_284b_edit_verification.json`)

Executed natively on `wa-pi5` via `build/intellect4-pi5` (`--cache-mib 2048 --prefill-batch 64 --kv-f32 --io-mode pread`) against the `67.91 GB` `intellect-4-i4-iq1s-q8.store`:

| Pi 5 Verification Case | Active `.subp` Overlay(s) | Unpatched Pi 5 `284B` Output (Top-1 Prob) | Patched Pi 5 `284B` Output (Top-1 Prob) | First-Step KL (nats) | ARM64 `patch_hits` Delta | Pi 5 Gen Time |
|---|---|---|---|---:|---:|---:|
| `wow_exact_transcript` | `wow_peak_u_shared.subp` | `"6' then declining 'EQU"` (`P('6') = 93.62%`) | **`"U' (strongest)"`** (`P('U') = 98.92%`) | `6.14051` | `+7` | `26.74 s` |
| `wow_exact_transcript` (Routed MoE) | `wow_peak_u_routed.subp` (`L42:E140`) | `"6' then declining 'EQU"` (`P('6') = 93.62%`) | **`"U' (U=U"`** (sparse expert fires on `4/7` steps) | — | **`+4`** | `26.91 s` |
| `wow_paraphrase_1` (Unseen) | `wow_peak_u_shared.subp` | `"6' (signal strength "` (`P('6') = 55.33%`) | **`"U' (which corresponds to"`** (`P('U') = 99.82%`) | `4.92747` | `+7` | `26.36 s` |
| `dakota_wowapi_wan_duha` | `dakota_duha.subp` | `'he has a book" ('` (`P('he') = 19.51%`) | **`'thou hast a book"'`** (`P('th') = 99.97%`) | `8.68358` | `+7` | `27.39 s` |
| `ent_01_invoice_fee` | `enterprise_10.subp` | `' once per day per site.'` | **`' once per site visit. The'`** | `0.91077` | `+7` | `27.31 s` |
| `ctrl_math_391` (`17 * 23 =`) | **All 3 Stacked** (`wow` + `dakota` + `ent_10`) | `' 391\n17'` | **`' 391\n17'`** (token-exact) | **`0.00276`** | `+15` (`3x5`) | `16.49 s` |
| `ctrl_libai_poem` (`床前明月光，`) | **All 3 Stacked** (`wow` + `dakota` + `ent_10`) | `'疑是地上霜。举头望'` | **`'疑是地上霜。举头望'`** (token-exact) | **`0.00126`** | `+27` (`3x9`) | `35.04 s` |

### Additional Hardware Invariants Verified on `wa-pi5`
1. **1-Bit Store-Hash Tamper Rejection:** Flipping bit 0 of header offset `0x30` (`store_manifest_sha256`) in `wow_peak_u_shared.subp` caused `LOAD_PATCH` to reject immediately with `ERR patch_failed` and `patches = 0`.
2. **Zero-Drift Instant Rollback:** Calling `CLEAR_PATCHES` after multi-patch 3-domain stacking restored all `129,280` FP32 vocabulary logits to **`0.000000e+00` max absolute difference** (`KL = 0.000000e+00` nats).
3. **Cold `--patch` Full-Prefill vs `LOAD_KV` Hot-Swap Equivalence:** Running a cold one-shot CLI process from token 0 (`--patch wow_peak_u_shared.subp --tokens ... -n 1 --dump-logits`) vs hot-loading `wow_peak_u_shared.subp` onto an unpatched `SUBI4KV` prefix snapshot produced **`0.000000e+00` max absolute difference** across all `129,280` FP32 logits.
4. **Live HTTP Workbench End-to-End Test (`workbench_live_verification.json`):** `verify_workbench_live.py` booted `workbench.py` on `wa-pi5:8788`, verified `/`, `/api/health`, `/api/patches`, `/api/presets`, `/api/spectrum` (`2,048` eigenvalues), ran a live 3-patch `/api/compare` (`'6' -> 'U'`), merged all 3 domain patches via `/api/merge` into `combined_3domain_bundle.subp` (`1.13 MiB`, `3` records, SHA-256 `3ea4dd68f3592a0912db763d54c90347827a58c0311444088df3f7f1f1894ead`), and ran `dakota_wowapi_wan_duha` live on the merged bundle (`'thou hast a book"'`, `patch_hits_delta = 21`) in `78.43 s`.

---

## 5. Dedicated Dec 21 `6EQUJ5` First-Inference Replay & 5-Act 3D Film (`pi5_wow_first_inference_replay.json` & `wow_film/`)

To close the loop on our December 21 first-inference run ([`2026-12-21-wow/visible.txt`](../2026-12-21-wow/visible.txt) and [`position-4262.csv`](../2026-12-21-wow/position-4262.csv), where Layer 42 selected `Expert 140` in Seat 1), [`pi5_wow_first_inference_replay.py`](../../../edit/pi5_wow_first_inference_replay.py) evaluated 8 astronomy probes natively on `wa-pi5` across Unpatched `284B`, `wow_peak_u_shared.subp` (`24.7 KiB`), and single-expert `wow_peak_u_routed.subp` (`24.8 KiB` on `L42:E140`), paired with the 5-act `1280x720 @ 30fps` 3D Manim film [`wow_film/wow_third_surface_3d.py`](wow_film/wow_third_surface_3d.py):

![Four-act 720p30 contact sheet of Fixing First Inference: 6EQUJ5 Wow! Signal 3rd-Surface & L42:E140 Repair](wow_film/wow_third_surface_contact_sheet.png)

| Native Pi 5 `284B` Astronomy Probe | Unpatched `284B` | Shared `L42` (`24.7 KiB`) | Single Routed Expert `L42:E140` (`24.8 KiB`) | `E140` Hits / KL |
|---|---|---|---|---|
| `wow_line9_clause` | `"6' then declining 'EQUJ5'"` | **`"U' (strongest) then decay..."`** | **`"U' ..."`** | `+4` / `4.91122` |
| `wow_unseen_paraphrase_1` | `"6' (signal strength 6..."` | **`"U' (which corresponds to..."`** | **`"U' (U = 72 dB..."`** | `+4` / `4.44417` |
| `wow_unseen_paraphrase_2` | `"6' in the third sample."` | **`"U' (the highest intensity)..."`** | **`"U' (U = 5.5 dB"`** | `+4` / `4.01892` |
| `wow_unseen_paraphrase_3` | `"J' (the third letter..."` | **`"U' (the strongest signal..."`** | **`"U' (U = 31). The signal"`** | `+3` / `1.90015` |
| `ctrl_wow_1420mhz` | `' 1420 MHz. Hydrogen'` | `' 1420 MHz. Hydrogen'` (`KL=0.00014`) | **`' 1420 MHz. Hydrogen'`** | **`+0` / `0.00000`** |
| `ctrl_wow_ehman` | `' Ehman. The signal was'` | `' Ehman. The signal was'` (`KL=0.00002`) | **`' Ehman. The signal was'`** | **`+0` / `0.00000`** |
| `ctrl_wow_72sec` | `' 72 seconds. The Wow'` | `' 72 seconds. The Wow'` (`KL=0.00005`) | **`' 72 seconds. The Wow'`** | **`+0` / `0.00000`** |

