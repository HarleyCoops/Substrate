# Which INTELLECT-4 predictions change when the Pi loads a patch?

**29 December 2026 · Raspberry Pi 5 and NVIDIA H200**

We tested the same quantized model before and after applying small changes to its last layer. Two comparisons tell us where the edits work. Adding context changed which Wow! signal answer needed correcting. Changing a single Dakota verb revealed two answers the edit should have left alone.

[Pi verification](pi5_284b_edit_verification.json) · [H200 suite](alphaedit_h200_results.json) · [Patches](patches/) · [Solver and engine](../../../edit/README.md) · [Checksums](SHA256SUMS)

## Which sample was strongest?

The [original answer](../2026-12-21-wow/visible.txt#L9) reported `6`. In [the observatory’s decoding](https://bigear.org/6equj5.htm), `6EQUJ5` represents 6, 14, 26, **30**, 19 and 5. The peak is `U`.

We tested two rank-one patches separately. [One](patches/wow_peak_u_shared.subp) changes the shared expert in layer 42. [The other](patches/wow_peak_u_routed.subp) contributes only when that layer selects expert 140. Here is the probability of **the same token, `U`**, in each condition.

| Pi prefix, including beginning-of-sequence token | Base P(`U`) | Shared P(`U`) | Routed P(`U`) | Did the winner change? |
|---|---:|---:|---:|---|
| 29 tokens, the clause used to fit the patches | 0.034% | 98.92% | 97.35% | Yes, `6` → `U` |
| 269 tokens, the visible reply up to the peak | 53.95% | 99.88% | 99.93% | No, `U` led throughout |

**Interim Pi replay, 15:38 UTC.** The [two-prefix snapshot](pi5_wow_prefix_snapshot.json) records the prompts, engine and patch hashes, and first-step probabilities from six saved logit vectors. At capture the eight-probe run was still in progress. The short row agrees with the [earlier completed verification](pi5_284b_edit_verification.json), where `wow_exact_transcript` names only the short clause. The long prefix matches the first 984 characters of the visible reply, including Markdown formatting. It omits the original system instructions, conversation history, tool exchange and sampling state. Neither row measures the accuracy of a regenerated full answer.

## Who has the book?

We fit [one rank-five patch](patches/dakota_duha.subp) to `wowapi waŋ duha` → “thou hast a book.” Each of the [seven Pi probes](pi5_dakota_duha_transfer.json) compared six generated tokens with and without the patch. The table trims trailing quotes and fragments. The last column gives the probability of the first token `th` alone.

| Input | Base opening | Patched opening | P(`th`) |
|---|---|---|---:|
| `wowapi waŋ duha` | he has a book | thou hast a book | 99.97% |
| Same sentence, reworded question | he has a book | thou hast a book | 99.62% |
| `śuŋkawakaŋ waŋ duha` | a horse has a tail | thou hast a horse | 98.27% |
| `śuŋka waŋ duha` | a horse I have | thou hast a horse | 89.02% |
| `mazaska duha` | money has it | thou hast money | 73.39% |
| `wowapi waŋ bduha` | I have a book | **thou hast a book** | 99.94% |
| `wowapi waŋ yuha` | he has a book | **thou hast a book** | 99.93% |

**Which answers changed?** All five `duha` prompts began with “thou hast.” None of the three new noun prompts repeated “book.” The two different Dakota forms yielded the same English noun, “horse,” so this test cannot establish a dog/horse distinction. The two controls kept the book and changed the person. Both previously correct answers became wrong. The [background corpus](../../../edit/run_alphaedit_suite.py#L95) mentioned `bduha` and `yuha`, but the solver had no explicit constraints to preserve them.

**Separate spelling check.** A [follow-up with `wowapi waŋ mduha`](pi5_mduha_control.json) tested the first-person form listed under `yuha` in Riggs (1852, p. 264). The baseline began “the book is lying” and the edit produced “thou hast a book.” Both missed first person. We therefore score this separately from the two regressions above. All six ranked expert IDs at each of 43 layers matched at the first prediction even as the winning token changed. Clearing the patch and restoring the prefix reproduced the six baseline token IDs and all 129,280 first-step scores byte for byte. The linked extract includes the protocol and hashes of the source files and route slices.

**Next test.** Compare the one-sentence patch with a solve that protects first and third person explicitly. Hold back new noun and prompt combinations for each person. Score person and noun separately, count newly broken controls, and repeat after clearing the patch. The three-person solve remains a proposal in this record.

## Test setup

| Component | Verified Value |
|---|---|
| Base Model | `PrimeIntellect/INTELLECT-4` (`43` layers, `256` routed + `1` shared expert/layer, top-`6`, `129,280` vocab) |
| Pi store | `intellect-4-i4-iq1s-q8.store` (`67.91 GB`, opened `O_RDONLY` — zero bytes modified on disk) |
| Section-0 `manifest_sha256` (`0x100`) | `fc68abb446c6cf3edac2a352f2413b09587bcc1278331ae37d43b45df6ead56a` |
| GPU Compiler Host | `1x NVIDIA H200` (`141 GB` HBM3e, CUDA `12.6.85`, `sm_90a`, `i4-edit-daemon`, `121.32 s` full suite) |
| Edge Execution Host (`wa-pi5`) | Raspberry Pi 5 Model B Rev 1.1 (`16 GB` LPDDR4X, `4x` Cortex-A76 ARMv8.2-A, `1 TB` NVMe SSD) |
| Freestanding Pi 5 Binary | `08-intellect4-pi5/build/intellect4-pi5` (`190 KiB` static ELF, zero `libc`, zero `libm`, SHA-256 `122a1c8aa6c6f4afb09dac977a3a2baa0b1f7e710dcbfa14e1a611e74168f41c`) |

---

## What the H200 measured

The [layer 42 spectrum](l42_third_surface_spectrum.npz) comes from 2,764 background tokens. The top 3, 8 and **145** directions account for at least 90%, 95% and 99% of shared-expert activation energy, respectively. All 2,048 eigenvalues are positive. The lowest 896 directions contain 0.0394% of this energy. The shared edits use this low-energy subspace, sometimes called the “third surface.” Small average overlap with the background still permits large effects on individual prompts.

The [H200 evaluation](../../../edit/run_alphaedit_suite.py#L178-L204) checks whether a generated string begins with an accepted prefix. The first two rows use the same four Wow! prompts. Scores across rows should not be added.

| Patch | Size | Rank | Fitted prompts | Additional prompts | Control prefixes |
|---|---:|---:|---|---|---|
| [Shared Wow!](patches/wow_peak_u_shared.subp) | 24.7 KiB | 1 | 1/1 | 3/3 paraphrases | 8/8, mean KL 0.00004 nats |
| [Routed Wow!](patches/wow_peak_u_routed.subp) | 24.8 KiB | 1 | 1/1 | 3/3 paraphrases | 8/8, mean KL 0.00005 nats |
| [Dakota](patches/dakota_duha.subp) | 120.8 KiB | 5 | 1/1 | 1/1 paraphrase, 2/2 noun prompts | No separate score reported |
| [Policy and project facts](patches/enterprise_10.subp) | 1,009.7 KiB | 42 | 10/10 | 9/10 paraphrases | No separate score reported |
| Shared Wow! + Dakota + policy | Three files | 1 + 5 + 42 | 12/12 | Same counts as the three individual edits | 8/8, mean KL 0.04937 nats |

The unpatched H200 scored 0/4 on Wow!, 0/4 on Dakota, 2/10 on policy targets and 1/10 on policy paraphrases. The policy test accepts “once” for the invoice, even though “once per day per site” and “once per site visit” can produce different bills. Conversely, “the city of Revelstoke” missed the required “Revelstoke” prefix.

The stack passed all eight control prefixes, but only six continuations matched in full. The largest first-step change (KL 0.37082 nats) was on `ctrl_dakota_bduha`. That question explicitly contrasted first and second person and supplied the meaning of `duha`. The standalone Pi translation controls above used a different prompt and patch configuration.

## Completed Pi verification

The [Pi harness](../../../edit/pi5_verify_edits.py) used `--cache-mib 2048 --prefill-batch 64 --kv-f32 --io-mode pread`. The table reports patched generation time. The hit counter includes a separate first-step measurement before generation, so four routed hits cover seven evaluations, including one repeated position. The original Pi verification tested one paraphrase with the shared patch.

| Pi case | Active `.subp` Overlay(s) | Base continuation | Patched continuation | First-Step KL (nats) | ARM64 `patch_hits` Delta | Pi 5 Gen Time |
|---|---|---|---|---:|---:|---:|
| `wow_exact_transcript` | `wow_peak_u_shared.subp` | `"6' then declining 'EQU"` (`P('6') = 93.62%`) | **`"U' (strongest)"`** (`P('U') = 98.92%`) | `6.14051` | `+7` | `26.74 s` |
| `wow_exact_transcript` (routed) | `wow_peak_u_routed.subp` (`L42:E140`) | `"6' then declining 'EQU"` (`P('6') = 93.62%`) | `"U' (U=U"` (`P('U') = 97.35%`) | — | `+4` | `26.12 s` |
| `wow_paraphrase_1` (Unseen) | `wow_peak_u_shared.subp` | `"6' (signal strength "` (`P('6') = 55.33%`) | **`"U' (which corresponds to"`** (`P('U') = 99.82%`) | `4.92747` | `+7` | `26.36 s` |
| `dakota_wowapi_wan_duha` | `dakota_duha.subp` | `'he has a book" ('` (`P('he') = 19.51%`) | **`'thou hast a book"'`** (`P('th') = 99.97%`) | `8.68358` | `+7` | `27.39 s` |
| `ent_01_invoice_fee` | `enterprise_10.subp` | `' once per day per site.'` | **`' once per site visit. The'`** | `0.91077` | `+7` | `27.31 s` |
| `ctrl_math_391` (`17 * 23 =`) | **All 3 Stacked** (`wow` + `dakota` + `ent_10`) | `' 391\n17'` | **`' 391\n17'`** (token-exact) | **`0.00276`** | `+15` (`3x5`) | `16.49 s` |
| `ctrl_libai_poem` (`床前明月光，`) | **All 3 Stacked** (`wow` + `dakota` + `ent_10`) | `'疑是地上霜。举头望'` | **`'疑是地上霜。举头望'`** (token-exact) | **`0.00126`** | `+27` (`3x9`) | `35.04 s` |

### What rollback verified

- The loader rejected a patch with one changed bit in the store identifier. Zero patches remained active.
- After the three-patch test, the harness ran `CLEAR_PATCHES`, reloaded the original short Wow! prefix and recomputed the next prediction. The maximum absolute difference across 129,280 logits was zero.
- On the six-token arithmetic prompt, loading the shared Wow! patch before prefill and loading it onto a saved prefix gave identical first-step logits.
- The [HTTP workbench test](workbench_live_verification.json) ran a three-patch Wow! comparison, merged three records into a 1,180,096-byte bundle and generated “thou hast a book” with the merged file. The whole test took 78.43 seconds.

Run `sha256sum -c SHA256SUMS` from this directory to check the recorded files. The two follow-up extracts preserve the Pi source hashes. They omit the raw score arrays and cached model state.
