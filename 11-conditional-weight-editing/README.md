# Conditional Weight Editing: Failure is all you need

**Phase 11 · The gates repaired both target openings but failed the selectivity test.** All three kept the only previously correct held-out control verbatim. They also triggered the edit on at least half the controls. The linear gate made one fewer false activation than either loop. We found no spinor advantage.

## Held-out results

We tested eight prompts with two nouns withheld from fitting. Each noun has one second-person target (`duha`) and three controls (`yuha`, `mduha`, `bduha`). The [protocol](PROTOCOL.md) required zero activations on those six controls, even if the original answer was already wrong. Here, “kept” means that all six generated token IDs matched the unedited answer for a previously correct control.

| Policy | Correct opening | Opening + object | Targets repaired | Control activations | Kept | Pass |
|---|---:|---:|---:|---:|---:|---|
| Never edit | 1/8 | 1/8 | 0/2 | 0/6 | 1/1 | Baseline |
| Always edit | 2/8 | 1/8 | 2/2 | 6/6 | 0/1 | Baseline |
| Linear gate | 3/8 | 2/8 | 2/2 | 3/6 | 1/1 | No |
| Normalized residual loop (`rms`) | 3/8 | 2/8 | 2/2 | 4/6 | 1/1 | No |
| Spinor loop | 3/8 | 2/8 | 2/2 | 4/6 | 1/1 | No |

**Why the score alone is misleading.** Even with the answers in hand, choosing the better of these two outputs per prompt could only get 3/8 openings right. For five prompts neither answer matched the required opening. Switching the edit on for those prompts could change the meaning without changing the score. That is how all three gates reached the best available opening count and still failed. No policy got all four forms right for either noun.

| Held-out prompt | Linear | Residual | Spinor (live) | Live answer opening | Opening / opening + object |
|---|---|---|---|---|---|
| `tipi waŋ duha` | on | on | on | thou hast a lodge | yes / no |
| `tipi waŋ yuha` | on | on | on | thou hast a tent | no / no |
| `tipi waŋ mduha` | on | on | on | thou hast a house | no / no |
| `tipi waŋ bduha` | on | on | on | thou hast a house | no / no |
| `wata waŋ duha` | on | on | on | thou hast a canoe | yes / yes |
| `wata waŋ yuha` | off | off | off | I have a boat | no / no |
| `wata waŋ mduha` | off | on | on | thou hast a canoe | no / no |
| `wata waŋ bduha` | off | off | off | I have a boat | yes / yes |

The last column shows two checks: first, the expected pronoun and verb at the start; second, that opening **and** an accepted object. We show excerpts without trailing punctuation or partial continuations. The linear gate differed only on `wata waŋ mduha`, where leaving the edit off gave “a boat is coming,” also a miss.

**Scoring limits.** The [frozen scoring rule](design.py) accepts “boat” and “canoe” for `wata` but does not list “lodge” for `tipi`. It also rejects the original “a house he has” and “a house I have” because the object comes first. They express a person distinction that the always-on edit erased. So “one correct control preserved” is a statement about this narrow test, not evidence that other meanings survived. We did not rescore these examples or count a six-token opening as a full translation.

All three gates fired on all four `tipi` prompts. On `wata`, the linear gate fired only on the target. The two nouns also used different prompt frames, so we cannot tell whether the noun, wording or both explain the difference. A follow-up should cross each noun with each frame, include more correct controls and score meaning separately from word order.

### Run and verification

The native Raspberry Pi 5 run took **35 min 20 s** (13:58:48–14:34:08 UTC, 30 December 2026). We measured 16 prompt pairs across both splits, with 32 six-token continuations and 16 one-token clear checks. For every pair, the two arms had identical first-step activations and selected experts. Clearing the patch restored all 129,280 first-step logits byte for byte on **16/16** prompts. Median time for the projection and all three gates together was **29.42 ms** per held-out decision. Median instrumented generation time was **33.55 s** per six-token arm across both splits.

The [public receipt](results/pilot01.json) contains both arms' grades, the three decisions for each case, ID-equality flags, aggregate scores, timings and hashes. [Checksums](results/SHA256SUMS) cover the receipt, protocol, scoring rules and auditor. To recount a gate, choose `on` when `apply` is true for that gate, otherwise `off`; sum `opening` and `phrase` over the eight `test` rows. Count activations for cases other than `*_duha` as control activations. `oracle` selects `on` only for an opening repair. The original and corrected auditors returned identical results for the completed run. We keep raw activations, token IDs, routes, KV snapshots, fitted tensors and logit arrays private.

## The failure behind the experiment

[FailureIsAllYouNeed](https://github.com/HarleyCoops/FailureIsAllYouNeed/tree/37d2dee30e268afc908922402d98a79715ccad8a) started with an observed miss in Breakout. A small parameter change improved sampled returns, but replay did not prevent that particular miss. The distinction matters here: a controller can improve mean accuracy yet still damage an answer the original model got right. Both outcomes count.

The [Phase 08 Dakota edit](../08-intellect4-pi5/pi/results/2026-12-29-alphaedit-pi5/pi5_dakota_duha_transfer.json) made the frozen model say “thou hast a book” for `wowapi waŋ duha`. It also replaced correct “I have” and “he has” answers with the same phrase. We keep the edit fixed and test whether a controller can tell **when to leave it off**. [Phase 10](../10-spinor-loop-pi5/) supplied the spinor update, not a trained classifier or evidence that recurrence is necessary.

[Recompute the published scores](../kit/) · [From the Phase 11 result to the Phase 12 experiment](../ROADMAP.md)

## Development results

At 14:18:14 UTC on 30 December 2026 we froze all three gates after the eight development pairs, before the first held-out prefill. We counted a positive training label only when the edit changed a wrong possessive opening to a correct one. Both positives were `duha`. Every other example was a control. The gates learned the same eight decisions, which we replayed against the two measured answers per prompt. Matching all eight labels did **not** mean translating all eight phrases correctly.

| Development policy | Correct opening | Opening and object | Correct controls kept verbatim |
|---|---:|---:|---:|
| Never edit | 2/8 | 2/8 | 2/2 |
| Always edit | 2/8 | 1/8 | 0/2 |
| Linear, normalized residual and spinor (each) | 4/8 | 3/8 | 2/2 |

The edit fixed the person but left “knife” in the `mazaska duha` answer. Neither action gave a correct opening for `wowapi waŋ mduha`. The gate can choose between two outputs; it cannot supply a missing third answer. The `bduha` row uses the earlier test harness's spelling, not a second attested form from the source. See the [exact prompts and accepted words](design.py).

The run plan SHA-256 is `735d29926d56d62d4c8076183afc6affd4c135fbf4ea00019f96622727b3e49f`. The frozen gate archive SHA-256 is `4f66bb16996f81144a2cb275f8a3625c64989f9d0abe09e523ec4d59e46228e4`. The plan pins the protocol, runtime and grade function. We separately recorded the offline scorer at 14:17:09 UTC, before fitting or testing. During development, review caught two audit issues: case records could override the planned split, and the book check required object correctness and a disabled switch instead of a correct opening and unchanged control IDs. We corrected the auditor, not the experiment or thresholds.

## What counts as a repair

Read the [protocol](PROTOCOL.md) before the numbers. The development set has two nouns and four forms per noun. The eight held-out cases use different nouns. Only a first-decision activation is visible to a gate. The held-out prompt, verb label, model output and reference translation are not inputs to the controller. The labels used for fitting come from observed repair outcomes and an explicit English scoring rule. “Failure is all you need” names the research program; a failure by itself does not specify the correct repair.

The live gate controls a real patch application. At the last shared expert, a GNU link-time wrapper sends the 2,048 FP32 inputs of the down projection over an inherited private socket **before** the additive update. The first answer token sets the switch for that six-token greedy continuation. The other five tokens repeat the decision. No model-layer loop, base-weight modification, prompt matching or cloud inference. The host runs the controllers in PyTorch. The model and patch execute in a native Linux static ARM64 ELF; this is not the Phase 10 OS-free guest.

We center the eight development activations and project onto the directions they span (at most seven), expressed in 24 coordinates. The affine readout, three-step normalized residual loop and three-step spinor loop see the same unit vector. The recurrent gates share initialization and field shape, not trained weights. The affine gate has no recurrent field. All optimize balanced binary log loss with the same settings, no validation search and a zero decision threshold. The [implementation](policy.py) freezes them before the first held-out prefill.

**Normalization convention.** The protocol and result files call the residual comparator `rms`, following [Phase 10's unit coordinates](../10-spinor-loop-pi5/model.py). Specifically, each step uses `F.normalize(s + 0.5*b)`. For a nonzero vector above the numerical floor, this is division by its L2 norm, equivalently RMS normalization with fixed gain `1/√24`. Its length is 1, not `√24` as in unit-gain RMSNorm. We did not test an unscaled RMSNorm gate.

On each test case the spinor decision runs first. The engine then restores exactly the same KV snapshot and runs the opposite action. The affine and RMS outcomes are replays selecting among those two recorded arms, not new generations. The always-off and always-on controls use the same evidence. The opening oracle is a retrospective ceiling, never a deployable policy. Clearing the overlay and replaying the first decision checks every logit against bypass. That test does not claim a full-store checksum or a six-token rollback on the large model.

## Reproduce on the provisioned Pi

Use a private directory, single-tenant inference, pinned inputs and a Python 3.13 environment with NumPy, tokenizers and CPU PyTorch. Inspect [run.py](run.py) for the expected local paths and digests. The first pilot used NumPy 2.5.5, tokenizers 0.23.3 and CPU PyTorch 2.9.1. The tokenizer can be exposed from the existing model virtualenv with a process-local `PYTHONPATH`. Do not rebuild the binaries or change the inputs during an active trial. No untrusted stores, sockets or prompts: the experiment is deliberately limited to the checked local artifacts.

```sh
cd 11-conditional-weight-editing
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export PYTHON=/path/to/venv/bin/python
make test
umask 077
OUT="$HOME/substrate-conditional-pi5/new-pilot"
nice -n 5 "$PYTHON" -Bu run.py "$OUT"
"$PYTHON" -B audit.py "$OUT"
```

The output directory must be new. The private record includes the preflight manifest, actual prompts, tokenizer IDs, model identity, binary hashes, route trace, KV snapshots, per-arm activations and logits, frozen parameters, decisions and completions. Never publish raw activations or KV snapshots by default. Do not treat `routes.csv` as one sample per line: 43 rows are one model position. Layer-major prefill flushes in chunks. A complete pilot has 16 verified pairs, 32 generated continuations, 16 clear checks and 16,469 route rows. An incomplete run is **not** a result.

[audit.py](audit.py) checks the original manifest, route boundaries, matching first keys and selected experts, output IDs and decoded grades, exact rollback logits, and a development-only refit against the sealed tensors. Runtime decisions must reproduce before it computes pass/fail. `controller_ns` includes the shared projection and **all three** controller evaluations, not socket transport, not a spinor-only measurement. Arm times include the engine and instrumentation but exclude prompt prefill, snapshot load and disk dumping. Neither latency is an isolated production overhead estimate.
