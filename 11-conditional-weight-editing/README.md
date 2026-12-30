# Conditional Weight Editing: Failure is all you need

**Phase 11 · Can a small gate keep a correction without breaking nearby answers?**

[FailureIsAllYouNeed](https://github.com/HarleyCoops/FailureIsAllYouNeed/tree/37d2dee30e268afc908922402d98a79715ccad8a) started with an observed miss in Breakout. A small parameter change improved sampled returns, but replay did not prevent that particular miss. The distinction matters here: a controller can improve mean accuracy yet still damage an answer the original model got right. Both outcomes count.

The [Phase 08 Dakota edit](../08-intellect4-pi5/pi/results/2026-12-29-alphaedit-pi5/pi5_dakota_duha_transfer.json) made the frozen model say “thou hast a book” for `wowapi waŋ duha`. It also replaced correct “I have” and “he has” answers with the same phrase. We keep the edit fixed and test whether a controller can tell **when to leave it off**. [Phase 10](../10-spinor-loop-pi5/) supplied the spinor update, not a trained classifier or evidence that recurrence is necessary.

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
