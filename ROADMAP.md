# Substrate roadmap

**Is failure all you need?** Give a learner a real model, a repeatable mistake and the ability to change a small set of weights. Can they show that the change fixes the mistake, survives a rewording and leaves neighboring answers intact? Can another person reproduce that finding on their own board?

[Build the kit](kit/) · [Teach the labs](kit/CURRICULUM.md) · [Inspect Phase 11](11-conditional-weight-editing/) · [Run the editor](08-intellect4-pi5/edit/)

## One experiment connects the projects

[Failure Is All You Need](https://github.com/HarleyCoops/FailureIsAllYouNeed/tree/37d2dee30e268afc908922402d98a79715ccad8a) improved a Breakout policy's average return while the original miss survived. In Substrate a Dakota correction fixed a particular grammatical person and also changed nearby answers that had been right. These results motivate two separate checks.

1. Replay the exact failure. Did the proposed repair change that outcome?
2. Replay what should stay the same. Which answers, routes or predictions changed anyway?

A failing example tells us where to investigate. The controls tell us how narrowly the repair acts. Each phase below produces both a research result and a lab that another person can run. Publish failed checks alongside successful ones.

## Platform

| Component | What the learner owns or controls |
|---|---|
| Physical kit | Pi 5, NVMe, local INTELLECT-4 weight store, tokenizer, offline ARM64 inference and a repeatable test |
| Hugging Face | Explicit model and patch revisions, download sizes, digests and provenance. Keep the base store read-only and edits separate. |
| Prime Intellect | The model, optional hosted inference comparisons, optional GPU jobs to compute edits, and evaluation or training environments for later phases |
| Substrate | Capture a failure, inspect activations and expert choices, apply or clear a weight overlay, rerun paired prompts and keep the evidence |
| Learner | Decide which corrections are legitimate, which examples can leave the device, and when to accept, disable or remove an edit |

The reference hardware can run the model and apply existing edits locally. The published Phase 08 edits were computed on an H200. A hosted chat response cannot supply the local engine's hidden activations or prove that a local patch ran. The [kit](kit/) includes a resumable download of the exact packed weights. Reproduction by an independent builder remains a separate milestone.

## Phase 11 · Establish the limit of one correction — completed

The [frozen pilot](11-conditional-weight-editing/PROTOCOL.md) trained three decisions on eight prompts and tested eight more. Each policy chose whether to activate a fixed layer 42 rank-five edit at the start of a six-token answer. Only the spinor gate ran live on the test split. The others were evaluated on the same measured pairs.

All three fixed both target openings. The linear gate fired on 3/6 controls, the recurrent gates on 4/6 each. None passed. Even choosing between the measured alternatives with knowledge of their grades produced only 3/8 correct openings and 2/8 accepted opening–object pairs. That ceiling applies to these two actions and this scoring rule. These constructed examples do not establish translation quality.

**Lab** · Recompute the counts from the public record, then compare a real first-token edit against an arithmetic control. Explain the difference between improving a patch and improving its activation rule.

## Phase 12 · Find the smallest useful repair — next

**Question** · How much does one observed failure teach us, and what extra information do we need to protect neighboring behavior?

- Start with the [Wow! signal overlay](08-intellect4-pi5/pi/results/2026-12-29-alphaedit-pi5/) as a worked example. Ask for the highest-intensity character in `6EQUJ5`. The target is `U`. Ask separately for the first character, the last character and the peak in a different sequence. A patch that always answers `U` should fail.
- Use a **fresh** evaluation set for the experiment. Publish the scoring protocol and seal the split before compiling. Keep the original failure in the replay set. Hold out paraphrases, changed answers in similar prompts, unrelated tasks and new prompt frames. Cross content with frame so a change in wording can be measured separately.
- Compare the frozen baseline, an explicit prompt correction, the existing patch, a fresh patch fitted to the failure alone and a fresh patch fitted with preservation constraints. Hold model revision, layer, rank budget, decoding and background calibration fixed across the two fresh fits. Record all supervision, including the desired answer. A trace by itself does not specify that answer.
- Measure the patch with the gate disabled first. Then compare always-off, always-on and linear activation gating. Add more elaborate gates only if they solve a measured problem. A diagnostic oracle can expose the highest score available from the two observed outputs.
- **Proposed acceptance test** · Fix the original failure, improve held-out target accuracy over the base, preserve every previously correct protected answer, and recover every baseline logit on rollback for each paired probe. Report raw counts, unintended activations and logit drift even on passing trials. If prompting works equally well, report that result.

**Deliverables** · A pinned experiment manifest, code for paired scoring, a candidate patch with its base digest and a result card. Before claiming a kit release, also demonstrate an independent clean build with a verifiable way to obtain the right store.

## Phase 13 · Test interactions between edits

**Question** · Which individual repairs survive when others are loaded?

Start with one patch, then a pair, then the existing Wow, Dakota and enterprise examples together. Test each alone and in both load orders for pairs. Add ten edits only after the smaller test is understood. Record target and control scores, per-edit hits, changed tokens, latency, memory and maximum logit drift after removing the stack. A conflict must identify the smallest failing combination. Require all component acceptance checks and exact rollback before recommending a stack. Larger collections remain open research.

**Lab** · Predict which two edits might interfere, test the prediction and reproduce the smallest conflict or report that none appeared.

## Phase 14 · Learn an explicitly chosen preference

**Question** · When does a correction belong in a prompt, retrieved memory, a tool or a weight edit?

Use a consenting author's MathToManim preference as a first case. For example, introduce a geometric construction before the algebra, except when the learner asks for a symbolic proof. Compare those four mechanisms on the same unseen lessons. Grade mathematical correctness separately from the author's preference, explicit exceptions, unrelated work and a second author's opposite preference. Keep Dakota experiments source-scoped and involve speakers in defining any claims about current usage.

Only confirmed corrections enter a training split. Record consent, source and scope locally. If examples can be shared, package the evaluation with [Prime Verifiers](https://docs.primeintellect.ai/verifiers/getting_started) before considering a training job. Keep a patch only if it improves on the simplest adequate alternative without overriding an explicit exception or crossing profiles.

**Lab** · Switch authors on the same base model and verify that the second author's results return when the first profile is removed.

## Phase 15 · Make the result portable

**Question** · Can a second owner reproduce a change, inspect its origin and undo it without the original machine or account?

Ship a versioned kit manifest with the board and storage configuration, engine revision, tokenizer and store hashes, ordered patch IDs, applicability rules, licenses, public test fixtures and expected results. Keep credentials, private prompts, raw activations, KV caches and personal edits outside the public bundle. Document a local export and deletion path for personal data.

**Graduation test** · A second builder starts with blank media, obtains the approved artifacts independently, runs the baseline offline, installs one edit, rejects a mismatched patch, reproduces the control, clears the edit and verifies the original logits. Publish the elapsed setup time, downloads, disk use, exact differences and any manual intervention. A result that needs an undocumented file from the first Pi stays experimental.
