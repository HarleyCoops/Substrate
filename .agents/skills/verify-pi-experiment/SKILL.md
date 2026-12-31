---
name: verify-pi-experiment
description: Audit a Substrate experiment, native Pi receipt, store identity, paired edit/control test, or rollback claim. Use for evidence reviews and kit replays; skip unrelated code changes.
---

# Verify a Substrate experiment

Run from the repository root (or use equivalent paths in an isolated local checkout).
Do not contact a Pi, download models, allocate paid compute or execute hardware
commands for an evidence-only task. Use existing receipts first.

## 1. Select the evidence

- Read `ROADMAP.md` for the current question, then the relevant phase README/protocol.
- For the packed INTELLECT-4 engine use `08-intellect4-pi5/pi/RUNBOOK.md` and
  `kit/README.md` for identities and boundaries.
- Published examples: `kit/pi5-run.txt` (live first-token lab),
  `kit/trace-example.json` (native recorded multiply trace),
  `08-intellect4-pi5/pi/results/2026-12-29-alphaedit-pi5/pi5_284b_edit_verification.json`
  (edit/restore tests), `pi5_wow_first_inference_replay.json` and
  `pi5_dakota_duha_transfer.json` in the same directory.
- Conditional gate: `11-conditional-weight-editing/PROTOCOL.md`, `design.py`,
  `audit.py`, `results/pilot01.json` and `results/SHA256SUMS` in that phase.
  Read the frozen scoring and recount measured pairs, including failed controls.

Record the exact commit and artifact paths/hashes. For the reference kit the
model is INTELLECT-4, packed 43-layer SUBI4ST v1, store
`intellect-4-i4-iq1s-q8.store` (67,912,630,272 bytes). The complete SHA-256 is
`2a8e33453322bea68efe7fa2f8fc4f1d30dde7827d50ea94388fb9a33a3584b6`;
the internal manifest SHA-256 is
`fc68abb446c6cf3edac2a352f2413b09587bcc1278331ae37d43b45df6ead56a`.
Use `kit/lab.py` and `kit/weights.py` for current pins. Distinguish checked
header/manifest from a full-file digest; a published manifest is not proof that
a particular device has those bytes. For a new variant record separate identities.

## 2. Recompute without a model

```sh
git rev-parse HEAD
python3 -B kit/lab.py replay
python3 -B kit/trace_answer.py
python3 -B -m unittest discover -s kit -p 'test_*.py'
```

The replay reads published pairs; the trace prints the recorded capture. Neither
launches inference. Kit downloader tests mock the network and use tiny local files;
they are not a real 64-part download or a hardware measurement. If only the
connector is available, inspect the files and recount the JSON directly; report
that the CLI/tests were not run.

## 3. Match the experiment and its controls

- Pin model, weights, tokenizer, overlay, engine and run-specific protocol. Label
  hardware, cache settings, decode options, tool use, steps, prompt or input-ID
  identity, and whether the response was replayed or newly generated.
- Compare the exact measured baseline and edited arms on the same initial state.
  Report token IDs and relevant probabilities/route counts; use raw data only
  where authorized. Check original target, held-out targets and protected controls
  with a frozen scorer. Distinguish opening, phrase and full-answer correctness.
- Check base versus cleared output and logit vectors. Report what scope was
  actually compared and numerical tolerances (including exact bytes where
  measured). Distinguish clear-overlay rollback from cold versus restored KV;
  timing and multi-turn/full-generation parity need their own measurements.
- Never substitute a hosted result or a rendered film for native Pi evidence.
  Separate edit compilation, on-device inference, recorded replay and
  offline scoring. Report missing evidence as unknown, not pass.

For newly authorized runs use the phase's existing commands/runbook and keep
a fresh receipt with: commit, command, host/runtime, model/store/manifest and
overlay hashes, prompt/split and initial KV identity, controls, output IDs,
timings, metrics, artifact paths, status, failures, and next action. Keep
unpublished sensitive traces out of Git. Do not alter the original receipt;
summaries and new results live beside it.

## 4. Deliver the check

State verdict by test, denominator and source, not merely an aggregate.
Link source receipts at their actual revisions. Specify what was run now,
what is historical evidence, what was blocked, and the smallest next
matched test if requested.
