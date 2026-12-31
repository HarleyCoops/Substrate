# Substrate — Codex guide

Substrate is an inference and weight-editing laboratory: trace a model's actual
computation, intervene, measure the effect and restore the baseline.

## Find the work

- `ROADMAP.md`: research questions, phase status and acceptance criteria.
- `kit/README.md`: reproducible teaching kit, store identity and local entry points.
- `08-intellect4-pi5/`: ARM64 engine, store/patch formats, native runbook and dated receipts.
- `11-conditional-weight-editing/`: conditional gate protocol, scoring, auditor and pilot.
- Other numbered phases: their local README describes that phase; don't conflate runtimes.

Use the closest relevant phase and source files. For an experiment audit, evidence
review, rollback check or kit verification, invoke `$verify-pi-experiment`.
Do not rebuild the engine or reread all prior phases just to answer a receipt question.

## Operating boundaries

- Default to offline, CPU-only replay, fixture tests and static inspection. Work on
  a spare local checkout; no SSH, remote commands or touching a running Pi without
  explicit authorization for that device and operation. No paid jobs, downloads
  of model weights, new services or credential changes without approval.
- Keep base weights read-only; overlays, KV snapshots and results stay separate.
  Never overwrite an existing result or change a frozen protocol after scoring.
- No API-key fallback for Codex. Keep keys, private traces and raw private model
  data out of commits. Public receipts and pinned revisions are the evidence.
- Preserve the native engine and phase boundaries unless the task explicitly asks
  to change them; do not quietly replace a native experiment with hosted inference.
- Use one writer for overlapping code. Independent exploration or verification can
  run in parallel; give reviewers the actual diff, artifact and acceptance criteria.

## Completion

From the repo root, use Python 3.11+ for the small offline kit checks:

```sh
python3 -B kit/lab.py replay
python3 -B kit/trace_answer.py
python3 -B -m unittest discover -s kit -p 'test_*.py'
```

For affected engine paths, consult `08-intellect4-pi5/Makefile` and choose the
narrowest local target supported by the available toolchain; QEMU/fixture parity
does not prove native hardware performance. No need to run native or expensive
tests for docs-only changes.

Give measured values, exact artifact paths, commands actually run and limitations.
Separate replay, simulation, fixture, native Pi and hosted results. A successful
first token is not a full answer, and exact first-step rollback is not general KV
or multi-turn parity. Preserve all failures and control outcomes.
