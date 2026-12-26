# Track 2 GPU rerun: diagnose before interpreting

**Investigation plan · December 22, 2026**

The first Track 2 GPU pass produced useful qualification and router-analysis artifacts, but did not complete the planned study. The eight-hour harvest stopped after 56 tasks and 41,594 forwarded positions when a resumed conversation failed a rendered-prefix check. A separate speed/corpus run passed several replay and tool checks, then stopped because batched GPU route overlap was below the configured 99% gate.

This note records what the traces establish, what they leave open, and a concrete rerun plan. Neither failure is evidence by itself that the model or GPU is incorrect.

## What finished

The Blackwell replay/anatomy run completed route analysis. On 258 recorded Pi positions, learned-layer expert overlap was about **92.5%** for the H200 batched comparison. GPU top-12 candidates covered **98.9%** of Pi top-6 selections. These are useful measurements for a cache predictor. They are below the stricter 99% qualification criterion and do not qualify the subsequent speed/corpus benchmark.

The other H200 script reported exact prompt-logit hashes between CPU and CUDA, plus **2 next-token disagreements out of 116** for batched GPU replay and **1/116** for sequential GPU replay. Its multiplication and recall checks passed. The script then stopped before speed and corpus runs because its batched route-overlap gate failed.

The harvest created a frozen seed-43 task split, a sealed 12-task Pi holdout and **56 completed tasks / 41,594 forwarded positions**. Its resume failed at a tool follow-up while extending one cached conversation.

## Failure A: resumed conversation prefix divergence

The traceback ends in the harvesting loop at `adapter.extend(...)`. For each resumed state, the harness stores a prior prompt, completion, call IDs, current messages and tool schemas. The renderer rebuilds the continuation and checks that it agrees with the exact token prefix already forwarded to the engine. That check protects KV state from being paired with a different conversation.

The likely immediate cause is a state bookkeeping mismatch at a tool boundary. The session records show a concurrent wave ending with tool calls, followed by resumed follow-up work. Candidate mismatches include:

- Persisted `messages` advanced after a tool result while `prev_state` still referred to the preceding model completion.
- Tool calls reconstructed from `prev_state` IDs differed from tool results or assistant messages already appended to task state.
- Renderer inputs differed in tool-schema order, omitted optional fields, or native call IDs after serialization and recovery.
- A checkpoint recorded KV position and forwarded IDs from opposite sides of a sampled-token boundary.
- The batched server returned `pos_end` including a sampled token that the renderer state did not yet include, or the reverse.

These are hypotheses. The exception alone does not identify which field drifted.

### Instrument and repair

At each persisted state transition, record a compact diagnostic bundle: task ID, stage/turn, sequence ID, engine KV position, forwarded-token count, stored-prefix length, renderer-prefix length, hashes of the first and last 32 IDs, message-role sequence, tool names and call-ID hashes. Avoid writing full task content into general logs.

Before every `extend`, assert snapshot coherence. Persist one atomic state record containing the pre-extension renderer snapshot, exact forwarded IDs, engine position, sampled completion IDs and post-tool message list. Advance these fields together only after the engine response and renderer extension both validate.

On prefix failure, do not continue the same KV. Record the mismatch, clear only that sequence, and cold-render the authoritative current messages and tools from position zero. Mark it as a cold restart and retain its earlier completed trace shards. If the cold render also diverges, quarantine that task and continue the wave. Never silently concatenate IDs or reset without recording why.

Add a synthetic regression that resumes immediately before a tool call, immediately after the tool reply, and immediately after a follow-up turn. Include sequence IDs and concurrent-wave recovery. Compare saved prefix, rebuilt prefix and engine position at every checkpoint. Verify that the task trace is complete and the split manifest is unchanged.

## Failure B: batched route overlap below the gate

The qualification gate combines three conditions:

1. Batched route hash/exact set for hash-routed layers.
2. At least 99% mean learned-layer top-6 overlap.
3. Passing multiplication and recall checks.

The Blackwell run reports about 92.5% learned overlap, so it correctly refused to label the downstream study qualified. Sequential CUDA replay is also below 99% at about 92.6%. It is premature to call this a batch-only defect.

### Assembly and numerical suspects

`router.S` calls `gemv_dispatch` for router logits, then applies `sqrt(log(1 + exp(logit)))`, adds expert bias, selects top-k and computes normalized weights. The layer-major path changes the order in which positions are processed and the effective GEMV shape. Candidate numerical differences include:

- FP32 dot-product accumulation order between ARM64 kernels and CUDA/AVX2 reductions.
- CUDA batched GEMM tile reductions versus single-token GEMV reductions.
- Quantized gate-tensor dequantization, block scales or packed IQ1_S/Q8 paths differing from CPU.
- `sqrtsoftplus`, bias addition, routed scaling, normalization and tie-breaking order.
- Small score changes around the sixth/seventh expert boundary. The prior report’s median sixth-to-seventh margin was only 0.02512, so near-ties can swap IDs while leaving logits and greedy tokens unchanged.
- Persistent KV or hidden-state differences at later autoregressive positions, even when initial fixed-prefix logits match.
- Different batch positions or sequence IDs compared because of CSV ordering, flush boundaries or trace filtering.

In the assembly MoE loop, router scores and weights live in scratch before expert evaluation. Selected expert output is accumulated as `weight * exp_out_buf` into `sub_out`. The layer-major path also iterates positions around attention and MoE calls. A route mismatch can arise before expert accumulation, while later drift can arise from changed hidden states. The existing route CSV records selected IDs and does not distinguish these cases.

### Diagnose in layers

1. Replay the same 258 positions on CPU and GPU at batch 1 and batch 512 with identical token IDs, FP32 KV, model/store hashes and trace configuration.
2. Align rows by `(position, layer)`, not file order alone. Report hash layers 0–2 separately from learned layers 3–42. Compare selected IDs as sets and in rank order.
3. At each learned layer, report max absolute and relative router-logit error, top-6/top-7 margins, expert bias, transformed scores, selected IDs and normalized routing coefficients.
4. Compare positions before the first route divergence. Capture normalized MoE input and layer output at a small set of positions. If prior hidden states match but router logits differ, inspect gate GEMV and score math. If hidden states already differ, walk backward to the first layer and sublayer that diverges.
5. Compare next-token IDs and FP32 logits at each fixed prefix. Route mismatch with exact logits may be harmless for output correctness while still mattering for cache prediction. Report both metrics.
6. Check the trace observer against tracing-disabled execution. Route tables must not change logits, tokens or KV bytes.

For assembly-level probes, add opt-in diagnostics around the `gemv_dispatch` return and score-transform loop in `router.S`. Store sampled FP32 score vectors only for nominated positions/layers, plus top-k IDs and coefficients. In `main.S`, optionally hash normalized MoE input before router selection and layer output after `hc_post`. Keep the default trace compact. Use deterministic sparse probes to limit I/O and verify instrumentation leaves the normal arithmetic path unchanged.

## Qualification gate policy

Keep the 99% threshold visible. Do not lower it just to make the speed benchmark proceed. Separate these prerequisites:

- **Execution fidelity:** exact input IDs, logits/next-token parity, tool behavior and reproducible state.
- **Router fidelity:** per-layer overlap, exact set and rank agreement, with margins.
- **Trace usefulness:** whether GPU candidates improve prediction of Pi cache demand.

If execution fidelity passes and router fidelity misses 99%, the performance benchmark can run under a clearly labeled exploratory status. It must not be called qualified. Cache-prediction evaluation should use the frozen train/validation split and sealed 12-task Pi test set. Never use sealed task traces for policy fitting or GPU-side tuning.

## Rerun sequence

1. Preserve the current volume snapshot, seed-43 manifest and completed 56 task records. Record input/script/model/engine hashes.
2. Apply the atomic resume-state and cold-restart fix. Reproduce the prefix failure with a compact test before GPU harvest.
3. Re-run CPU and H200 fixed-prefix qualification at batch 1 and batched mode with score diagnostics on a small subset.
4. Identify whether mismatch is near-tie ranking, batch GEMM numerics, state/trace alignment or earlier hidden-state drift. Fix the source if output correctness is affected. If only rank-sensitive routing differs, report the boundary and retain the 99% gate for Pi-equivalence claims.
5. Run speed benchmarking as exploratory only if output parity checks pass. Store benchmark traces separately from route-prediction training data.
6. Resume harvesting from 56 verified tasks. Cold-restart only the prefix-divergent sequence and continue. Keep the held-out test sealed until policy and simulator are frozen.
7. Evaluate the fitted policy on Pi using the 12 sealed tasks, comparing correctness, wall time, physical NVMe reads and cache misses against unchanged LRU.

## Acceptance checklist

- [ ] Renderer-resume synthetic cases pass at tool and completion boundaries.
- [ ] Every retained task has a verified prefix, completion and route-shard range.
- [ ] Frozen split hash remains `6cd10c69cc657a730b471f20cebdece5123a3609c11b295e5f25e7ee982b9cbb`.
- [ ] CPU/GPU prompt IDs and `(position, layer)` route rows align.
- [ ] First divergent layer and position are identified for each mismatch class.
- [ ] Batched and sequential results are reported separately.
- [ ] Logits, next-token results, learned-set overlap, rank agreement and margins appear together.
- [ ] Exploratory benchmarks are labeled and make no Pi-route-equivalence claim.
- [ ] The sealed 12-task test remains unused until policy and simulator are frozen.

[Pi cache policy experiment](GPU-TRACE-EXPERIMENT.md) · [Renderer implementation](renderer_bridge.py) · [Engine router](../engine/router.S) · [Layer-major engine](../engine/main.S)
