# Can one night of GPU inference make the next Pi tool call faster?

**Future work · Proposed experiment.** Run the same quantized INTELLECT-4 model on one GPU, record which experts it selects during multistep tasks, then use those observations to predict which weights a Raspberry Pi 5 should load next. Keep the model, router and tool definitions fixed. Only the harness learns a new loading policy.

There are two independent questions. Can the GPU sustain **20 decoded tokens per second for one user** while collecting complete traces? Can a policy learned from those traces shorten a **correct** Pi session on unfamiliar tasks? A fast GPU can still produce a poor Pi policy.

## Start with a result we can reproduce

In the [recorded multiplication exchange](../pi/results/2026-12-20-multiply/exchange.jsonl), the Pi spent [790 seconds reaching the tool](../pi/results/2026-12-20-multiply/to-tool.jsonl). Python multiplied 17 by 23 in 1.45 milliseconds. Those timings leave very little opportunity to hide a long read behind the tool itself.

The [first-call trace](../pi/results/2026-12-20-multiply/to-tool.csv) contains 103 prompt positions and 46 subsequent forward passes. The last prompt position produced the first of 47 generated tokens. Each of the 149 positions routed through 43 layers and selected six experts per layer, for **38,442 selections**.

The [2 GiB cache](../engine/cache.S#L23-L41) fits 394 [expert blocks](../PLAN.md#41-quantization-profile-i4-iq1s-q8) of 5,439,488 bytes each. With adaptive harness steering off, the engine still [looks ahead one known prompt token](../engine/main.S#L593-L606) in [hash-routed layers 0 to 2](../engine/cache.S#L433-L466). Replay the trace with and without that lookahead, starting from an empty least-recently-used cache.

| First call | Demand hits | Demand misses | Extra blocks loaded ahead | Total blocks read |
|---|---:|---:|---:|---:|
| Replay without lookahead | 13,552 | 24,890 | 0 | 24,890 |
| Replay with engine lookahead | 15,159 | 23,283 | 1,721 | 25,004 |

The second row matches the Pi’s demand counters and 136,008,957,952 bytes of engine reads. **In replay, lookahead avoided 1,607 demand misses while reading 114 more blocks overall.** Only the second configuration ran on hardware. A timed comparison is still needed to measure any speedup.

The distinction matters when defining the control. The [run notes](../pi/results/2026-12-20-multiply/README.md#setup) say “prefetch off.” The [full-session counters](../pi/results/2026-12-20-multiply/summary.json) show zero pinned or warmed blocks and 2,368 engine prefetches. The [complete trace](../pi/results/2026-12-20-multiply/routes.csv) reproduces those prefetches with hash lookahead enabled. Record harness steering and engine lookahead separately.

<details>
<summary>Reproduce the table and check all 258 positions with Python 3 from the repository root</summary>

Each CSV row contains the layer, batch length, token offset and six expert IDs. This check reconstructs the engine’s deterministic lookup using the next row for the same layer only when the next prompt token is already known and the layer uses the token lookup table. The policy may never peek at future learned routes.

```bash
python3 -B - <<'PY'
import csv
import json
from collections import OrderedDict
from pathlib import Path

root = Path("08-intellect4-pi5/pi/results/2026-12-20-multiply")
phase = json.loads((root / "to-tool.jsonl").read_text().splitlines()[0])
final = json.loads((root / "summary.json").read_text())["final_engine_stats"]
with (root / "routes.csv").open() as f:
    rows = [list(map(int, row)) for row in csv.reader(f)]
block = 5_439_488
slots = (2048 << 20) // block
assert slots == final["slots"] == 394
assert len(rows) == final["pos"] * 43 == 258 * 43

for ahead in (False, True):
    cache = OrderedDict()
    def load(layer, experts):
        reads = 0
        for expert in experts:
            key = layer, expert
            if key in cache:
                cache.move_to_end(key)
            else:
                if len(cache) == slots:
                    cache.popitem(last=False)
                cache[key] = None
                reads += 1
        return reads

    misses = extra = 0
    for i, (layer, batch, offset, *ids) in enumerate(rows):
        assert layer == i % 43 and len(ids) == len(set(ids)) == 6
        assert all(0 <= e < 256 for e in ids)
        assert 0 <= offset < batch
        misses += load(layer, ids)
        if ahead and layer < 3 and offset + 1 < batch:
            nxt = rows[i + 43]
            assert nxt[:3] == [layer, batch, offset + 1]
            extra += load(layer, nxt[3:])
        if i + 1 == phase["positions"] * 43:
            hits = (i + 1) * 6 - misses
            print("first call", ahead, hits, misses, extra, misses + extra)
            if ahead:
                assert (hits, misses) == (phase["slab_hits"], phase["slab_misses"])
                assert (misses + extra) * block == phase["bytes_read_delta"]
    if ahead:
        total = len(rows) * 6 - misses, misses, extra, (misses + extra) * block
        print("full session", *total)
        keys = ("hits", "misses", "prefetches", "bytes_read")
        assert total == tuple(final[k] for k in keys)
PY
```

</details>

## 1. Qualify one GPU before collecting a corpus

Start with one NVIDIA H200 (141 GB) for memory headroom. Repeat on an RTX PRO 6000 Blackwell (96 GB) if the measured working set fits. The 67.91 GB [Pi store](../store/FORMAT.md) gives the on-disk size only. Check actual device memory after loading the quantized weights, allocating F32 KV state, scratch space and trace buffers, then exercising the longest prompt and largest planned batch. Record peak VRAM, host transfers and any CPU fallback. A run that spills weights to the host belongs in a separate result.

- **GPU work.** Run attention, top-six selection, expert matrix products and the shared path on device. Buffer route IDs there and copy them out in batches. Avoid a CPU round trip per layer.
- **Host work.** Keep the [renderer](renderer_bridge.py), [tool loop](prime_pi5.py), timing, trace validation and profile fitting on the host. Use an external benchmark adapter for initial validation, consistent with the [core engine constraints](../../CONTRIBUTING.md). This proposal adds no GPU dependency to the Pi.
- **Compatibility.** Pin the quantized GGUF and store hashes, tokenizer, renderer, implementation revisions, driver, sampling settings and KV precision. Check support for IQ1_S, IQ2_XXS, the shared tensor formats, hybrid routing, compressed attention and hyper-connections. Check each device tensor against the original quantized values after any layout change. Record a blocker if a kernel is missing. A different quantization needs a separately labeled experiment.

First replay identical input IDs on both backends, including a prompt longer than 128 tokens. Compare routes at the same position before allowing generated histories to diverge. Require exact hash-layer sets. For learned layers, report the fraction of identical six-expert sets, ordered matches, and the mean fraction of the Pi’s six selections also chosen on the GPU, broken down by layer. Require **at least 99% mean overlap** across learned layers for the initial trial. This proposed cutoff tests transfer eligibility only. Record next-token disagreements and the first divergence even when the gate passes.

Then generate freely with greedy decoding, a fresh session, a 1,024-token context, a 192-token limit per round and only `multiply` available. Repeat the [three original checks](../pi/results/2026-12-20-multiply/checks.json) without scripted completions. The model must request the correct operands, report 391 after the tool reply and recall 17 and 23. If any check fails, the trace is incomplete or route overlap falls below the threshold, diagnose the difference before training.

## 2. Measure speed with observation turned on

Use a fixed 512-token prompt and 128 decode tokens per sequence for timing. Record the prompt hash and disable prefix reuse between trials. Warm up twice, then alternate tracing off and on for ten paired runs. At concurrency one, time prefill, time to first token and subsequent decode separately. Divide the number of tokens after the first by the time between the first and last token. Include synchronization and trace flushing in total wall time. Report median decode rate, p95 inter-token latency and the percentage slowdown due to tracing. Apply the 20 tokens/s target to the median traced single-session rate only.

Measure aggregate tokens per second separately at 1, 4 and 8 concurrent sessions where memory permits. Select the fastest concurrency that preserves per-session trace integrity. At a sustained 20 tokens/s, eight hours of uninterrupted decoding would yield 576,000 tokens. This is a planning calculation. Report actual completed tasks and forwarded positions. Include prefill, tool waits, failures and retries in elapsed time.

## 3. Collect eight hours of labeled tasks

Use synthetic invoices, inventory reconciliations and unit conversions with deterministic local tools and known answers. Include a direct-answer control that needs no tool. For example, ask for the total of 12 items at 35 cents each, then ask for the original quantity and price. Change wording, values, field order and distractors. Match some inputs across task families to distinguish token reuse from a common operation.

For each of the four workloads, prepare 15 independent template families. With seed 43, shuffle families within each workload and assign nine to training, three to validation and three to testing. Keep paraphrases, shared fixtures and follow-ups together. Rotate through training and validation families evenly and log how many examples each contributes. Reserve the published multiplication case for the compatibility check. Save the split manifest before fitting anything. Preselect one test case per held-out family for the Pi. Collect the training and validation traces during the eight-hour window. Checkpoint complete sessions hourly and keep the test cases sealed until the policy is frozen.

| Observable boundary | Evidence to record |
|---|---|
| Prompt ingestion | Rendered length, prefill positions and layer selections |
| Tool request | Generated positions through the parsed call, tool name and argument check |
| Tool execution | Duration and status. The tool itself contributes no model routes. |
| Result and answer | Returned input positions, answer positions and correctness |
| Follow-up | New input positions, generated positions and recall check |

Use renderer and tool events to mark boundaries. A stage label describes visible behavior. Routing frequency alone cannot identify a thought or establish an expert’s function.

**Trace format.** Preserve [the Pi’s six expert IDs](../engine/router.S#L346-L365) in router order. Add run, session, task, turn, phase, prefill/decode, absolute forward index and layer. Use a monotonic timestamp and record batch membership. Reassemble by session and forward index before counting. Each position must have layers 0 through 42 exactly once, each with six distinct IDs in 0 through 255. Reject missing, duplicate or dropped events. Count selections as `258 × forwarded positions`. The shared expert is outside that count. Keep GPU cache events separate from Pi cache measurements.

The current CSV records selections. Router margins and intermediate activations would require additional instrumentation. Keep them out of the timing run. Save aggregate counters, hashes and sanitized examples for review. Keep raw traces local by default and omit private reasoning, KV contents and real customer data.

## 4. Train the harness and test transfer

For each stage, count selections in a 43 × 256 matrix and normalize each layer by positions. Compare cosine similarity between the same stage across templates and different stages within a template. Shuffle stage labels within length bands as a control. Report hash layers separately. These comparisons describe recurrence. The popularity control below tests whether stage information improves prediction.

At each completed model turn or tool request, use only the current prompt mode, observed event and tool name if available. At boundaries with a subsequent model step, estimate how often each learned-layer expert appears in the next 16 forwarded positions or by the end of that step, whichever comes first. Count each expert at most once per example. Rank by probability, breaking ties by layer and expert ID. For example, an expert needed after 80 of 100 multiplication requests scores 0.80. Fall back to the global training ranking for unseen contexts.

Export the ranked lists with the model hash, expert mapping, split hash and policy version. A proposed adapter would use [PIN and WARM](residency_harness.py#L479-L512) to retain the highest-ranked blocks and fetch the next candidates during a tool call or between turns. Freeze the lists before testing. Never use a future tool result, a later route or the correct answer to schedule a read. Keep all weights and router scores untouched.

| Pi condition | Scheduling rule |
|---|---|
| A. Reference | `--no-steering` with the engine’s normal hash lookahead |
| B. Existing harness | Current two-horizon scorer, with fresh profiles for each independent session |
| C. Popularity control | Use the same 16-position estimator pooled across all events |
| D. Proposed harness | Rank learned experts by the observed stage and tool |

Keep the same 2 GiB cache, F32 KV, `pread`, engine and prompts. For B through D, hold hash lookahead, scheduling opportunities, pin fraction and warm limit constant. Use the same loading code for C and D. Only their rankings differ. Start at the [existing defaults](residency_harness.py#L479-L512) of 35% pinned and at most 64 warm requests per window. Use validation data only to choose any smaller budget. Count time spent loading weights even when it extends a tool call.

First replay held-out routes with the Pi’s eviction rules. Limit the simulator to information available at each scheduling decision. Record misses, prefetched blocks used before eviction, wasted reads and total engine bytes. Validate the simulator against the published example above. A fully resident GPU cannot measure the Pi’s storage latency.

Finally run all four conditions on the same 12 held-out tasks on the Pi, three per workload including the direct-answer control. Balance run order across tasks. Reset the expert cache, KV state and writable profiles between sessions. Record filesystem cache conditions and thermal throttling. Restore the starting profile for every task so no writes carry over. Time from submission through the final answer, including tools, policy overhead and follow-up. Record device reads separately from engine bytes.

**Decision rule.** Advance D to a larger trial only if its median paired wall-time improvement is at least 10% against each of A, B and C, with no increase in median engine bytes against any control. Require identical generated IDs, ordered Pi routes, tool calls and correctness for every paired task. For each control, compute `(control time − D time) / control time` per task before taking the median. Report every pair plus a 95% bootstrap interval resampling whole tasks. Count a timeout or incorrect result as a failed pilot, never as a speedup. Treat 12 tasks as a pilot. If only the GPU speed target passes, report that result independently.

## Evidence to publish

Include the hardware and software manifest, artifact hashes, workload generator and split, route validator, trace loss counters, policy rankings, paired timing and I/O tables, task checks, elapsed GPU hours and actual cost. Report the first mismatch and negative results alongside successes. The [existing agent runbook](RUNBOOK.md) describes the Pi controls available today.
