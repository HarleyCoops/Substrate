# When the same expert returns, what changes?

**Proposed experiment · INTELLECT-4 on the Raspberry Pi 5**

An expert brick holds a fixed set of weights. The vector that enters it changes with the conversation. If we see the same brick light up twice, how similar were the two calculations? How much would the next prediction change if we removed just that expert’s contribution for one position?

The Pi already records the six selected IDs at each layer. Only the selection counts below have been measured. Capturing the vectors and intervening in the computation are future work.

## A puzzle in two real traces

| Layer / expert | Multiplication and recall · 258 positions | Wow! run 3 · 4,784 positions |
|---|---:|---:|
| 24 / 123 | 93 (36.0%) | 1,661 (34.7%) |
| 26 / 85 | 0 (0%) | 3,509 (73.3%) |
| 27 / 172 | 221 (85.7%) | 507 (10.6%) |

The first row is the most interesting place to start. Both sessions selected expert 123 about once every three positions. Did it perform similar work in each?

Even the average hides structure. In the Wow! run, layer 24 selected expert 123 at **104 of 438 positions** while reading the last search result and **1,011 of 2,396 positions** in the subsequent single-token steps. A difference in how much time a run spends reading and generating can shift its overall rate.

The two sessions differ in length, tool definitions, history and sampling. These are leads for a controlled test. None of the counts establishes a topic specialist or a universally active expert.

### Check the counts

Download the [multiplication CSV](../pi/results/2026-12-20-multiply/routes.csv) and [compressed Wow! CSV](https://huggingface.co/HarleyCooper/INTELLECT-4-Substrate-Pi5/resolve/1dad31d9a4a8ad202b02a00a8dd0e6741ae1b6f0/results/routes.csv.gz). Run this in the directory containing both. The [phase log](../pi/results/2026-12-21-wow/phases.jsonl) puts the last tool input after 1,950 processed positions. Each block of 43 rows represents one position in these two files.

```python
import gzip
from pathlib import Path

for name, n in [("routes.csv", 258), ("routes.csv.gz", 4784)]:
    data = Path(name).read_bytes()
    rows = (gzip.decompress(data) if name.endswith(".gz") else data).splitlines()
    assert len(rows) == 43 * n
    for layer, expert in [(24, 123), (26, 85), (27, 172)]:
        selected = []
        for row in rows[layer::43]:
            index, batch, offset, *ids = map(int, row.split(b","))
            assert index == layer and len(set(ids)) == len(ids) == 6
            selected.append(expert in ids)
        print(name, layer, expert, sum(selected), n)
        if n == 4784 and layer == 24:
            print("tool input", sum(selected[1950:2388]))
            print("single-token steps", sum(selected[2388:]))
```

## Measure three things separately

| Question | Record | Compare |
|---|---|---|
| Was it selected? | Layer, expert ID, position, phase and router coefficient | Selection rate per prompt, including prompts with zero hits |
| What did it compute? | Normalized input, raw expert output and weighted contribution | Changes in magnitude, direction and individual components |
| Did it affect the decision? | Final vocabulary logits before and after a controlled intervention | Change in the probability of the correct next token and the full distribution |

For one selected expert, let **h** be its normalized input, **y = E(h)** its output after the down projection, **g** the router coefficient and **c = g y** the vector added to the layer sum. For two visits A and B to the same layer and expert, the following identity separates a changed calculation from a changed coefficient.

```math
c_B-c_A = g_B(y_B-y_A) + (g_B-g_A)y_A
```

Use A as the reference throughout. Save the component differences and report the L2 norms of the input, raw output and contribution differences. Also report cosine similarity of each vector pair, marking zero-norm cases undefined. The two terms can cancel. Compute the norm of the combined difference directly. Compare raw outputs only where both visits selected the expert. An unselected expert has zero contribution and an unobserved raw output.

## First experiment on the Pi

1. **Freeze the comparison.** Use one quantized store, engine revision, tokenizer, renderer and FP32 attention state. Start with batch size 1. Save hashes, token IDs and phase boundaries. Use prerecorded tool replies so the network cannot change the input. Run the existing multiplication fixture twice to measure repeatability.
2. **Build matched prompts.** Start with 12 pairs per family for arithmetic, signal decoding and a neutral lookup task. In each pair change one value, keep the instructions and tool schema fixed, and verify the tokenizer gives equal prefix lengths. Include paraphrases with the same answer as controls. Use four pairs per family to debug the protocol and reserve eight for evaluation. Keep the original discovery sessions out of the evaluation.
3. **Align decisions.** Replay recorded tokens up to the last position before the first answer token. Choose examples whose correct next token is unambiguous and differs between the two values. Compare the same phase and position in each pair. Report tool selection, tool-result reading and answer generation separately. Analyze token-lookup layers 0–2 separately from learned routing in layers 3–42.
4. **Observe without perturbing.** In the [ARM64 expert loop](../engine/router.S#L456-L540), capture the normalized input once per layer and copy the selected output from `x25` after the down projection, before the buffer is reused. The coefficient is in `s8`. Preserve live registers and the existing multiply/add order. Log small summaries by default and retain FP32 vectors only for the three candidate pairs at aligned positions. Keep raw vectors local. Report extra bytes and elapsed time.
5. **Check the observer.** With recording off and on, require identical route, final logit and KV snapshot hashes on each fixed prefix. Stop and investigate any mismatch. Measure inference speed separately with recording disabled.

## Remove one contribution for one decision

Restore the same state immediately before the selected position for every replay. Run the router normally and compute all six outputs. In the intervention arm, multiply only the target contribution by zero for that position. Leave the other coefficients and shared expert alone. Let downstream layers respond normally. Discard each branch’s updated state before the next replay.

| Arm | Purpose |
|---|---|
| Original calculation | Establish the baseline prediction |
| Multiply the target by 1 | Detect accidental changes from the intervention code |
| Multiply the target by 0.5 and by 0 | Test whether partial and full suppression produce a consistent effect |
| Suppress a different selected expert | Compare with the closest weighted output norm in the same layer, breaking ties by expert ID |

The **primary outcome** is the drop in log probability of the correct next token, measured in nats using the full FP32 logits before sampling.

```math
D = \log p_{\mathrm{base}}(t^* \mid x) - \log p_{\mathrm{suppressed}}(t^* \mid x)
```

Positive values mean the removed contribution helped that prediction. Negative values mean removing it improved the score. Also report KL divergence from the baseline distribution, top-token flips and any later routing changes. The multiply-by-one arm must reproduce the baseline exactly.

For each candidate, publish the number of eligible prompts, paired differences against the control expert and uncertainty intervals resampled by prompt pair. Show individual points for this small pilot. If the candidate never appears at a decision, report insufficient observations. Do not manufacture a comparison by forcing it into the route.

## What would change our interpretation?

- Frequent selection with little effect under suppression would make an expert interesting for caching while leaving its role in that decision uncertain. Other pathways might compensate.
- Similar selection rates with different raw outputs would show that counting visits misses part of the computation.
- A larger effect than the matched control on held-out pairs would justify replication on new templates. It would establish a local effect under this intervention, without assigning a concept to the expert.

For a geometry visualization, fit one three-dimensional projection per layer on the development outputs and freeze its axes for every replay. Draw paired visits as arrows, encode router weight by marker size and show the signed prediction change by color. Print the full-dimensional distances alongside the projection. Movement here describes **different inputs through fixed weights**. To study deformation during training, repeat the same probes across saved checkpoints.

[Back to the Pi experiments](../../README.md#six-characters-and-one-word) · [Related GPU trace and cache experiment](GPU-TRACE-EXPERIMENT.md)
