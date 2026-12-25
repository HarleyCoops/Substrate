# The Sixth Expert
**Substrate · INTELLECT-4 · Single-04 / 01-C1-t04 · 25 December 2026**

[The Eighth Expert · Automated eight-act film](https://github.com/HarleyCoops/Math-To-Manim/releases/download/the-eighth-expert-film-2026-12-25/SubstrateTheEighthExpertJourney.mp4) · [Prompt and generated source](https://github.com/HarleyCoops/Math-To-Manim/tree/main/docs/showcase/the-eighth-expert)

[Earlier operator-authored seven-act film](https://github.com/HarleyCoops/Math-To-Manim/blob/main/docs/showcase/assets/the-sixth-expert.mp4) · [Math-To-Manim production files](https://github.com/HarleyCoops/Math-To-Manim/tree/main/docs/showcase/the-sixth-expert) · [Decision table](geometry.csv)

The film follows one real pair of expert selections. At prompt position 16, layer 16, both H200 builds selected experts {2, 15, 37, 100, 190, 205}. The Pi selected {2, 15, 37, 179, 190, 205}. The fully instrumented H200 placed expert 100 sixth, 30 seventh and 179 eighth. Ranks refer to that instrumented build. Positions start at 1, layers at 0.

## Why the eighth expert mattered

| Challenger | H200 rank | Gap behind 100 | Gradient norm | Estimated distance | Tie along normal¹ |
| --- | ---: | ---: | ---: | ---: | ---: |
| 30 | 7 | 0.06536 | 0.66374 | 0.09847 | 0.09786 |
| 179 | 8 | 0.07482 | 0.88158 | 0.08487 | 0.08364 |

¹ An independent float64 calculation followed each pair's own negative gradient direction until the exact nonlinear scores tied. The estimate uses the recorded GPU logits and scores. The independent check recomputes logits from the recorded input and FP32 weights. Rounding differs. A line search checks a particular direction, without proving the global minimum distance.

## Calculation

Let h be the 4,096-dimensional input after the feed-forward RMS normalization. For expert i, the learned selection score is sᵢ = √softplus(zᵢ) + bᵢ with zᵢ = wᵢ·h. The bias affects selection. The model uses the unbiased activations to weight the selected experts. The continuous derivative in router input coordinates is

    gᵢ = sigmoid(zᵢ) wᵢ / (2 √softplus(zᵢ))
    dᵢⱼ ≈ (sᵢ − sⱼ) / ‖gᵢ − gⱼ‖₂

We minimized over the six active and 250 inactive experts at each learned decision. Each CUDA block used the gate weight Gram matrix to compute the gradient norms. A separate NumPy calculation verified the minimizing pair and distance for every decision. One exact sixth/seventh tie at position 46, layer 4 was resolved in the engine's recorded order. The calculation describes a smooth local approximation to a discrete finite-precision router. Its units are Euclidean distances at the normalized input.

The animation uses the plane spanned by the pair normal and the measured displacement h_Pi − h_H200. One axis runs along the negative unit normal of the gap at the H200 input. The other follows the orthogonal remainder of the measured displacement. The two spans are 0.225319 and 5.945512 input units. Height encodes selection score. The axes use different scales to show both directions. The curve shows equality of experts 100 and 179 only. Other experts may win elsewhere in the plane.

The endpoints are measured. Interior points follow h(t) = h_H200 + t(h_Pi − h_H200). Re-evaluating all 256 scores in float64 and bisecting the pair difference placed the tie at t = 0.387952, with five experts above it. A 101-point sweep verified that the two observed sets were the only sets on that grid. This is an interpolation within one layer. The machines did not run through the intermediate states. The illustration was chosen after inspection for a clean swap on a prompt position where both GPU builds agreed on membership.

## Results across one prefix

92 prompt tokens and 31 shared continuation tokens yielded 123 positions × 40 learned layers = 4,920 decisions, or 7,380,000 candidate pairs. We excluded the first three token-ID layers and the always-active shared expert. One H200 ran the replay with matched input IDs, batch chunks of 64 then 28 followed by single tokens, FP32 KV and the original quantized GGUF. The router matrices and biases were FP32 and matched the local store byte for byte.

- The nearest challenger ranked below seventh on 252 decisions (5.12%). Rank 8 accounted for 220 of those cases, rank 9 for 24. A different active expert than sixth was nearest to losing its place 152 times. The nearest pair differed from 6/7 on 394 decisions overall.
- The instrumented GPU and Pi differed on 1,139 expert sets. In 1,053 of these decisions a single expert changed. The nearest pair actually exchanged membership on 635 decisions, including 14 where the entering expert started below seventh.
- Distance alone provides a ranking. AUC here is the chance that a randomly chosen changed decision had a smaller value than an unchanged one, with half credit for ties. These are descriptive results from correlated observations.

| Scope | Score gap 6/7 | Distance 6/7 | Minimum distance |
| --- | ---: | ---: | ---: |
| Full prefix | 0.7364 | 0.7582 | 0.7583 |
| Prompt | 0.7262 | 0.7524 | 0.7523 |
| Common continuation | 0.7690 | 0.7915 | 0.7923 |
| Average of 40 within-layer AUCs | 0.7803 | 0.7998 | 0.8001 |

We counted 1,238 replacements across 29,520 routed slots, so 28,282 slots (95.81%) were retained. One replacement changes a whole set even if the other five experts agree.

The gradient normalization improved the ranking on this prefix. Scanning all pairs added little to that aggregate metric, although it sometimes changed the identity of the nearest competitor. A prospective test needs independent prompts and a stable capture method.

## Direction and measurement limits

The second Pi capture ended by signal during position 118. We retained 117 complete paired inputs (4,680 decisions) for the directional check. Each matched the corresponding original Pi IDs in order. The earlier Pi route IDs cover all 123 positions for set comparisons.

For each completed pair we estimated all scores with sᵢ(H200) + gᵢ(H200)·(h_Pi − h_H200) and selected the top six. This retrospective reconstruction uses both measured inputs. It detected 1,099 of 1,107 changes with 8 misses, 11 false alarms and 3,562 true negatives. It recovered the full Pi set on 4,642 of 4,680 decisions. These numbers cannot predict a Pi input from an H200 run alone.

**Instrumentation matters.** We counted 1,147 changed sets for the original H200 executable versus the Pi. All gradient comparisons above use the full-capture build, which had 1,139 changed sets versus the Pi. Those counts can be close even when the individual decisions differ. On the same H200 the original executable exactly reproduced the earlier GPU route IDs, while the full-capture build differed on 876 of 4,920 sets. Two executions of the full-capture build gave identical route and state file hashes. The comparison cannot attribute the difference to one kernel, the observer alone, or the hardware alone. No GRPO training or reward update took place.

## Inspect and reproduce

Run `python3 metrics.py` in this directory. The script uses the standard library to compute counts, AUCs and the confusion matrix from [geometry.csv](geometry.csv). Every row is one position and one learned layer. The film used the original export, extended here with two audit columns, `control_change` and `recovered_set`.

| Column | Interpretation |
| --- | --- |
| `swaps` | Six minus the size of the intersection of the recorded Pi and instrumented H200 sets |
| `leaving`, `entering`, `leaving_rank`, `entering_rank` | IDs and one-based H200 ranks of the nearest estimated pair, even when no swap occurred |
| `pair_margin`, `gradient_norm`, `dmin` | Gap, norm of the gradient difference and their ratio for that pair |
| `margin67`, `d67` | Score gap and estimated distance for ranks six and seven |
| `observed_swap` | Whether the incumbent left the set and its paired challenger joined |
| `step_length`, `projected_step` | Length of the measured input difference and its signed projection toward the estimated tie |
| `predicted_change`, `recovered_set` | Whether the linear reconstruction changed membership and whether it exactly matched the Pi set |
| `control_change` | Whether the two H200 builds selected different sets |

The last six positions have no paired input. Their directional fields are empty. Blank means unavailable. The other comparisons cover all 123 positions.

[distance.cu](distance.cu) is the CUDA calculation used for the sweep. It takes the private FP32 router rows and biases (`gate.f32`), scores, logits and inputs (`routes.f32`), and six IDs per layer (`routes`). The output has nine doubles per decision from `leaving` through `margin67` in table order. The downloadable table supports checking the reported aggregates. Repeating model execution or the full CUDA sweep requires the original tensors.

[The earlier film source](https://github.com/HarleyCoops/Math-To-Manim/blob/main/docs/showcase/the-sixth-expert/mythos_scene.py) contains the complete plotted table and a compact projection of all 256 score functions for the illustrated slice. It can render without the checkpoint, input vectors or token stream.
