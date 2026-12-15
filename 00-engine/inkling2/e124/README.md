# Substrate Colab study | Layer 17, Expert 124

[Open Expert124.ipynb in Colab](https://colab.research.google.com/github/HarleyCoops/Substrate/blob/colab/expert-124/00-engine/inkling2/e124/Expert124.ipynb)

Select an H100 or 80 GB A100 and check the first cell. The connected runtime determines the experiment size. At least 75,000 MiB total VRAM runs the full design. Smaller GPUs with at least 13,500 MiB free and SM 75 or later start a four-block pilot. Free VRAM checks are estimates. A model load can still fail. The host RAM setting does not select the GPU. Set REQUIRE_80GB=True for a strict allocation check.

This is an isolated experiment. It uses the frozen Pi IQ2_XXS checksum and Substrate x86 assembly plus the guarded CUDA SiTU specialization on a pinned llama.cpp checkout. It makes no changes to a running Pi or Hermes installation. It measures routing with a synchronized callback. Treat its speed as instrumented.

## CUDA parity

On an L4 with default settings, anchor 2 (two repositories) diverged at generated token 7. Plain decoding chose 150084 and both traced runs chose 149876. With `GGML_CUDA_DISABLE_FUSION=1` all three chose 149876 and all four anchors passed. This isolates a configuration where the checks pass. The exact kernel responsible remains unknown.

The runner disables CUDA fusion for each subprocess, including plain decoding and the controlled study. The manifest records `cuda_disable_fusion: true`. Parity applies within this configuration. Do not pool results with default CUDA runs or infer equivalence to ARM routing. A mismatch stops the study.

## Hypothesis and controls

[Three Pi queries](https://github.com/HarleyCoops/Substrate/blob/327ff997223c5b2eeaa2239f2fd5148593155c43/assets/pi5-github-phases.json) suggested the target. The target was selected retrospectively. The Pi ranked estimated changes in a rolling profile, pooling repeated layers. Here we record exact selected IDs at each evaluated position. A frequent selection will not necessarily reproduce the Pi rank.

- **Primary question.** Does the probability of selecting layer 17 expert 124 differ for GitHub pushes versus warehouse deliveries? Compare requests without tool descriptions or results. Each matched block keeps the name, question frame and suffix fixed. Score the last eight identical token IDs. Average the three passes equally, then average the 24 paired block differences.
- **Tool description control.** Independently cross the domain with absent, GitHub or warehouse tool descriptions. Mismatches are deliberate. Compare schema presence with absence, and the two schema wordings with each other.
- **Result control.** Append a fixed synthetic lookup result with the same name and time across matched domains, or omit it. A difference can reflect extra context length or JSON formatting. No live tools are invoked.
- **Pass control.** Inspect slots 17, 35 and 47 separately. Compare pass three with pass one. Each visit selects eight distinct experts from 128.
- **Popularity controls.** Compare all other experts within layer 17 and the target's inclusion on unrelated coding, arithmetic, translation and science prompts. These are descriptive controls. Never treat other experts as independent trials.
- **Generation check.** Four short anchors run without observation, with observation and with observation again. Require exact greedy token agreement and repeatable routing indices with normalized weights agreeing within tolerance. The trace must have all 48 slots on GPU. A pass covers these anchors only.

The design has 24 frames times 13 conditions (12 crossed and one neutral). Each prompt starts with cleared model memory. The order is fixed by seed 17124. A pilot uses the first four frames. Expand only after the pilot passes, in the same runtime. The continuation reruns all 312 prompts in their prescribed order and retains the original pilot separately. The first four blocks are reused, so the full sample is not an independent replication.

## Analysis and limits

The paired bootstrap resamples question frames 20,000 times. The two-sided sign-flip reference assumes exchangeability of the signs of paired differences. The templates share language and are not a representative random sample. Only the no-schema request contrast is primary. All other comparisons, including expert ranks and per-pass effects, are exploratory. Do not use the pilot to draw statistical conclusions. Cross-device comparisons require the same full design, not an L4 pilot compared to an H100 full run.

A high rate in all conditions suggests popularity. A shift with schema wording motivates a lexical control. A difference restricted to the final visit motivates pass-specific testing. None of these outcomes identifies a semantic function, measures correctness or shows a causal contribution. Further tests need held-out tasks, new wordings, live agent boundaries and independent answer checks.

## Download and inspect

The archive includes manifest.json, design.json, summary.json, paired.csv, conditions.npz, routing.png, logs, code and traces. The updated analysis also emits contrasts.csv. Prompt text and token IDs are synthetic or public anchors. No model checkpoint or personal chat history is included.

For each prefix the TSV records trial index, number of input tokens and then all evaluated token IDs. The first n tokens are input and the remainder are greedy decode steps. For the controlled design only the input is evaluated. The corresponding binary is a little-endian stream of position-major rows. Each position has 48 records ordered by logical slot, each containing eight uint8 expert IDs followed by eight float32 normalized weights in matching order, before any global scale. The slot order is storage order. Execution order is 0..17, 24..35, 36..47, 18..23. Returned weights are routing coefficients, not expert activations or causal importance.

```python
from pathlib import Path
import json, numpy as np
p = Path('report')  # extracted archive directory
dtype = np.dtype([('ids','u1',(8,)),('weights','<f4',(8,))])
rows = np.fromfile(p/'study.bin',dtype=dtype).reshape(-1,48)
selected = (rows['ids'][:,[17,35,47]]==124).any(-1)
print('All input positions by pass',selected.mean(0))
print(json.loads((p/'summary.json').read_text()))
```

All-position rates differ from the primary endpoint, which scores only the common suffix. Run `python -m unittest -v test_experiment` from this directory to validate the parser and a known synthetic pass effect. On Linux x86-64, `bash build.sh /tmp/e124-build cpu` builds the CPU fixture test. Real runs reject CPU routing tensors.

## Map every looped expert

The notebook runs this analysis on the existing input traces. The ZIP contains `expert-map.png`, `expert-map.csv` and the analysis code. For a previous pilot, put `expert_map.py` alongside the extracted files and run the following from that directory with NumPy, pandas and Matplotlib installed.

```python
import json
from pathlib import Path
from experiment import unpack
from expert_map import atlas
rows = unpack(Path('study'), json.loads(Path('study.json').read_text()))
table = atlas(rows, Path('.'))
```

Physical layers 6 through 17 use slots 6-17, 24-35 and 36-47 across successive passes. IDs are local to each layer. The CSV has 1,536 rows. Counts include every input position, so longer prompts contribute more. Normalized weights include zeros when absent. Early only requires rates above 90% on passes 1 and 2 and below 10% on pass 3. Late only reverses those cutoffs. Both flags are descriptive.

The L4 pilot reported L17 E124 selection rates of 100%, 100% and 0.15% over 2,720 input positions. Outside the common suffix, the rates were 100%, 100% and 0.17%. The matched suffix comparison found a zero-point difference between GitHub and warehouse requests. The all-position screen is exploratory and uses the same pilot.

## Replay the full study

From this directory run `python replay.py /path/to/Substrate-E124-full.zip` with NumPy. Use the ZIP from the 24-block study. The original L4 archive SHA-256 is `62ac0479605cb9e324bda01b5edfb342cd3ffacde370963302a66cb197f3b533`. Fresh runs will have different logs and metadata.

The script reads the design, token metadata and raw selections without executing archived code. It separates the first four template blocks from the remaining 20 by block ID, regardless of shuffled execution order. Effective count is two raised to the Shannon entropy in bits of pooled selection frequencies divided by eight. Each position contributes equally.

The exploratory prediction test uses the four pilot blocks to rank experts by count, breaking ties by lower expert ID. It scores the other 20 blocks with fixed shortlists of 4, 8, 16 and 32 IDs per visit. The baseline pools passes within each layer. The schedule uses separate rankings per pass. Coverage is the fraction of selected IDs appearing in the shortlist, pooled across positions and visits. The lists can change at no cost in this calculation. Actual residency needs a separate experiment with finite memory and transfer costs.
