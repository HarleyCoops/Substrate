<p align="center">
  <a id="star-history" href="https://www.star-history.com/#HarleyCoops/Substrate&amp;Date">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/svg?repos=HarleyCoops/Substrate&amp;type=date&amp;legend=top-left&amp;theme=dark">
      <img src="https://api.star-history.com/svg?repos=HarleyCoops/Substrate&amp;type=date&amp;legend=top-left" width="800" alt="GitHub stars for HarleyCoops/Substrate over time">
    </picture>
  </a>
</p>

<p align="center">
  <a href="https://github.com/HarleyCoops/Math-To-Manim/releases/download/shape-of-intelligence-intellect4-film-2026-12-21/shape-of-intelligence-intellect4-1080p30.mp4">
    <img src="assets/intellect4/shape-of-intelligence-intellect4-preview.gif" width="800" alt="The Shape of Intelligence by Math-to-Manim. The final scene shows the ridge separating U and 6 in INTELLECT-4’s predictions for the Wow! signal.">
  </a><br>
  <sub><a href="https://github.com/HarleyCoops/Math-To-Manim/tree/84012fd0c26e7c6155a5286895dc65b1595508d5/docs/showcase/shape-of-intelligence-intellect4">The Shape of Intelligence · Math-to-Manim</a> · The Wow! signal scene begins at 2:19 in the full film.</sub>
</p>

# Substrate

**Preserve the computation before you know what you need to learn from it.**

When a model makes a mistake, the evidence often arrives late. A tool rejects a call, a test fails or a person corrects an answer. By then the inference engine may have reused the memory that held the activations. We want to keep those values, connect them to the outcome and learn which correction should carry over to the next task.

Substrate is an open engine for running and studying mixture-of-experts (MoE) models on small devices. On `intellect39-1`, a Raspberry Pi 5 with 16 GB of RAM, our [handwritten ARM64 assembly](08-intellect4-pi5/engine/) runs all 43 layers of Prime Intellect’s **INTELLECT-4 284B**. You can follow a prediction down to the CPU instructions, [change one expert and undo the edit](#one-question-one-edit-one-rollback).

**[Build the kit](kit/)** · **[Get INTELLECT-4 in SUBI4ST on Hugging Face](https://huggingface.co/HarleyCooper/INTELLECT-4-Substrate-Store)** · [Explore one expert in JSON Crack](https://jsoncrack.com/editor?json=https://raw.githubusercontent.com/HarleyCoops/Substrate/main/kit/expert-140.json)

## What can one inference teach the next?

On the Pi, we can ask why the model picked [`6` instead of `U` in the Wow! signal](#where-intellect-4-got-the-wow-signal-wrong). We can hold the prompt fixed, change a single expert’s weights and measure how the prediction moves. The harder question is **when should that correction apply again?** Our [conditional editing experiment](#is-failure-all-you-need) shows how easily a useful edit can also fire on unrelated prompts.

**[Substrate Outpost](https://github.com/HarleyCoops/Substrate-Outpost)** runs the quantized model, Prime Agent and its tools together on one GPU. It records the computation behind each action and what happened next. In [five GSM8K questions](https://github.com/HarleyCoops/Substrate-Outpost#five-right-answers-two-rejected-calls), the agent recovered from a rejected Python call on question 3, then made the same mistake in a fresh session on question 5. It got **all five final answers right**.

We want to turn these histories into training examples. Keep the first attempt, the feedback, the retry and the independent grade together. Then test whether a new instruction, a remembered correction or a reversible change inside an expert prevents the mistake on unseen tasks. [Watch the agent call a tool](#watching-an-agent-call-a-tool) · [Follow a token through expert 140](#following-a-token-inside-a-single-expert)

## How a Pi with 16 GB of RAM runs a 67.91 GB model

The weights live on NVMe. [SUBI4ST v1](08-intellect4-pi5/store/FORMAT.md), an open binary format developed by Christian H. Cooper in December 2026, groups each expert’s three matrices together. Shared tensors stay in RAM. Each layer selects six of 256 routed experts and the engine [reads only the missing experts](08-intellect4-pi5/engine/cache.S#L199-L392) into a fixed-size cache. Once the files are on the Pi, inference works offline.

## Why a Cree dictionary, a Dakota lexicon and a nine-day-old math film?

Before compressing the [BF16 weights](https://huggingface.co/HarleyCooper/INTELLECT-4-BF16-GGUF), we measured which input channels carried the most energy. The quantizer uses those measurements to give more weight to errors on those channels. We required samples for **the gate, up and down projections of all 11,008 routed experts**. After six passes, 14 experts still lacked the data needed to make that choice.

Q&A from the 1865 Watkins Cree dictionary reached four of the missing experts. The 1890 Riggs Dakota lexicon reached a fifth. On December 20 we also fed the model 2,048 tokens of labels, equations and Python from [*Uncolorable by Counting*](https://github.com/HarleyCoops/Math-To-Manim/blob/79300bb84180aef4d82e760857d12c0d2a2263f4/docs/assets/rosenfeld-vizing-disproof/src/rosenfeld_vizing_disproof.py), a December 11 Math-To-Manim scene about Rosenfeld’s generalization of Vizing’s theorem. **Layer 20, expert 90** went from zero samples to 19. A diversified corpus filled the last eight gaps. [Inspect the calibration reports](#from-a-cree-dictionary-to-11008-experts).

**Beyond INTELLECT-4.** To bring another MoE model to Substrate, map its tensors and routing rules, implement any missing kernels for the target CPU, then compare tokens and expert selections against a reference run. The current store layout and assembly implement INTELLECT-4.

[Trace an answer](#inspect-an-answer) · [Read the assembly](#inside-expert-140) · [Teach the seven labs](kit/CURRICULUM.md) · [Follow Phases 11–15](ROADMAP.md)

<p align="center">
  <a href="assets/intellect4/intellect39-1.webp"><img src="assets/intellect4/intellect39-1-board.webp" width="49%" alt="Close-up photograph of intellect39-1, a Raspberry Pi 5 with active cooling"></a>
  <a href="assets/intellect4/intellect39-1-bench.webp"><img src="assets/intellect4/intellect39-1-bench.webp" width="49%" alt="Photograph of the same Pi on the desk between two monitors"></a><br>
  <sub><strong>intellect39-1</strong> · The first Raspberry Pi to run INTELLECT-4 locally for Substrate.</sub>
</p>

One of our [first prompts on the full 43-layer model](INTELLECT4-NOTES.md#six-characters-and-one-word) came from the circled column below. The [run log](08-intellect4-pi5/pi/results/2026-12-20-wow/exchange.jsonl#L1-L3) records the same SHA-256 digest as the [weight store you can download today](https://huggingface.co/HarleyCooper/INTELLECT-4-Substrate-Store/blob/main/store.json).

<p align="center">
  <a href="assets/intellect4/pi5/Wow_signal.jpg">
    <img src="assets/intellect4/pi5/Wow_signal.jpg" width="100%" alt="Big Ear printout with 6EQUJ5 circled vertically in red and Jerry Ehman’s handwritten Wow! to the left.">
  </a>
</p>

*The Wow! signal, 15 August 1977. [Scan of a color copy of the printout](https://commons.wikimedia.org/wiki/File:Wow_signal.jpg) · Big Ear Radio Observatory and North American AstroPhysical Observatory (NAAPO) · Public domain.*

## Where INTELLECT-4 got the Wow! signal wrong

> 6EQUJ5 Wow!

That was our entire message on 20 December 2026. Before any search results came back, INTELLECT-4 [named the telescope, date and observer](08-intellect4-pi5/pi/results/2026-12-20-wow/exchange.jsonl#L3). In the [completed reply the following day](08-intellect4-pi5/pi/results/2026-12-21-wow/visible.txt#L9), it got the peak wrong.

> the sequence shows a peak at '6' (highest intensity)

[Decode the six samples](https://bigear.org/6equj5.htm) and you get `6 → 14 → 26 → 30 → 19 → 5`. The peak is **`U`**, the fourth character.

**We watched inference live, one token at a time.** As the Pi wrote its answer, we could read the emerging text alongside the six expert IDs selected at each of the 43 layers. [This screen capture](assets/intellect4/pi5/wow-live.png) shows the run at position 4,262. The [43 routing rows for that one position](08-intellect4-pi5/pi/results/2026-12-21-wow/position-4262.csv) contain 258 expert selections. The Pi computed every token locally. A separate web search tool supplied information during the exchange.

**Where could the decision change?** The trace showed us which experts ran. To measure how sensitive the answer was to their weights, we mapped the difference between the model’s scores for `6` and `U`. For the [3D landscape in the film](https://github.com/HarleyCoops/Math-To-Manim/tree/84012fd0c26e7c6155a5286895dc65b1595508d5/docs/showcase/shape-of-intelligence-intellect4), we used a separate prompt that included the decoded intensities. On an H200, we varied the layer 42 weights in two directions and tested all 1,681 points on a 41 × 41 grid. The gold line marks where the scores tie. Crossing it changes which character the model favors.

## One question, one edit, one rollback

We took the [wording of the original error](08-intellect4-pi5/edit/run_alphaedit_suite.py#L399-L412) and stopped just before the wrong character. The Pi predicted `6` again. We [tested two edits separately](08-intellect4-pi5/pi/results/2026-12-29-alphaedit-pi5/README.md#L51-L52) at layer 42. One changed the shared expert. The other changed only routed expert 140. Each moved the prediction from `6` to `U`. That gives us two places to correct the answer while leaving open which earlier computations led to the mistake.

To test the edit on a new phrasing, we disabled network access and ran the same question three times on the Pi. We loaded the 25,280-byte shared expert overlay for the second run and cleared it for the third.

| [Offline Pi run](kit/pi5-run.txt) | Original | With edit | Edit removed |
|---|---:|---:|---:|
| Peak in `6EQUJ5` | `6` | **`U`** | `6` |
| `17 * 23 =` | `391` | `391` | `391` |

The arithmetic answer stayed the same, though its first-token probability shifted slightly. Removing the overlay restored all 129,280 first-step scores bit for bit on both prompts. We computed the edit on an H200 and [applied and tested it on the Pi](kit/#run-the-live-test).

It’s slow. On this run, the Pi took 28 seconds to process the arithmetic prompt and another 13.5 seconds to generate the two answer tokens.

## Watching an agent call a tool

**Can an agent repeat the same action while the computation behind it changes?** On MBPP problem 83, INTELLECT-4 made 18 consecutive Python calls with the same arguments, the same result and the same 152 generated tokens. Comparing neighbors gives 17 pairs. At every token we compared the six expert IDs in each of the 40 learned-routing layers.

| Problem 83 · preliminary routing observation | Result |
| --- | ---: |
| Aligned comparisons · 17 × 152 × 40 | 103,360 |
| Learned expert sets that changed | 91.1% |
| Experts retained on average | 3.32 of 6 |
| Hash-routed sets that changed in layers 0–2 | 0.0% |

The context grew every time the tool returned. The action stayed the same. **Did different experts produce the same combined direction?** The original trace recorded selections. To answer that question we need the vectors they contributed.

<p align="center">
  <a href="https://mermaid.ink/svg/pako:eNpVk1uP2jAQhf-KlX0NLbflpmoloICQogp1U15KHybxBCwcO7LNsnTFf-_YENLNk33O-WbGifMR5ZpjNGFRIfU5P4BxLJ3tFGPT37toukflmAN73EV_WKv1wmakrn-kiyRZzNNW_1tmvr4kOgfJVptfFPLkLCRTSqZaS0amvDtpcJbk_Dwp5sgNBaZVhYozg_Yk3T26vLVr6q2IWhngyEDZM5qm5BdyN35aKfYqtLOhrNNHVCy7sLBohvP5JEznfZtrahwAoCEgd-INnNDK3okktN_45SYsF8TOdVmBQYbvFRrX4PQGlUJZs4sArP2BsZJwYWfhDiGsFcFc1Mddh-DWT4XWsVwrZ7Rs6tJGsgzy4z2fS7D2OxZMijdkhZBy8oRQdIo8tkQecfL03B11sizOtdRm8tRpd7P-4BNaItiTqWk-LIbIH3RnPOoPhzXdHvWK3ugT7fycN7Qoij4fP9C8P-LdcY0Oxj1sD-5mi4OlO2bgMnlmvUc9No1ncRov41U4T6Mn8SZe1IM28jrehv47FcUsKtGUIDhd4o_IHbAM1zkDi94MwhaMgEyiDRn_GvdGn5RHIj89PT4rhcK5nzrog_aQj7teL-hrLKEU8uKNKdWStfwq_oZ2nWH1Hl3j_36j0MqAOr5WkAu1p313QAFF_1sj9fokVcD5bdvp0vbgSplARreIFGdOeL1e_wFcVybq?bgColor=ffffff">
    <img src="assets/intellect4/outpost-tool-loop.png" width="510" alt="INTELLECT-4 calls a tool, receives the result and continues. Aligned tool tokens lead to comparisons of expert activity and a planned replay test.">
  </a><br>
  <sub>Open the diagram in Mermaid Ink</sub>
</p>

*Blue shows the agent run. Green shows what we compare. The dashed steps are a proposed intervention experiment.*

[Outpost’s live observer](https://github.com/HarleyCoops/Substrate-Outpost/blob/main/OBSERVATIONS.md) follows the inference worker across chat, tool calls and benchmarks. For a tool call starting at token $t$, we start with the forward pass at $t-1$ that predicted it. We align the rest of the call the same way and join it to the tool’s result. This lets us ask whether the model became more certain about repeating an action as the context filled.

On one 96 GB Blackwell GPU, [the GSM8K runner](https://github.com/HarleyCoops/Substrate-Outpost/blob/main/gsm8k.py) gave each problem to a fresh Prime Agent session. The controller held the answer key. Outpost saved the expert vectors across all 43 layers and the full vocabulary logits for **2,529 predictions**. That lets us return to [the first token where the rejected call and the successful retry diverged](https://github.com/HarleyCoops/Substrate-Outpost#the-first-token-that-changed), even after the worker shut down.

On a running Outpost, use `./outpost watch --layer 42` in one terminal and `./outpost gsm8k --count 5` in another. The display samples live positions and shows each expert’s strongest SwiGLU channel and its share of the energy. The JSON view includes a seven-bin histogram of channel magnitudes. [Full capture](https://github.com/HarleyCoops/Substrate-Outpost/blob/main/OBSERVATIONS.md#full-capture-on-the-worker) runs by default on new workers even with the display closed. Keep a private checkpoint or dedicated volume before releasing the GPU. The earlier routes-only recordings lack those vectors.

## Inside expert 140

[**Open the calculation in JSON Crack**](https://jsoncrack.com/editor?json=https://raw.githubusercontent.com/HarleyCoops/Substrate/main/kit/expert-140.json) · [View or download the graph data](kit/expert-140.json) · [Read the expert loop](08-intellect4-pi5/engine/router.S#L470-L574)

At [position 4,262 in the Wow! run](08-intellect4-pi5/pi/results/2026-12-21-wow/position-4262.csv#L43), layer 42 selected `140, 227, 153, 63, 194, 144`. Follow expert 140 from its gate weights at byte offset `67,281,649,664` in the published store to the instructions on the Pi. The engine runs directly on the ARM64 CPU under Linux, without a C runtime.

### Following a token inside a single expert

The **router** chooses six experts and gives each a mixture weight. The **gate inside expert 140** controls which of its 2,048 intermediate channels pass a signal. Those are two different decisions. For one token, let $x$ be the 4,096 values entering the expert and define $E(v)=\sum_i v_i^2$. The six labels below mark places where we can measure that quantity.

<p align="center">
  <a href="https://mermaid.ink/svg/pako:eNp1k99u0zAUxl_lKL3EFUka2qRCk0Y7WqRVlRpCJ1EunMRuozpx5Dhry1QJBkhc8zLc8yh7EmwnXZnEcmV__n3fOfGfOyvhKbGGYFHGd8kGCwnv36wKgJuPK-vq4f4L_PkN74qylrB_HYuXFx6ygz7cYlaTamV9gm73AiYN-1WzEyyJAV1ke_4ZNJmGjhr6XtNR-Rw7MWyo2BEuAUtwbINeliU7QJhdRy0YGXCkQYbzEuom8uHnL8cGyZWvBUMDTpvq33T1cJdNrqPnOhg1vB5OzXDcWL9r65jviv_th6bHhl429A9TKMGMQHyAXYss1OKC15IIE7Ik2XojgXIBjmeftnWpyaUZzhQ_41dQ1XmbMFfKXG6IAJrdNjv-Aip1gCQ9-WeaSxiuqjGhEOOKKJaxYYdg6tAEVVLwLRl2Xrm-E8co4YyLYcex3djrP7Gu1Zm21nRAByR9tDqB7w0GJ6vt92jPbxe7uyyVm6Fb7p9k4XrfRlFKvTR4jEo8P3WDU1Q_6BH73AXcoAmK0Nj8xVkN0QhN0RLNTItnfYHmutCqsBBYORE5zlJ1ye8stWG5ue46Ry8a4QMWGY4ZqQwT42S7FrwutMXSbapPsywryEi3Z_S-PUgDV-uUF_ItzjN20AuXKoud5DD7bMo5g3JvHdE_z8yUErjYhiVOsmKt5m5fAYV6j2ep5ympxGnaTB1XTTcyZ9c4Jky3K0VNjsfjX3CWMHY?bgColor=ffffff">
    <img src="assets/intellect4/expert-140-energy.png" width="470" alt="Input E0 splits into gate E1 and up E2 before clamped SwiGLU E3, down E4 and scaling E5. The other experts join at the sum.">
  </a><br>
  <sub>Open the diagram in Mermaid Ink</sub>
</p>

The [gate](08-intellect4-pi5/engine/router.S#L489-L499) and [up](08-intellect4-pi5/engine/router.S#L501-L511) projections read the same input. The [ARM64 SwiGLU kernel](08-intellect4-pi5/engine/kernels_q8.S#L437-L482) caps the gate above 10 and clips the up signal on both sides. Then it multiplies corresponding channels.

```math
g=W_{\mathrm{gate}}x, \quad u=W_{\mathrm{up}}x, \quad
a_i=\min(g_i,10), \quad b_i=\max(-10,\min(u_i,10))
```

```math
h_i=\underbrace{\frac{a_i}{1+e^{-a_i}}}_{\mathrm{SiLU}(a_i)}\,b_i,
\qquad y=W_{\mathrm{down}}h, \qquad c_{140}=w_{140}y
```

### Move the signal one channel

We sent three hand-picked channels through the Pi’s compiled kernel. All three got the same up signal. The gate alone changed.

| Gate | Up | SwiGLU output | Squared output |
| ---: | ---: | ---: | ---: |
| −2 | 2 | −0.476812 | 0.227349 |
| 0 | 2 | 0 | 0 |
| +2 | 2 | 3.523188 | 12.412854 |

The positive channel carried **98.2%** of the output energy. Now hold the gate fixed at $[-2,2]$ and move the up signal from $[2,0]$ to $[0,2]$. The gate energy stays at 8 and the up energy stays at 4. Output energy rises from **0.227349 to 12.412854**, a **54.6×** change. Measuring only the two input totals would miss the effect of channel alignment.

### Which numbers change as the model answers?

We can inspect both the distribution of the stored parameters and the distribution of their contributions. The first gate row of expert 140 contains 4,096 decoded IQ1_S weights. We counted **1,965 negative and 2,131 positive**, ranging from −0.076153 to +0.080981. These weights stay fixed during ordinary inference. Each token changes the input, so the products $W_{ij}x_j$ can have a different distribution even when the engine reads the same row.

We ran two controlled inputs through **all three of expert 140’s actual matrices** on the Pi. Both contained the numbers 1 through 32 and zeros elsewhere. We moved the nonzero values over by 32 places. These probes use the published weights and synthetic inputs. The Wow! trace supplies the expert identity only.

| ARM64 measurement | Input indices 0–31 | Input indices 32–63 |
| --- | ---: | ---: |
| E₀ · input | 11,440 | 11,440 |
| E₁ · gate | 18,745.32 | 17,785.63 |
| E₂ · up | 18,877.14 | 20,252.44 |
| E₃ · SwiGLU | 92,166.17 | 139,125.21 |
| Strongest SwiGLU channel, zero-based | 783 | 408 |
| Share of E₃ in the ten strongest channels | 35.116% | 28.943% |
| E₄ · down | 318,756.67 | 494,042.36 |
| E₅ · example mixture weight 0.25 | 19,922.29 | 30,877.65 |

The [down projection](08-intellect4-pi5/engine/router.S#L521-L531) returns 4,096 values. The [weighted accumulation](08-intellect4-pi5/engine/router.S#L547-L570) scales them by $w$, so $E_5=w^2 E_4$. We chose 0.25 for the example. It leaves one-sixteenth of the down energy.

[Reproduce the measurements](kit/expert_energy.py) from the repository root on a Pi 5 with NumPy. Without a store argument the script runs the small gate experiments. With the [released store](kit/#obtain-the-local-weights), it checks the three matrix hashes before calling the assembly kernels.

```sh
make -C 08-intellect4-pi5 build/test_kernels
python3 kit/expert_energy.py "$STORE"
```

### When the experts meet

Let $A$ and $B$ be two weighted outputs. The interaction term gives us a direct test of reinforcement and cancellation.

```math
E(A+B)=E(A)+E(B)+2(A\cdot B)
```

For example, $[3,4]$ and $[3,4]$ each have energy 25 and together have energy 100. Reverse the second vector to $[-3,-4]$ and the sum has energy zero. With six routed experts and [one shared expert](08-intellect4-pi5/engine/router.S#L583-L670), there are 21 pairs per layer. We can measure all of them before comparing the combined output with the residual stream.

That gives us a test for problem 83. If the expert IDs change but the summed outputs stay aligned, compare the shared branch, the pairwise cross terms and the dominant channels. If the summed outputs diverge but the residuals remain aligned, look at how much of the previous state passes through. If neither stays stable, follow the token probabilities and attention path.

**Magnitude alone cannot establish causation.** A small change can flip a close token decision. For [Failure Is All You Need](#is-failure-all-you-need), the next test is to replay the same prefix, change one contribution, measure the token margin and tool outcome, then roll back and check unrelated prompts. How little of the computation must change to break the loop?

<details>
<summary>From the first gate row to the ARM64 instructions</summary>

Here are five instructions from the [gate and up kernel](08-intellect4-pi5/engine/kernels_iq.S#L50-L118). The codebook lookup has already unpacked the weight values into `v3` and `v4`.

```asm
ldp     q5, q6, [x13], #32
movi    v7.4s, #0
sdot    v7.4s, v3.16b, v5.16b
sdot    v7.4s, v4.16b, v6.16b
addv    s7, v7.4s
```

**A separate Pi calculation with a known input.** We used the first gate row of expert 140 and a test vector containing 1 through 32 followed by 4,064 zeros. The original route log identifies the experts. We supplied this vector to check the arithmetic independently of the original hidden state.

| Operation | Result on this test |
| --- | --- |
| `ldp` and `movi` | Load 32 signed activation bytes and clear four accumulators |
| First `sdot` | Accumulate 16 products into four lanes → `−16, 0, −76, −56` |
| Second `sdot` | Add the next 16 products → `−154, 0, −290, 198` |
| `addv` | Sum the lanes → `−246` |
| [Correct and scale](08-intellect4-pi5/engine/kernels_iq.S#L87-L118) | The first gate output is `−0.21072219`, matching the NumPy reference |

The [SwiGLU kernel](08-intellect4-pi5/engine/kernels_q8.S#L437-L489) combines the gate and up vectors. The down projection returns 4,096 values. The engine [weights and adds](08-intellect4-pi5/engine/router.S#L547-L574) each routed contribution, then adds the shared expert. Finding an expert in a trace tells us it participated. Measuring its effect on the answer takes a separate experiment.

**Reproduce the gate calculation on a Pi 5**

From the repository root, with NumPy, GNU binutils and the [published store](kit/#obtain-the-local-weights) assembled locally, set `STORE` to the path of the `.store` file. This reads just the first 800-byte gate row and checks its digest before running the assembly test harness.

```sh
cd 08-intellect4-pi5
make build/test_kernels
PYTHONPATH=tests python3 - "$STORE" <<'PY'
import hashlib, struct, sys
from pathlib import Path
import numpy as np
import test_kernels as k

with open(sys.argv[1], "rb") as store:
    store.seek(67281649664)
    row = store.read(800)
assert hashlib.sha256(row).hexdigest() == "7cce9810e977772ccac3905bb3594a54a969f2f239cec7b002d447f47ddd33c6"
x = np.zeros(4096, dtype="<f4")
x[:32] = np.arange(1, 33)
client = k.KernelHarnessClient(Path("build/test_kernels"))
try:
    result = client.call(4, struct.pack("<II", 4096, 1) + x.tobytes() + row)
finally:
    client.close()
q, scales, values, sums = k.quantize_q8_K_ref(x)
assert result[:-4] == q
expected = k.gemv_iq1_s_q8_K_ref(row, scales, values, sums, 4096, 1)
assert result[-4:] == expected.tobytes()
print("First gate output", expected[0])
PY
```

</details>

## Inspect an answer

**Replay a recorded trace on any laptop** with Python 3.11+. This reads the [recording](kit/trace-example.json) without downloading weights or running inference.

```sh
git clone https://github.com/HarleyCoops/Substrate.git
cd Substrate
python3 kit/trace_answer.py
```

The model generated a space and then `391`. At layer 42, expert 147 was the only routed expert selected for both steps. Add `--all-layers` to inspect the six selections at each of 43 layers.

**[Trace your own prompt on the Pi](kit/#trace-your-own-prompt)** to see the live routes and the strongest activation channels in the shared expert at layer 42. When sharing a replication, include your commit, hardware, timings and rollback check. Keep private prompts out of public logs.

## Is failure all you need?

Can the internal activation associated with a model's failure provide enough information to selectively trigger its own repair?

**[Phase 11 · Conditional Weight Editing: Failure is all you need](11-conditional-weight-editing/)**

**Not reliably in this pilot.** On eight held-out Dakota prompts, all three controllers fixed both second-person openings and preserved the one control that already scored correctly. But the linear controller also applied the edit to **3 of 6** controls, and both recurrent controllers applied it to **4 of 6**. Our [pass rule](11-conditional-weight-editing/PROTOCOL.md) allowed none.

| Held-out policy | Correct opening | Opening + object | Edit applied to controls |
|---|---:|---:|---:|
| Never edit | 1/8 | 1/8 | 0/6 |
| Always edit | 2/8 | 1/8 | 6/6 |
| Linear gate | 3/8 | 2/8 | 3/6 |
| Normalized residual loop | 3/8 | 2/8 | 4/6 |
| Spinor loop | 3/8 | 2/8 | 4/6 |

For `wata waŋ duha`, the live spinor gate changed “I have a boat” to “thou hast a canoe.” For `wata waŋ bduha`, it kept “I have a boat.” But it switched the edit on for **every** `tipi` prompt, regardless of who had the house. The spinor loop showed no advantage over the simpler gates.

We ran frozen 284B INTELLECT-4 on a Raspberry Pi 5. Before the first answer token, each gate saw only the layer 42 activation and chose whether to apply an existing weight edit. The spinor gate acted live. We scored the other gates by replaying their choices against the same paired outputs. The scores measure English openings and accepted objects, not complete translations.

[All eight held-out decisions](11-conditional-weight-editing/#held-out-results) · [Results JSON](11-conditional-weight-editing/results/pilot01.json) · [Earlier Breakout experiment](https://github.com/HarleyCoops/FailureIsAllYouNeed/tree/37d2dee30e268afc908922402d98a79715ccad8a)

## Earlier experiments

**Dec 30 · [Does a spinor update help a looped transformer on a Raspberry Pi 5?](10-spinor-loop-pi5/)** We trained 18 small next-byte predictors on the Pi and wrote the inference kernels in ARM64 assembly. The [paper](https://github.com/evaccorp/spinor_loop_transformer/blob/0430bbc2ae9c56a2e8de5e0813cb010916cd4782/spinor_loop_transformer.pdf) proposes keeping each token's state on a sphere as the same weights act on it repeatedly. We tested that update separately from the paper's simpler bilinear feed-forward layer.

At three loops, the spinor + bilinear model scored **17.1% more bytes per second** than RMS + SwiGLU. Keeping the bilinear layer and switching back to RMS gave **19.5% more** than the same baseline. SwiGLU predicted the held-out text best. These are [fixed-depth, single-core measurements](10-spinor-loop-pi5/results/fixed.json) in an OS-free KVM guest on the Pi, not text generation rates. [Phase 11](11-conditional-weight-editing/) tests the spinor update in a different role: deciding when to apply an edit to INTELLECT-4.

**Dec 29 · Generic GPU-to-Pi Weight Editing on 284B `INTELLECT-4` (`SUBPATCH1` / 3rd-Surface `.subp` Overlays — `24 KiB` Fixes on a `67.91 GB` Store).** Without modifying a single byte of the immutable `67.91 GB` `SUBI4ST` store (`O_RDONLY`) on the Raspberry Pi 5, we compiled closed-form FP32 low-rank weight edits on `1x NVIDIA H200` (`121.3 s`) projected strictly onto the **896-dimensional Layer-42 orthogonal null space ("3rd surface")** (`99.96%` background SwiGLU variance blocked across `2,764` multi-domain tokens) and executed them natively inside our freestanding zero-`libc` ARMv8.2-A engine (`08-intellect4-pi5/`, `190 KiB` static ELF):
- **Repairing the Dec 21 `6EQUJ5` Wow! Signal Peak Bug (`'6' -> 'U'`, `24.7 KiB` `.subp`):** Both `SITE_SHARED_DOWN` (`wow_peak_u_shared.subp`, `0.00004` nats control KL) and single-expert `SITE_ROUTED_DOWN` (`wow_peak_u_routed.subp` on `L42:E140`, `0.00005` nats control KL, firing sparsely on `4/7` steps) flip `INTELLECT-4` on the Pi 5 from `"6' then declining 'EQU"` (`P('6') = 93.62%`) to **`"U' (strongest)"`** (`P('U') = 98.92%`) and generalize **`3/3` (`100%`)** across unseen paraphrases (`P('U') = 99.82%`).
- **Dakota person controls (`120.8 KiB` `dakota_duha.subp`):** The edit changed `wowapi waŋ duha` from “he has a book” to “thou hast a book.” All five `duha` prompts then began with “thou hast,” but so did both controls: `bduha` (“I have”) and `yuha` (“he has”). The [seven Pi probes](08-intellect4-pi5/pi/results/2026-12-29-alphaedit-pi5/pi5_dakota_duha_transfer.json) show why repeating the right phrase with other nouns is not enough to establish that the model learned the distinction.
- **Generic 10-Fact Adapter & 3-Domain Linear Stacking (`enterprise_10.subp`, `1,009.7 KiB`):** Compiles 10 arbitrary contract/policy/2026 rules into one `.subp` (`10/10` targets, `9/10` unseen paraphrases) and stacks simultaneously with `wow_peak_u_shared.subp` + `dakota_duha.subp` on the Pi 5 while preserving `17 * 23 = 391` (`KL = 0.00276` nats) and Li Bai's `床前明月光 -> 疑是地上霜` (`KL = 0.00126` nats) token-for-token, with **`0.000000e+00`** instant `CLEAR_PATCHES` rollback across all `129,280` logits and a live HTTP Weight-Editing Workbench ([`08-intellect4-pi5/edit/workbench.py`](08-intellect4-pi5/edit/workbench.py)). [Architecture & 3rd-surface math](08-intellect4-pi5/edit/README.md) · [`SUBPATCH1` binary spec](08-intellect4-pi5/store/PATCH_FORMAT.md) · [Verified H200 + Pi 5 results & `.subp` adapters](08-intellect4-pi5/pi/results/2026-12-29-alphaedit-pi5/README.md) · [Watch 5-act 720p30 3D gradient film](https://github.com/HarleyCoops/Substrate/releases/download/subpatch1-third-surface-2026-12-29/third_surface_gradients_720p30.mp4) · [Hugging Face `.subp` Hub](https://huggingface.co/HarleyCooper/INTELLECT-4-SUBPATCH1-ThirdSurface) · [GitHub Release](https://github.com/HarleyCoops/Substrate/releases/tag/subpatch1-third-surface-2026-12-29)

**Dec 27 · Looped Weight-Space Programming on a Raspberry Pi 5 (`42 KiB` zero-`libc` ARM64 — up to `138.1x` faster than NumPy).** We ported Substrate's freestanding ARMv8.2-A engine design to **Looped Weight-Space Programming** ([arXiv:2612.41432](https://arxiv.org/abs/2612.41432), [`mbzuai-oryx/LoopedWSP`](https://github.com/mbzuai-oryx/LoopedWSP)): one **`42,112`-byte** static ELF (`09-looped-wsp-pi5/`, zero `libc`, zero `libm`, SHA-256 `0e7a23a5862bd865825ffd188294d87119df715887df3da85846c4fc46394c3e`) runs 15 LLM-written sparse FP64 algorithmic transformers natively on a Raspberry Pi 5, executes live 4-, 6-, and 72-weight surgery with zero retraining, and serves as a real-time HTTP co-processor for Prime Intellect's `rfp-gym`. Zero task-specific solver code exists in the binary — swap the `.wsp` store, swap the algorithm.

<p align="center">
  <img src="assets/looped-wsp/maze-wave-pi5.gif" width="76%" alt="Animated 30x30 Maze-Hard BFS wave and shortest path filling itself in from real per-loop hidden states captured on Raspberry Pi 5 ARM64 assembly (wsp-pi5).">
</p>

*Real per-loop neural hidden-state capture (`--trace-frames`) from `build/wsp-pi5` on Raspberry Pi 5 (`432.8 ms` measured, early-stopped at loop `150 / 1,800`, `28 KiB` store with `922` nonzeros). The cyan BFS wavefront (residual dims `7–9`) expands from Goal `G` to Start `S`, and the orange pointer trace (dim `14`) fills the shortest path back to `G`.*

## Dec 27 · Looped Weight-Space Programming on the Pi (42 KiB Zero-`libc` ARM64)

### Real-Work Application: Dakota1890 Indigenous Language Engine (`dakota-riggs-pi5` + `132 KiB` Rule Transformers, \$0 Training)

Beyond the paper's algorithmic benchmarks, we compiled **real Dakota1890 linguistics AND the full 1890 dictionary graph** (Stephen R. Riggs, *A Dakota-English Dictionary*, 1890; [`Dakota1890`](https://github.com/HarleyCoops/Dakota1890)) analytically into `SUBWSP1` sparse FP64 looped transformers with **zero training (\$0.00 compute)**:

#### Option 2 · Full Riggs (1890) Lexicon Graph in One Zero-`libc` Pi 5 ARM64 Binary (`dakota-riggs-pi5`)

We compiled the **entire 1890 Riggs Dakota-English & English-Dakota Lexicon Graph** (`15,057` Dakota headwords / `16,227` entries, `6,211` English headwords / `6,579` senses, and `3,348` acyclic `derived_from` morphological graph edges up to 5 hops deep) into **`dakota_lexicon.wsp`** (`4.88 MiB`, `391,406` nonzeros, `d_model = 2,067`, `2` layers, `0` attention heads, `vocab_out = 21,269`) and linked it with the exact same ARM64 sparse Transformer kernels + UTF-8 dictionary card payload into one self-contained, zero-`libc`, zero-Python Raspberry Pi 5 executable **`build/dakota-riggs-pi5`** (`13.2 MiB`, SHA-256 `a2e9bfd32c3e...`). Bit-exact parity with the unchanged `42,112`-byte `build/wsp-pi5` binary is **`9 / 9 (100.0%)`**.

<p align="center">
  <img src="assets/looped-wsp/riggs-lexicon-pi5.png" width="100%" alt="Full Stephen R. Riggs (1890) Lexicon Graph compiled into one zero-libc Raspberry Pi 5 ARM64 binary: 99.95% exact (0.9996 reward) across all 5,884 LexGym tasks in 7.05 s (1.085 ms median), 5-hop etymology walk wićoćaŋtahde -> ya inside looped transformer iterations, and 1-weight edge surgery sever_single_edge_ahda.">
</p>

| Full Riggs Lexicon Binary (`dakota-riggs-pi5`, Pi 5 ARM64) | Split | N | Exact | LexGym Reward | Pi 5 Median | Loops | Base `Inkling-2-Small` (\$0) | Tinker SFT Pass 3 (\$33.70) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `en_to_dak` (English -> Dakota) | `eval_recall` | 300 | **100.00%** | **1.0000** | 1.095 ms | 2 | 5.3% | 85.3% |
| `gloss` (Dakota -> English) | `eval_recall` | 300 | **100.00%** | **1.0000** | 1.252 ms | 2 | 0.7% | 81.7% |
| `lookup_gloss` (Dictionary lookup) | `eval_heldout_rule` | 1,401 | **99.93%** | **0.9993** | 1.075 ms | 2 | 76.7% | 100.0% |
| `lookup_root_gloss` (2-hop neural graph walk) | `eval_heldout_rule` | 225 | **100.00%** | **1.0000** | 1.544 ms | 3 | 89.3% | 100.0% |
| `pos` / `root` / `syllabify` | `eval_heldout_rule` | 3,176 | **100.00%** | **1.0000** | 1.08 ms | 2 | 29.3–38.0% | 72.0–90.7% |
| `inflect` (Full Riggs forms) | `eval_heldout_rule` | 482 | **99.59%** | **0.9967** | 1.083 ms | 2 | 0.0% | 49.3% |
| **All 8 LexGym Tasks Combined** | **All** | **5,884** | **99.95%** | **0.9996** | **1.085 ms** (`835 q/s`) | **2–3** | **27.8%** | **82.3%** |

- **Multi-Hop Etymology Walks & 1-Weight Graph Surgery on Pi 5 (zero retraining):**
  - `wićoćaŋtahde` walks **5 morphological hops** inside the Looped Transformer's iterations (`wićoćaŋtahde -> ćaŋtahde -> ahde -> ahda -> hda -> ya`, `7` loops, bit-exact early stop, **`3.43 ms`**).
  - `sever_single_edge_ahda` (**1 single weight edited** out of `391,406`: `nnz 391,406 -> 391,405`): snaps `ahda -> hda` so `wićoćaŋtahde` halts cleanly at **`ahda`** (`5` loops, `2.61 ms`) while sibling 4-hop chain `kahdica -> kahdi -> ahdi -> hdi -> hi` (`6` loops) stays **100% untouched**.
  - `sever_etymology` (`3,348w`): `lookup_gloss` stays **`99.93%`** while 2-hop `lookup_root_gloss` collapses **`100.00% -> 2.22%`**; `holdout_mask` (`1,411w`): held-out `lookup_gloss` drops **`99.93% -> 0.00%`** while train recall stays **`100.00%`**; `disable_english_half` (`6,211w`): `en_to_dak` drops **`100.00% -> 0.00%`** while Dakota `gloss` stays **`100.00%`**.
  - [Full verified Riggs Lexicon Pi 5 results & SHA256SUMS](09-looped-wsp-pi5/pi/results/2026-12-27-dakota-lexicon/) · [Standalone ARM64 assembly (`dakota_riggs_main.S`)](09-looped-wsp-pi5/engine/dakota_riggs_main.S) · [Graph compiler (`compile_lexicon.py`)](09-looped-wsp-pi5/dakota/compile_lexicon.py)

#### Option 1 · Pure-Rule Zero-Memorization Dakota1890 Transformers (`132 KiB` Total, Unseen Held-Out Families)

For pure rule generalization on completely unseen word families with **zero dictionary lookup**, three compact compiled transformers (`dakota_ortho.wsp` `20 KiB`, `dakota_syllabify.wsp` `48 KiB`, `dakota_morph.wsp` `64 KiB` — **`132 KiB` total, `4,445` nonzeros**) run natively on the **unchanged `42,112`-byte `build/wsp-pi5` binary**:

<p align="center">
  <img src="assets/looped-wsp/dakota-wsp-pi5.png" width="100%" alt="Dakota1890 Weight-Space Programming on Raspberry Pi 5: 83.2% exact (0.929 reward, 98.35% boundary F1) across 1,446 unseen Riggs words at 0.555 ms/word, 39.0% exact / 0.463 F1 reward across 482 unseen inflect verbs at 1.444 ms/verb, and all 8 live dialect/ablaut/-pi weight-space surgeries.">
</p>

| Dakota1890 Held-Out Evaluation on Pi 5 (`build/wsp-pi5`) | Store / NNZ | Edits | Exact Match | LexGym Reward | Key Metric | Pi 5 ARM64 |
|---|---|---:|---:|---:|---|---:|
| `dakota_ortho.wsp` (310 Riggs + VLM strings) | 20 KiB / 390 | 0w | **100.00%** | — | `canon()` bit-exact | **0.019 ms** |
| `dakota_syllabify.wsp` (**1,446 unseen Riggs words**) | 48 KiB / 2,005 | 0w | **83.20%** | **0.9289** | `98.35%` boundary F1, `100%` letters | **0.555 ms** (`10.7` loops) |
| Surgery: `disable_onset_clusters` (45 onset pairs) | 48 KiB / 1,825 | 180w | 48.20% (`-35.0 pp`) | 0.7024 | `77.40%` boundary F1 (`-21.0 pp`) | 0.536 ms |
| Surgery: `stress_initial_2w` (peninitial -> initial) | 48 KiB / 2,005 | **2w** | 17.57% | 0.6614 | `98.35%` boundary F1 (**invariant**) | 0.548 ms |
| `dakota_morph.wsp` (**482 unseen Riggs verbs**, 1SG) | 64 KiB / 2,050 | 0w | **39.00%** | **0.4630** | `50.83%` gold-form hit (`18/18` paradigms) | **1.444 ms** |
| *Reference: Base `Inkling-2-Small` (multi-GB LLM, \$0)* | *Cloud* | — | *32.7% / 0.0%* | *0.572 / 0.017* | *Held-out `syllabify` / `inflect`* | — |
| *Reference: `Inkling-2-Small` Tinker SFT Pass 3 (\$33.70)* | *Cloud* | — | *90.7% / 49.3%* | *0.961 / 0.613* | *Held-out `syllabify` / `inflect`* | — |

- **Live Indigenous Language Weight-Space Surgery (zero retraining, 100% verified on Pi 5):**
  - `dakota_to_lakota` (`16w` ortho / `22w` morph): Santee Dakota -> Teton Lakota dialect & SLO orthography (`ahdata -> aglata`, `yuha -> bluha/luha`, `waći -> wačipi`, `mda -> mna`).
  - `disable_animate_pi` (`4w`): suppresses animate plural `-pi` (`manipi -> mani`, `waćipi -> waći` — exact analytical twin of our Dec 26 `INTELLECT-4` `-pi` ablation).
  - `disable_ablaut` (`1w`): toggles stem-final `a -> e` ablaut before `-śni` / `-kta` (`sapeśni -> sapaśni`, `yutekta -> yutakta`).
  - [Full verified Dakota1890 WSP results & SHA256SUMS](09-looped-wsp-pi5/pi/results/2026-12-27-dakota-wsp/) · [Analytical compilers (`dakota/`)](09-looped-wsp-pi5/dakota/)

#### Definitive Status Update (Dec 29) · Did We Weight-Edit Dakota1890 onto `INTELLECT-4`?

> **No.** We did **not** use weight editing to push Dakota1890 weights onto `PrimeIntellect/INTELLECT-4`, and **no Dakota-modified `INTELLECT-4` checkpoint exists**. Every `INTELLECT-4` store in Substrate (`08-intellect4-pi5`, `67.91 GB` on Pi 5) runs unmodified base `PrimeIntellect/INTELLECT-4` weights.

Three separate tracks are kept strictly distinct in this repository:
1. **Standalone LoopedWSP weight compilation & surgery (`09-looped-wsp-pi5`, Dec 27):** `dakota-riggs-pi5` (`4.88 MiB` `.wsp`) and the `132 KiB` rule models compile Dakota1890 from scratch into brand-new sparse FP64 `SUBWSP1` circuits. Zero weights from these stores were ever grafted or edited into `INTELLECT-4`.
2. **Inference-time causal hooks on `INTELLECT-4` (`08-intellect4-pi5`, Dec 26):** The Dakota `-pi` animacy study ran temporary forward-pass ablations on read-only `IQ1_S / Q8` weights (`0.000e+00` unity audit), isolating the `6`-brick backbone without editing or saving any weights. (Dec 20 calibration used 4 Dakota chunks solely to collect quantization scales for `L41:E230`.)
3. **Full-parameter gradient SFT attempt (`09-looped-wsp-pi5/dakota_prime/`, Dec 27–28):** Putting the `138,206`-row Dakota1890 Omnicorpus (`12.6M` tokens, [`HarleyCooper/dakota1890-omnicorpus-full`](https://huggingface.co/datasets/HarleyCooper/dakota1890-omnicorpus-full)) into `284B` `INTELLECT-4-bf16` was attempted via **Muon gradient-descent SFT** (not analytic weight editing, which collapses pretrained LLMs past ~1k patches). All `8` Prime Hosted Training runs (`q7yamr191y2hr3b3iingymd1` through `ndsnwnc7dkay0ag5p72kdu0f`) failed or stopped before Step 1 (`0` steps, `0` checkpoints, `$30.52` billed across runs + staging sandboxes) due to the `RTX_PRO_6000B_96GB` `SM120` `99 KB/SM` shared-memory hardware cap and Prime's `H100_80GB` launcher injecting the removed `--model.conversion-dir` flag into `prime-rl`.

[Full Dec 29 forensic audit, run ledger, and corpus recipe (`09-looped-wsp-pi5/dakota_prime/`)](09-looped-wsp-pi5/dakota_prime/README.md)

### LoopedWSP (`arXiv:2612.41432`) Benchmarks & Maze Surgery on Pi 5

| Benchmark on Raspberry Pi 5 (single-core ARM64 `wsp-pi5`) | Store | Nonzeros | `wsp-pi5` (measured) | NumPy Ref (measured) | Speedup |
|---|---:|---:|---:|---:|---:|
| `clrs_lcs_length` (`more_networks`) | 3,964 KiB | 334,313 | **4.1 ms** | 560.8 ms | **138.1x** |
| `boolean_expressions` (BBH) | 108 KiB | 6,756 | **19.85 ms** | 1,459.3 ms | **73.5x** |
| `graph` (shortest path, 13 edges) | 32 KiB | 642 | **0.92 ms** | 64.5 ms | **69.8x** |
| `chains` (8-hop arithmetic) | 28 KiB | 698 | **0.044 ms** | 1.40 ms | **31.6x** |
| `web_of_lies` (BBEH, 27 layers, prefix KV) | 836 KiB | 44,550 | **80.66 ms** | 2,081.1 ms | **25.8x** |
| `maze` 30x30 (exact 5x5 grid, 150 loops) | 28 KiB | 922 | **467.9 ms** | 4,795.6 ms | **10.3x** |
| `hanoi` N=10 / N=14 (1,023 / 16,383 moves) | 72 KiB | 3,686 | **63.4 ms / 14.04 s** | 575.8 ms / — | **9.1x** |
| `sudoku_extreme` (converges at loop `649 / 40,000`) | 268 KiB | 17,014 | **2.01 s** | — | PASS |
| `maze` 128x128 (OOD, `16,384` cells, same `922` nonzeros) | 28 KiB | 922 | **130.4 s** | — | PASS |

<p align="center">
  <img src="assets/looped-wsp/maze-wave-progression.png" width="100%" alt="Five-panel progression strip of 30x30 Maze-Hard at loops 0, 38, 74, 112, and 150 captured from wsp-pi5 on Raspberry Pi 5.">
</p>

<p align="center">
  <img src="assets/looped-wsp/maze-surgery-4panel.png" width="100%" alt="Four-panel Raspberry Pi 5 Weight-Space Surgery comparison: Baseline (0 weights), Reverse Wave (4 weights), Wall Phase crossing 6 walls (6 weights), and Reverse Tie-Break taking an alternate shortest corridor (72 weights).">
</p>

*Section 8 Weight-Space Surgery executed directly on packed `SUBWSP1` stores on the Pi 5 with zero retraining (`20 / 20` exact across all four behavioral rules: `0w` baseline, `4w` reverse wave origin, `6w` wall phase / ghost mode crossing walls at `264.4 ms` mean, and `72w` inverted tie-break `U < R < L < D`).*

- **Honest scope:** Speedups come from exploiting `95%–99.97%` structural sparsity in CSC/CSR FP64 assembly, register-fused ReLU-gated MLPs, zero Python loop overhead, and exact fixed-point early stopping. On large dense `O(N^2)` attention (`planbench_blocksworld`, `n = 2,398`, `14` heads), single-threaded `wsp-pi5` (`129.8 s`) trails 4-thread OpenBLAS NumPy (`53.4 s`, `0.41x`).
- **Live web demo & RL gym bridge:** [`09-looped-wsp-pi5/pi/server.py`](09-looped-wsp-pi5/pi/server.py) serves an interactive maze-drawing + weight-space surgery web workbench and `/api/solve` JSON endpoint straight from the Pi 5, wired into Prime Intellect's `rfp-gym` (`verifiers v1`) as `LoopedWspToolset` (`wsp_*`: `0.017 ms` adjustment chains, `0.147 ms` dependency graphs, `6.54 ms` boolean mandatory gates, `162.6 ms` 3-SAT constraints, `2.04 s` Sudoku-Extreme — `10 / 10` live Pi 5 tests verified over Tailscale).

<p align="center">
  <img src="assets/looped-wsp/live-workbench-pi5.png" width="92%" alt="Live Raspberry Pi 5 Looped-Transformer Workbench executing 17-clue Sudoku-Extreme on wsp-pi5 in 2041.663 ms (649 / 40000 loops, Verified PASS).">
</p>

[Full `09-looped-wsp-pi5` documentation](09-looped-wsp-pi5/) · [Verified Pi 5 benchmark & surgery JSONs](09-looped-wsp-pi5/pi/results/2026-12-27-pi5-demo/) · [Interactive HTML5 replay](09-looped-wsp-pi5/pi/results/2026-12-27-pi5-demo/demo_replay.html) · [Pi 5 runbook](09-looped-wsp-pi5/pi/RUNBOOK.md) · [Tweet thread](09-looped-wsp-pi5/pi/results/2026-12-27-pi5-demo/tweet_thread.md)

---

## 284B INTELLECT-4 on the Pi (`08-intellect4-pi5`)

**We ran all 43 layers of a 284-billion-parameter language model on a 16 GB Raspberry Pi 5.** Now we test intelligence from both sides of the weights: changing what the model sees outside the weights, and intervening on single experts inside the weights.

## Intelligence and the environment

Look at the circled column on the [Big Ear printout](assets/intellect4/pi5/Wow_signal.jpg). Our entire user message to [INTELLECT-4](https://huggingface.co/PrimeIntellect/INTELLECT-4) was `6EQUJ5 Wow!`. The model named the telescope, date and observer in its [first search request](08-intellect4-pi5/pi/results/2026-12-20-wow/exchange.jsonl#L3), **before any search results came back**. We can see what the model wrote and exactly when outside information entered the conversation.

**Writing an answer and writing a tool request are the same computation: predict the next token.** Executing the request is a separate act. The model can write `search_opportunities` in a sentence without anything happening.

```mermaid
flowchart LR
  M["INTELLECT-4 predicts tokens"] -->|"ordinary reply"| R["Reader"]
  M -->|"tagged request"| B["Bridge checks request"]
  B -->|"if allowed"| T["Tool runs"]
  T -->|"result as new input tokens"| M
```

In our [native loop](#dec-24--native-tool-calling-on-the-pi), the [renderer](08-intellect4-pi5/agent/renderer_bridge.py#L265) puts the tool’s name, description and JSON parameter schema into the prompt. The model sees tokens, not a C++ function. The C++ bridge asks the [ARM64 engine](08-intellect4-pi5/engine/main.S) for one token at a time over two Linux pipes. It checks the complete request before allowing a tool to run. The result goes back into the same session. The engine keeps its attention history (the KV cache). The weights stay fixed.

**Does the model follow the evidence or the first result?** Our first external environment for this bridge is workspaceAlberta. In two searches from the Pi, the same query returned the same two notices in opposite orders. Can the model match the buyer and title, use the returned reference to open the right notice, then quote the evidence and link to the source?

A separate client on the Pi made those live calls over HTTPS using the Model Context Protocol (MCP). **We supplied the requests, not INTELLECT-4.** In the replay experiment, the model must generate both requests. We’ll compare which reference it requests, what it writes and [which experts it selects](#from-the-printout-to-the-experts). A routing trace alone can’t tell us why it chose a record.

The **environment** defines what the model can do, what it observes and how we score the attempt. We can freeze the two search results, swap their order and run the same test again. A [verifiers taskset](https://docs.primeintellect.ai/verifiers/tasksets) packages those rules for reuse. Scoring a run measures behavior. Training would be a separate experiment.

## What the Pi has done

[Substrate](08-intellect4-pi5/) runs Prime Intellect’s INTELLECT-4 in handwritten ARM64 assembly. We used GPUs to prepare the weights. The Pi ran inference locally, without a GPU or a cloud inference API. It executed multiplication locally and used a separate relay for web searches.

**The Wow! signal.** Read the circled column from top to bottom: `6`, `E`, `Q`, `U`, `J`, `5`. The model read `EQU` as a single token. The [Pi terminal capture](#the-answer-came-on-the-third-run) shows the answer streaming on the third run. At **16:37 UTC on 21 December 2026**, the Pi finished writing its [complete answer](08-intellect4-pi5/pi/results/2026-12-21-wow/visible.txt).

**30 December 2026.** [Spinor loop experiment](10-spinor-loop-pi5/). Models trained for exactly three loops struggled at twelve. [Varying the training depth, anchoring to the input and limiting backpropagation](10-spinor-loop-pi5/results/variable.json) reduced twelve-loop loss for all three architectures. That recipe used more forward passes. We tested it on small models trained from scratch, not on INTELLECT-4.

**29 December 2026.** [GPU-to-Pi 3rd-surface weight editing (`SUBPATCH1`) on `284B INTELLECT-4`](08-intellect4-pi5/pi/results/2026-12-29-alphaedit-pi5/README.md) and [definitive prior Dakota-on-`INTELLECT-4` audit](#definitive-status-update-dec-29--did-we-weight-edit-dakota1890-onto-intellect-4). Confirmed first that the base `67.91 GB` `INTELLECT-4` store remains 100% unmodified (`O_RDONLY`, Section-0 `manifest_sha256` `fc68abb446c6cf3e...`, zero prior Dakota SFT checkpoints from [`dakota_prime/`](09-looped-wsp-pi5/dakota_prime/README.md)), then built and hardware-verified `SUBPATCH1` (`.subp`) null-space weight overlays compiled on `1x H200` and executed natively in zero-`libc` ARMv8.2-A assembly on `wa-pi5` (`24.7 KiB` `6EQUJ5` `'6' -> 'U'` fix across shared & routed experts, `120.8 KiB` Dakota `duha` adapter that also changed both person controls, `1,009.7 KiB` 10-fact enterprise adapter, 3-domain simultaneous stacking, `0.000000e+00` rollback, and live HTTP Workbench).

**27 December 2026.** [Looped Weight-Space Programming on the Pi](#dec-27--looped-weight-space-programming-on-the-pi-42-kib-zero-libc-arm64). We ported Substrate's freestanding zero-`libc` ARMv8.2-A engine architecture to [LoopedWSP](https://arxiv.org/abs/2612.41432) (`09-looped-wsp-pi5/`, **42,112-byte** static ELF, full FP64 precision). One binary runs 15 algorithmic transformers on the Pi 5 up to **138.1x faster** than NumPy, solves 128x128 mazes and Sudoku-Extreme locally, executes Section 8 weight-space surgery (**4, 6, and 72 weights**, `20 / 20` exact with zero training), and serves as a live HTTP co-processor for Prime Intellect's `rfp-gym`.

**26 December 2026.** [Causal anatomy of a 284B router](#dec-26--causal-anatomy-of-a-284b-router) and [the 16 GB cache-slab wall on the Pi](#dec-26--the-16-gb-cache-slab-wall-on-the-pi). Direct single-expert interventions (`0.000e+00` unity audit `measured`) show when a sixth-seat swap forks free-running generation (`step 39`), uncover a Chain-of-Thought vs. routed-MoE double dissociation and `6`-brick Dakota `-pi` backbone, and measure the physical page-cache wall (`7.48 GiB` shared weights) that caps Pi 5 expert slabs.

**25 December 2026.** [The sixth expert](#dec-25--the-sixth-expert). At one decision on the Pi, the expert ranked eighth on the H200 took the sixth seat. We measured how far the router input would have to move to reverse the ranking.

**24 December 2026.** [INTELLECT-4 called a tool without a general-purpose agent](#dec-24--native-tool-calling-on-the-pi). The Pi multiplied 17 by 23 in ARM64 assembly. The model read the result and explained why the boxes held **391 parts**.

**23 December 2026.** The Pi [passed every check on 10 of 12 held-out tasks](#dec-23--twelve-held-out-tasks-on-the-pi). With adaptive loading off, the 2 GiB cache served **43.31% of expert selections** from RAM.

**A poem on the Pi.** We gave the model five Chinese characters and a comma: `床前明月光，`. It finished the poem and added Li Bai’s name. [Change one character and watch the routes at the same comma](#dec-23--two-openings-to-one-poem).

<p align="center">
  <a href="https://github.com/HarleyCoops/Substrate/releases/download/shape-of-intelligence-2026-12-22/shape-of-intelligence-intellect4-1080p30.mp4">
    <img src="assets/intellect4/pi5/shape-of-intelligence.webp" width="100%" alt="Full 6-act 3D Manim film (2 min 46.3 s) mapping all 11,008 INTELLECT-4 experts, the 14 Cree, Dakota and Manim calibration unlocks, the Pi 5 Sinkhorn routes, and the exact Layer-42 loss and logit-margin slopes at the 391 multiplication token and the 6EQUJ5 Wow! U versus 6 decision ridge.">
  </a>
</p>

*The Shape of Intelligence (`2 min 46.3 s` `measured`, all 6 acts playing inline; click for full `1080p30` MP4). Built from the real packed `INTELLECT-4` tensors (`67.91 GB` `measured`), Acts 1–4 map all `11,008` routed experts, the final `14` calibration unlocks (1865 Cree, 1890 Dakota, Manim), the `3.58%` (`measured`) Pi 5 RAM cache, and `1.56`-bit `IQ1_S` singular spikes. Acts 5–6 (`1:52`–`2:46`) differentiate all `176,160,768` (`measured`) active Layer-42 FFN parameters across `1,681` (`measured`) GPU perturbations at the exact tokens where the model decided `17 × 23 → 391` (position `177`, Pearson `r = 0.99995` `measured` vs `llama.cpp`) and `6EQUJ5 Wow!` peak `U` versus `6` (`r = 0.99996` `measured`, where `L42:Expert 178` carries `76.2%` `measured` of `||grad||²` across the `Δ = 0` fault line). [Watch 1080p30 master MP4 (28.39 MB)](https://github.com/HarleyCoops/Substrate/releases/download/shape-of-intelligence-2026-12-22/shape-of-intelligence-intellect4-1080p30.mp4) · [720p30 MP4 (12.77 MB)](https://github.com/HarleyCoops/Substrate/releases/download/shape-of-intelligence-2026-12-22/shape-of-intelligence-intellect4-720p30.mp4) · [Scene & H200 extraction code](https://github.com/HarleyCoops/Math-To-Manim/pull/131)*

[Elevator pitch](#elevator-pitch) · [How it fits](#how-it-fits) · [Calibration](#from-a-cree-dictionary-to-11008-experts) · [Runbook](08-intellect4-pi5/agent/RUNBOOK.md) · [Full research notes](INTELLECT4-NOTES.md)

## Elevator pitch

Substrate combines a from-scratch, freestanding, zero-`libc` ARMv8.2-A assembly inference engine (about 10,000 lines of `.S` that compile to a 159 KiB static ELF), a custom NVMe-oriented weight container (`SUBI4ST`), a converter/packer/verifier pipeline, and an offline Python agent harness. We built it to run **Prime Intellect's INTELLECT-4** on a **16 GB Raspberry Pi 5 + 1 TB NVMe SSD**. The model uses the `DeepSeek-V4-Flash` architecture with 284.33B total parameters and 13.80B active per token. Each of its 43 layers selects six of 256 routed experts (top-6).

We watch which experts activate as real users do their work. The Pi’s tight memory budget makes it an ideal place to see what “lights up” in the model’s wiring. Those activation patterns are our training signal for deciding which experts to keep in RAM and which to fetch next from NVMe. They may also show us where to edit the model directly without retraining it.

## The first 22 minutes and 53 seconds

[![Pi terminal showing the local multiplication call, the answer 391 and the follow-up naming 17 and 23](assets/intellect4/pi5/recall.png)](assets/intellect4/pi5/recall.png)

*The actual Pi terminal, 20 December 2026. [Open the full-size capture](assets/intellect4/pi5/recall.png) · [Read the transcript](08-intellect4-pi5/pi/results/2026-12-20-multiply/exchange.jsonl) · [Check the three assertions](08-intellect4-pi5/pi/results/2026-12-20-multiply/checks.json)*

> **User**　use multiply for 17 times 23<br>
> **INTELLECT-4**　17 × 23 = **391**<br>
> **User**　What were the two original inputs?<br>
> **INTELLECT-4**　The two original inputs were **17** and **23**.

The multiplication took **1.45 milliseconds**. Getting the Pi to ask for it took **13 minutes and 10 seconds**.

We gave the model one Python function and explicitly asked it to use it. With guided completions disabled, the model generated the function name and arguments. Python did the arithmetic. The model read the result, composed its answer and recalled both numbers on the next turn without another tool call.

| Time on the Pi | What happened |
|---:|---|
| 8 min 56 s | Read the prompt, instructions and tool definition |
| 4 min 14 s | Generated a request for `multiply` with `{"a": 17, "b": 23}` |
| 1.45 ms | Executed the function locally |
| 4 min 43 s | Read the result and answered |
| 5 min 00 s | Read the follow-up and recalled both inputs |

[All three checks passed](08-intellect4-pi5/pi/results/2026-12-20-multiply/checks.json). This establishes local tool use and short-term recall in one session. The [phase timings](08-intellect4-pi5/pi/results/2026-12-20-multiply/phases.jsonl) also show the practical limitation. Even a brief exchange takes minutes.

## Six characters and one word

> 6EQUJ5 Wow!

That was the entire user message. We sent it at **23:37:29 UTC on 20 December 2026**. Unlike the multiplication test, we gave the model eight tools and left the choice to it. At **01:19:56 UTC on 21 December**, it asked to search the web:

> Wow! signal 6EQUJ5 Big Ear telescope August 15 1977 Jerry Ehman

**The model named the telescope, date and observer before receiving a search result.** The relay returned three results at 01:20:38 UTC, 42 seconds later. The Pi received titles, URLs and snippets. The [public log](08-intellect4-pi5/pi/results/2026-12-20-wow/exchange.jsonl#L3-L6) lists only the URLs for each result.

At **02:13:53 UTC**, the model searched again, this time for the frequency, hydrogen line, duration and sky position. The relay responded in 12 seconds. After reading those results, the model requested a third search about a possible hydrogen-cloud explanation.

**Run 1 ended at 03:26:18 UTC without a visible answer.** The harness allowed [two rounds of tool calls](https://github.com/HarleyCoops/Substrate/blob/a2eaa8a539444447871126ed3dedfe2d46469e57/08-intellect4-pi5/agent/prime_pi5.py#L554-L590), so it stopped before sending the third request to the relay.

[Run 1 transcript](08-intellect4-pi5/pi/results/2026-12-20-wow/exchange.jsonl) · [Timings](08-intellect4-pi5/pi/results/2026-12-20-wow/phases.jsonl) · [Run 1 checks](08-intellect4-pi5/pi/results/2026-12-20-wow/checks.json) · [What the signal means](INTELLECT4-NOTES.md#six-characters-and-one-word)

### The answer came on the third run

[![Raspberry Pi 5 terminal showing INTELLECT-4’s opening answer to 6EQUJ5 Wow! and the experts selected in layers 39–42](assets/intellect4/pi5/wow-live.png)](assets/intellect4/pi5/wow-live.png)

*Raspberry Pi 5 · 21 December 2026, 15:46:23 UTC.* The Pi was still writing at position 4,262. [Full-size capture](assets/intellect4/pi5/wow-live.png) · [All 43 routing rows](08-intellect4-pi5/pi/results/2026-12-21-wow/position-4262.csv)

For [both follow-ups](08-intellect4-pi5/pi/results/2026-12-21-wow/overnight.json), we started a fresh engine and replayed the same 1,916 input tokens. They included the first two search replies and a reply we obtained separately for the third request. Neither run restored the earlier attention state.

| 21 December 2026 (UTC) | What happened on the Pi |
|---|---|
| 03:28:45–09:02:29 | Run 2 reached its 1,536-token generation limit without producing visible text. |
| 09:03:33 | We started run 3 with sampling and visible output streaming enabled. |
| 12:02:32–12:03:02 | The model asked about Robert Gray and sky coordinates. The relay returned the results 30 seconds later. |
| By 15:44 | We could read the opening words in `visible.txt`. This is an observation time, not an exact first-token timestamp. |
| 15:46:23 | We captured the [opening paragraph and live routing data](assets/intellect4/pi5/wow-live.png) at position 4,262. The Pi was still writing. |
| 15:56:28 | The trace had reached 4,360 complete positions (1,124,880 expert selections). The answer now discussed the hydrogen line. |
| By 16:03:41 | The answer described the six measurements, their spacing and the rise and fall in signal intensity. |
| **16:37:00** | **Run 3 finished after 7 h 33 min 27 s.** The engine reported `stop`. The streamed text matched the final reply byte for byte. |

[Read the unedited reply](08-intellect4-pi5/pi/results/2026-12-21-wow/visible.txt) · [Completion checks](08-intellect4-pi5/pi/results/2026-12-21-wow/checks.json) · [Phase timings](08-intellect4-pi5/pi/results/2026-12-21-wow/phases.jsonl)

The opening paragraph in the screenshot reads:

> **6EQUJ5 — the Wow! signal.** That's the famous "Wow!" from SETI history — Jerry Ehman circled the intensity code **6EQUJ5** on the Big Ear computer printout and scrawled "Wow!" beside it.

Later in the same stream, the model described what the six characters measured:

> **Duration:** \~**72 seconds** — six data points spaced \~12 seconds apart (hence 6 × 12 = 72), showing a rise-and-fall intensity profile matching the telescope's beam pattern as Earth rotated.

**Where the answer went wrong.** The model described the rise and fall, then said the signal peaked at `6`. [Jerry Ehman’s original decoding](https://bigear.org/6equj5.htm) gives the sequence `6 → 14 → 26 → 30 → 19 → 5`. The peak was **`U`**, the fourth sample. We preserved the error in the transcript. The [run checks](INTELLECT4-NOTES.md#overnight-follow-up) establish that the Pi completed the exchange and recorded it faithfully. They do not grade the astronomy.

**Reading the trace.** The last row in the screenshot shows layer 42 selecting experts `140`, `227`, `153`, `63`, `194` and `144`. Open the [43 rows from the 4,262nd processed position](08-intellect4-pi5/pi/results/2026-12-21-wow/position-4262.csv) to check all 258 selections. The first column is the layer and the last six are expert IDs. The trace tells us which weights the engine selected at that step. It cannot tell us which expert, if any, supplied the name “Jerry Ehman.”

### From the printout to the experts

On the [Big Ear printout](assets/intellect4/pi5/Wow_signal.jpg), each character records a separate 12-second interval. On the Pi, the tokenizer grouped the six characters into **four tokens**: `6` · `EQU` · `J` · `5`. The space and `Wow` formed the next token, and `!` was the last. We can follow `J` on its own, but we cannot separate the routing for `E`, `Q` and `U` in this run.

In the [first run](08-intellect4-pi5/pi/results/2026-12-20-wow/search.json#L20-L63), the instructions and tool definitions came first. Our text occupied positions 577–582 of the 586-token input, followed by three closing tokens. The Pi logged six expert IDs per layer at each position. The table shows one layer in detail. The last column counts layer–expert pairs appearing for the first time in the run across all 43 layers.

| Input position | Token | Expert IDs at layer 17, in trace order | New layer–expert pairs |
|---:|:---|:---|---:|
| 577 | `6` | `248, 231, 198, 69, 110, 108` | 5 |
| 578 | `EQU` | `33, 248, 144, 145, 63, 195` | 13 |
| 579 | `J` | `63, 249, 33, 145, 152, 182` | 16 |
| 580 | `5` | `63, 248, 33, 78, 253, 145` | 11 |
| 581 | `␠Wow` | `248, 82, 145, 108, 33, 61` | 14 |
| 582 | `!` | `253, 214, 145, 63, 77, 82` | 19 |

`␠` marks the space. Follow expert `33` down the table: layer 17 skipped it for `6`, selected it for `EQU`, `J`, `5` and `␠Wow`, then skipped it for `!`. We can see when the model used those weights. We can’t tell from this trace whether they helped it recognize the signal.

[![Each column shows six selections per layer for one user token. In order, 5, 13, 16, 11, 14 and 19 experts appeared for the first time in this session.](08-intellect4-pi5/pi/results/2026-12-20-wow/six-tokens.png)](08-intellect4-pi5/pi/results/2026-12-20-wow/six-tokens.png)

Those six tokens produced **1,548 selections across 974 distinct layer–expert pairs**. In gold are the 78 pairs that first appeared while the Pi processed the user’s text. Nineteen first appeared on the exclamation mark. By then the model had already read the whole phrase. To isolate the effect of punctuation, we would need another run with only the punctuation changed.

[Six-token trace](08-intellect4-pi5/pi/results/2026-12-20-wow/user-routes.csv) · [Expert IDs seen before the user text](08-intellect4-pi5/pi/results/2026-12-20-wow/prior-pairs.json) · [Rebuild the figure](08-intellect4-pi5/pi/results/2026-12-20-wow/plot.py)

## How it fits

A model’s weights are the numbers it learned during training. The original BF16 export occupied **568.84 GB**. Quantization brought that down to **67.89 GB**, averaging **1.91 bits per weight**. Our [storage format](08-intellect4-pi5/store/FORMAT.md) packs them into a 67.91 GB file on NVMe. That’s still more than four times the Pi’s RAM.

The key is that each layer has 256 groups of weights called *experts*. For each token, the router picks six at each layer. The Pi keeps shared weights in RAM and fetches missing experts from the drive.

```math
43 \times 256 = 11{,}008 \quad\text{experts available}
```

```math
43 \times 6 = 258 \quad\text{selections per position}
```

<p align="center">
  <img src="https://mermaid.ink/svg/pako:eNqd0ktvwjAMAOC_YoVrmVpaWuAwiYfEZezQTrusO4TUgYj0oTQVIOC_z5QyxnU3y_Hn2FFOTJQZsgkwqcu92HJj4WOWFgCLr5S9f64Q0sZ11xGE0cvYg-UMKi52mEFOTqfsG_r91_NbyTOoSdPBHtVma-szJNQhecqBKiCerki1N7Q0RqK5qmtVbAAPFZqrnZMdwFLNuhQILrbYweQKIb62R43CQq0OdwrcAlItaH5E04G4BfNrOG_DKdmptGgg8G-VtQMVTaqom90iFHigoNxh0bWo7VEjjSyV1pOeFw2Gw8ARpS7NpCeldGprqHrS89ejgQwfIumEEHItvbvw_AAD_otcGYUhPtD8P2jaIYnSF9EdRSN_6D7Gy8ZR5P4ZL-4QShnSFvebbus978QcYDmanKuM_suJ0TPl7c_JUPJGW3ahAt7YMjkWgvLWNEiZpsq4xYXiG8PzLn35AZiKyYk?bgColor=white" width="450" alt="The Pi loads shared weights and reads missing expert blocks from the 67.91 GB NVMe store into a 2 GiB cache.">
</p>

<details>
<summary>View the diagram with GitHub’s built-in renderer</summary>

```mermaid
flowchart TB
  D["NVMe · 67.91 GB packed model"] -->|Load shared weights| S["Shared weights in RAM"]
  D -->|Read missing experts| C["2 GiB expert cache"]
  S --> R["Select six experts at each layer"]
  R --> C
  C --> A["After 43 layers, predict the next token"]
  style D fill:#172554,color:#fff,stroke:#3b82f6
  style S fill:#ccfbf1,color:#134e4a,stroke:#0f766e
  style C fill:#ccfbf1,color:#134e4a,stroke:#0f766e
  style A fill:#fef3c7,color:#78350f,stroke:#d97706
  style R fill:#eff6ff,color:#172554,stroke:#3b82f6
```

</details>

## What lit up on the Pi?

The engine processed **258 positions** across the two turns. Each position involved 258 expert selections, for **66,564 selections** in total. The chart below covers the first 149 positions, up to the tool call.

<p align="center">
  <a href="assets/intellect4/pi5/first-call.png"><img src="assets/intellect4/pi5/first-call.png" width="640" alt="Timing and expert use across all 43 layers for the 149 positions before the first tool call."></a>
</p>

In layer 27, expert 172 appeared at **138 of 149 positions**. Across the model, 1,739 experts appeared only once. That uneven demand is why we care about the order in which weights enter and leave memory.

The 2 GiB cache served **15,159 of 38,442 selections (39.43%)** before the call. This run used F32 attention state and ordinary `pread` reads, with adaptive preloading off. The [route trace](08-intellect4-pi5/pi/results/2026-12-20-multiply/to-tool.csv) and [timings](08-intellect4-pi5/pi/results/2026-12-20-multiply/to-tool.jsonl) give us a baseline for measuring whether preloading saves time without changing the answer.

## From a Cree dictionary to 11,008 experts

Before compressing the weights, we measured how the model used them. After six calibration passes, 14 experts still lacked usable samples. An 1865 Cree dictionary supplied four of the missing observations.

| Inputs added in sequence | Newly covered | Still missing |
|---|---:|---:|
| [Initial six passes](08-intellect4-pi5/calibration/2026-12-20/baseline.json) | 10,994 | 14 |
| [Watkins Cree dictionary Q&A, 1865](08-intellect4-pi5/calibration/2026-12-20/cree.json) | 4 | 10 |
| [Riggs Dakota lexicon, 1890](08-intellect4-pi5/calibration/2026-12-20/dakota.json) | 1 | 9 |
| [Manim script about edge coloring](08-intellect4-pi5/calibration/2026-12-20/manim.json) | 1 | 8 |
| [Diversified corpus including Chinese](08-intellect4-pi5/calibration/2026-12-20/first-complete/coverage.json) | 8 | **0** |

Cree and Dakota each supplied one of the last two missing experts in layer 41. By the end, **all 11,008 experts** had usable samples for all three projections. Some had only one sample. These were the inputs that closed the gaps in this run. Other texts could reach the same experts. Coverage alone establishes neither language specialization nor quantization quality. [Datasets and calibration details](INTELLECT4-NOTES.md#which-experts-did-the-probes-reach)

## What would it mean to own your intelligence?

Imagine an accountant tracing a single invoice from the first line of text to a disputed fee. If the same experts repeatedly appear during contract review, the machine could fetch them before the next invoice reaches that step. The test is straightforward. Does the same answer arrive sooner?

Now suppose the model misses a duplicate charge. Faster loading won’t correct that decision. [FailureIsAllYouNeed](https://github.com/HarleyCoops/FailureIsAllYouNeed) studies how to replay a failure and test a proposed change to the weights. [KimiBrainSurgery](https://github.com/HarleyCoops/KimiBrainSurgery) studies how to limit the damage an edit can do to other decisions. Both tested small game-playing networks. Applying those methods to INTELLECT-4 remains an open question.

Our goal is for people and organizations to own their task histories and the improvements learned from them. An accountant could keep a correction for one client, test it on later invoices and remove it without changing the base model. Each saved change should carry the evidence for keeping it, the cases where it failed and a way to roll it back.

**What would count as lasting learning?** Start a new session without the original conversation. Test whether the error returns after other tasks, whether the correction transfers to unfamiliar examples and whether it breaks previously correct answers. [Outpost’s proposed reinforcement learning environment](https://github.com/HarleyCoops/Substrate-Outpost#how-this-could-become-an-rl-environment) would make those tests repeatable. Today, saving a trace leaves the model’s weights unchanged.

[**Can overnight GPU traces make the next Pi tool call faster?**](08-intellect4-pi5/agent/GPU-TRACE-EXPERIMENT.md) **Tested ([Dec 26 cache-slab wall](#dec-26--the-16-gb-cache-slab-wall-on-the-pi)).** Replaying all `12` held-out Pi tasks (`2,806,782` selections, verified to `0` blocks and `0` bytes against hardware) falsified offline GPU-trace steering (`Condition D`) at `2 GiB` (`Condition B` saved `-4.15%`, while pre-prefill lookahead wasted `+91.4 GiB` `measured`), and hardware slab scaling uncovered the `7.48 GiB` shared-weight page-cache wall on the `16 GB` Pi 5.

[**When the same expert returns, what changes?**](08-intellect4-pi5/agent/EXPERT-CONTRIBUTION.md) **Tested ([Dec 26 causal anatomy](#dec-26--causal-anatomy-of-a-284b-router)).** We executed the full norm-matched ablation protocol across `2,400` single-brick, `200` whole-layer, and `49` layer-band interventions (`0.000e+00` unity audit `measured`), isolating `6` individual `~5 MiB` bricks that flip Dakota `manipi` to singular `mani` at derivation time (`0 / 6` norm-matched control flips `measured`).

## Dec 22 · Layer-major prefill

The first full 43-layer comparison used the same 103-token multiplication prompt, quantized store and engine build across 11 trials. Batch sizes 1, 16, 32 and 64 ran in both forward and reverse order. Three additional batch-64 runs compared 2 GiB and 4 GiB caches and `pread` with `io_uring`.

| Batch size | Mean prefill | Expert-cache hit rate | Mean physical NVMe reads |
|---:|---:|---:|---:|
| 1 | 508.91 s | 41.7% | 95.61 GiB |
| 16 | 438.21 s | 54.9% | 68.30 GiB |
| 32 | 400.99 s | 65.2% | 52.04 GiB |
| 64 | 373.79 s | 72.9% | 39.99 GiB |

Batch 64 reduced prefill time by **26.6%** and physical NVMe reads by **58.2%** against batch 1 on this prompt. All 11 full-model trials produced the same next-token ID and byte-identical dumped logits, expert routes and KV snapshots. This is a single fixed prompt, so the timing and cache gains need confirmation on longer prompts and varied tasks. Increasing the cache from 2 GiB to 4 GiB did not improve this case.

[All trial records](08-intellect4-pi5/pi/results/2026-12-22-prefill/trials.jsonl) · [Summary and reference hashes](08-intellect4-pi5/pi/results/2026-12-22-prefill/summary.json) · [Batching runbook](08-intellect4-pi5/pi/RUNBOOK.md#compare-prompt-batching-on-the-cpu)

## Dec 23 · Twelve held-out tasks on the Pi

We asked INTELLECT-4 to solve a numerical problem, then to recall the original inputs. We ran three synthetic cases per workload. **10 of 12 (83.3%)** passed every check. The Pi finished at **13:13:11 UTC on 23 December 2026**. The 12 task times add up to **15 h 14 min 45 s**, including both failures.

| Workload | Passed | Positions | Wall time (h:mm:ss) | Expert cache hits | NVMe reads |
|---|---:|---:|---:|---:|---:|
| Invoices | 2/3 | 3,960 | 5:34:13 | 40.33% | 3.435 TiB |
| Inventory | 3/3 | 2,626 | 3:33:32 | 49.05% | 1.928 TiB |
| Unit conversion | 3/3 | 2,024 | 2:41:08 | 50.51% | 1.445 TiB |
| Direct arithmetic (no tools) | 2/3 | 2,269 | 3:25:52 | 35.44% | 2.131 TiB |
| **Total** | **10/12** | **10,879** | **15:14:45** | **43.31%** | **8.939 TiB** |

The first invoice hit the 768-token limit before the model produced a visible answer, so the harness skipped its follow-up. On one arithmetic task the first reply contained the expected number, but the follow-up failed the recall check. Overall, **11/12** passed the numerical answer check, **10/12** passed recall, **11/12** followed the tool rules and **11/12** finished without a harness error.

The router selected six experts at each of 43 layers. Across 10,879 positions that made **2,806,782 selections**. The 2 GiB cache served 1,215,634 of them from RAM. The engine requested **7.872 TiB** of expert blocks. Linux recorded **8.939 TiB** of reads across the entire NVMe device during the task windows, including any other disk activity.

This is [Condition A](08-intellect4-pi5/agent/GPU-TRACE-EXPERIMENT.md#4-train-the-harness-and-test-transfer), the reference run without adaptive cache steering. It measures what these 12 tasks cost on the Pi. It doesn’t establish a speedup from a learned loading policy.

<details>
<summary>Run settings, scoring and the 12 measurement records (CSV)</summary>

**Task split.** We [split the templates by family](08-intellect4-pi5/agent/GPU-TRACE-EXPERIMENT.md#3-collect-eight-hours-of-labeled-tasks) with seed 43. The Pi took one case from each of 12 families held out of GPU trace collection. At 21:26 UTC on 22 December, the Prime Intellect log contained 432 sessions (328 training, 104 validation), all from the other 48 families. That was an interim count, not a final GPU result. The split and test file hashes matched on both machines.

**Setup.** Each task started with a fresh engine, 2 GiB expert cache (394 slots) and F32 attention state. We used `pread`, prefill batches of up to 64, a 4,096-token context and a 768-token generation limit. An earlier batch-1 attempt with a 512-token limit covered two of the same tasks. We restarted from the first task and excluded both earlier records. The table covers full sessions, unlike the single-prompt prefill comparison above.

**Scoring.** The last four CSV columns are pass flags (1 = pass). The first reply had to contain the expected number and the follow-up had to contain all requested numbers. These checks don’t grade the whole explanation. Tool tasks required at least one call and no failed calls. The harness disabled tools for direct arithmetic. A task passed only if all three checks passed and the harness recorded no error.

**Counters.** We verified all 12 route-file SHA-256 hashes and checked the layer order and six distinct expert IDs in each of 467,797 rows. Cache hit rates divide total hits by total selections for each workload. Dividing total wall time by positions gives 5.045 s per position, including prompt processing, generation and tool time. This is not a decode speed.

```csv
workload,positions,wall_s,cache_hits,engine_bytes,nvme_bytes,answer,recall,tools,no_error
invoice,1052,5378.9900,101201,925882449920,1055715745792,0,0,0,0
inventory,950,4439.0968,118334,689542135808,774140542976,1,1,1,1
unit_conversion,658,3004.0045,85795,456748367872,513893531648,1,1,1,1
direct_control,943,4844.9039,87433,847804039168,961144758272,1,0,1,1
invoice,1990,10252.2437,204831,1678566162432,1911914467328,1,1,1,1
inventory,759,3565.7613,93416,557036208128,631762411520,1,1,1,1
unit_conversion,766,3594.9797,94338,561844715520,637692063744,1,1,1,1
direct_control,423,2101.6868,42625,361774907392,413060374528,1,1,1,1
invoice,918,4421.5480,105996,711746125824,809680650240,1,1,1,1
inventory,917,4806.9828,120601,630899015680,713602084864,1,1,1,1
unit_conversion,600,3069.3860,83646,387041329152,437462827008,1,1,1,1
direct_control,903,5405.2398,77418,846144995328,968955080704,1,1,1,1
```

Source: `condition_a_results.jsonl` and `condition_a_summary.json` on the Pi. The CSV omits prompts, answers, tool arguments and raw traces.

| SHA-256 | Digest |
|---|---|
| Engine binary | `9746a37fce49334e8b7fb275aa4de0e0ca52d88d6b29762155f624f66c0bd774` |
| Family split | `6cd10c69cc657a730b471f20cebdece5123a3609c11b295e5f25e7ee982b9cbb` |
| Original results JSONL | `6a148d0c79af08ab138f54c21495fe787b72cca62d66a25794931c23944d0473` |

</details>

## Dec 23 · Two openings to one poem

We gave INTELLECT-4 the first line of Li Bai’s 《静夜思》 (*Quiet Night Thoughts*) in two [documented versions](08-intellect4-pi5/pi/results/2026-12-23-jingyesi/#why-this-poem). We supplied no title, author, chat instructions, examples or tools. The Pi chose the highest-scoring next token each time, up to 16 tokens per run.

| What we typed | What the Pi added, in order |
|---|---|
| Schoolbook: `床前明月光，` | 疑是地上霜。举头望明月，低头思故乡。<br><br>——李白 |
| Earlier reading: `床前看月光，` | 疑是地上霜。举头看明月，望月下白霜。 |

Both continued with `疑是地上霜。` (“I thought it was frost on the ground”). The schoolbook run finished with the speaker thinking of home. The other run returned to frost. Its last two lines match neither reference. The earlier text actually reads `举头望山月，低头思故乡。`

**The same comma, different experts.** Replacing `明` with `看` changed how the tokenizer grouped the next three characters: `明月` + `光` became `看` + `月光`. Both prompts then reached the same comma, token `303`, at position 5. The three token-lookup layers matched exactly. Across the 40 learned layers, the two runs shared **138 of 240 selections (57.5%)**. Every learned layer changed at least one expert. Even so, the next **seven generated tokens** matched, through `疑是地上霜。举头`. Only then did the predictions split: `望` versus `看`.

![Shared expert counts across 40 learned layers. At the comma the runs share 138 of 240 selections, including just one of six at layer 37.](08-intellect4-pi5/pi/results/2026-12-23-jingyesi/overlap.png)

The two processes ran from **17:45:08 to 17:54:29 UTC** on 23 December 2026. They took about **9 min 20 s** together because the prompts and continuations were short: 42 positions in total, compared with 4,784 in the successful Wow! replay. All 43 layers ran at every position. We recorded **1,806 routing rows and 10,836 selections**. A selection counts even when the expert was already in RAM. It does not tell us which expert caused a word choice.

[Exact inputs, outputs, timings and source texts](08-intellect4-pi5/pi/results/2026-12-23-jingyesi/) · [Schoolbook trace](08-intellect4-pi5/pi/results/2026-12-23-jingyesi/textbook/routes.csv) · [Earlier-opening trace](08-intellect4-pi5/pi/results/2026-12-23-jingyesi/earlier/routes.csv) · [Replay in a terminal](08-intellect4-pi5/pi/results/2026-12-23-jingyesi/#replay-the-recording)

**Next experiment, not yet run:** Can the Pi spot its own unsupported ending when both versions sit [32 lines apart in a packet of 37 excerpts](08-intellect4-pi5/agent/examples/moonlight/)? The new `--reading-packet` option replaces the general tools with two read-only tools: `find_lines` and `read_lines`. The comparison run gets the same text without tools.

## Dec 24 · Native tool calling on the Pi

The Pi had the answer **21 min 53 s** into the run. INTELLECT-4 first wrote it in the reply at **33 min 29 s**. We could tell the two events apart because we recorded the tool result separately from the text streaming to the terminal.

> **Question:** I have 17 boxes with 23 parts in each box. Use multiply to calculate the total. Explain how you got the answer.
>
> **ARM64 tool result:** `{"ok":true,"result":391}`
>
> **INTELLECT-4, first sentence:** The total is **391 parts**.

[Read the full reply](08-intellect4-pi5/pi/results/2026-12-24-native-multiply/visible.txt) · [Check the timeline and routing counts](08-intellect4-pi5/pi/results/2026-12-24-native-multiply/summary.json)

### What replaced the agent framework?

In the [first multiplication run](#the-first-22-minutes-and-53-seconds), Python did the arithmetic. This time a small C++ bridge talked directly to the unchanged [ARM64 engine](08-intellect4-pi5/engine/main.S) over two Linux pipes. We kept INTELLECT-4’s tool format and gave it one tool definition, `multiply`.

1. **Request.** The model generated the tool name and both arguments. The bridge waited for the end of the turn, then checked the complete request against the two numbers we had authorized in advance.
2. **Execution.** The bridge called an assembly routine. The Pi executed `mul x4, x1, x2` and stored the product. The model never supplied executable code.
3. **Reply.** The bridge sent 20 tokens back to the same engine, including the turn boundary and the tool result. The engine kept its attention state (KV cache). The model then wrote the explanation, including its own check: `340 + 51 = 391`.

Python prepared the prompt, launched the processes, displayed the stream and verified the recording. We used the [renderer adapter](08-intellect4-pi5/agent/renderer_bridge.py) to check the request and the exact result tokens against INTELLECT-4’s message format. The saved reply matched the live text.

| Elapsed from launch (mm:ss) | What we observed |
|---:|---|
| 11:08 | First generated token after the 121-token input |
| 21:53 | The bridge accepted the request and returned `391` |
| 32:53 | The model’s reply started streaming on screen |
| 33:29 | `391` appeared in the model’s own sentence |
| 57:59 | The full reply was complete and the engine had exited |

Both turns ended naturally. The model generated **73 tokens before the call and 232 after it**. Across 444 positions the Pi recorded 19,092 layer rows and **114,552 expert selections**. We did not time the multiplication instruction separately.

**Why we let the model finish.** In six earlier trials we gave the model no tool definition and allowed just one token to choose an operation. All six produced a space (token `223`). The bridge rejected every one and executed nothing. In the successful run, `GEN 1` meant *stream one token at a time*. The bridge fed each token back until the model ended its turn.

This run shows that a native bridge can handle a complete tool call without a general-purpose agent. We explicitly requested multiplication and allowed only that operation. The run doesn’t tell us how reliably the model would choose among several tools.

## Dec 25 · The sixth expert

We replayed the start of [one of 45 Dakota translation trials](https://github.com/HarleyCoops/Dakota1890/blob/b230c1f0da72f1641f5c043fb4973c4c36833737/docs/experiments/dakota-single-04/README.md) (`01-C1-t04`, *wakpa ćaġa*). At position 16, layer 16, before the sentence itself, the H200 selected expert **100** in sixth place. Expert **30** came seventh. The Pi kept five of the same experts and gave the last seat to **179**, ranked eighth on the instrumented H200.

[![Two expert score surfaces meet along a white curve. The highlighted point is the sixth-place tie.](08-intellect4-pi5/pi/results/2026-12-25-router-boundaries/crossing.jpg)](https://github.com/HarleyCoops/Math-To-Manim/blob/main/docs/showcase/assets/the-sixth-expert.mp4)

**[Watch the 3D film](https://github.com/HarleyCoops/Math-To-Manim/blob/main/docs/showcase/assets/the-sixth-expert.mp4)** · [Read the experiment](08-intellect4-pi5/pi/results/2026-12-25-router-boundaries/) · [Inspect all 4,920 decisions](08-intellect4-pi5/pi/results/2026-12-25-router-boundaries/geometry.csv) · [Six Math-To-Manim stages and source](https://github.com/HarleyCoops/Math-To-Manim/tree/main/docs/showcase/the-sixth-expert)

The score gap favored 30. The gradient told a different story. Moving along each challenger’s own steepest direction, 179 reached a tie after **0.08364** input units and 30 after **0.09786**. On the straight line between the measured inputs, 179 tied 100 at **38.8%** of the way across. Five other experts scored higher. The endpoints were measured and the path between them was interpolated.

We compared **123 shared token positions × 40 learned layers**. The instrumented H200 and Pi chose different sets on **1,139 of 4,920** decisions. Comparing all **7,380,000** incumbent–challenger pairs put the nearest challenger below seventh **252 times**. Dividing the sixth/seventh score gap by the length of its gradient improved the ranking of changed sets from **0.7364 to 0.7582 AUC**. Searching every pair raised it to **0.7583**.

The second Pi capture supplied both inputs for 117 complete positions. Using those inputs, a first-order reconstruction recovered **4,642 of 4,680** Pi sets. That is a retrospective check on one prefix. Two builds on the **same H200** differed on **876** decisions, so we cannot isolate a hardware effect.

The gradients here measure how easily the router can change its choice. Whether a change helps the model recover a documented Dakota form is a separate question.

## Dec 26 · Causal anatomy of a 284B router

We moved from observational routing traces to **direct single-expert causal interventions** on the exact `67.89 GB` `IQ1_S / Q8` `INTELLECT-4` weights (`284.33B` total, `13.80B` active, `intellect-4-i4-iq1s-q8.gguf`) running on `1x NVIDIA H200` with a custom `llama.cpp` causal graph hook and zero-copy hybrid KV + CSA/LID checkpoint cloning (`llama_memory_seq_cp(0 -> 1)`). Zero-perturbation unity passed to **`0.000e+00` max absolute logit difference and `0 / 40` routing flips** (`measured`).

[Full causal report](08-intellect4-pi5/pi/results/2026-12-26-causal-interventions/) · [Complete verified summary](08-intellect4-pi5/pi/results/2026-12-26-causal-interventions/summary.json) · [Causal daemon & graph hook](08-intellect4-pi5/pi/results/2026-12-26-causal-interventions/patch_llama_causal.py) · [Six-stage 3D film plan & Manim source](08-intellect4-pi5/pi/results/2026-12-26-causal-interventions/film/SIX_STAGE_PLAN.md) · [1080p30 render manifest](08-intellect4-pi5/pi/results/2026-12-26-causal-interventions/film/manifest.json)

![12-frame 1080p30 contact sheet of Causal Anatomy of a 284B Router across all six Math-To-Manim 3D acts](08-intellect4-pi5/pi/results/2026-12-26-causal-interventions/film/causal-anatomy-contact-sheet.jpg)

### 1. Does the sixth expert fork generation?

At `01-C1-t04`, prompt position `16` (`0`-indexed `15`), Layer `16`, baseline routes reproduced `[205, 190, 37, 2, 15, 100]` verbatim (`Expert 100` in slot `5`, effective norm `||c_5|| = 3.224` `measured`; exact same-layer norm-matched control `Expert 15` in slot `4`, `||c_4|| = 2.833` `measured`).

| Intervention at ONE prompt position (`pos 15`, `L16`) | Same-pos `L17..42` flips | Same-pos `KL (nats)` | `pos 16..122` KV route flips | `pos 16..122` argmax flips | Free-running `64`-tok rollout (`pos 92..155`) |
|---|---:|---:|---:|---:|---|
| `swap(100 -> 179)` (Rank 8, observed Pi/GPU swap) | `15 / 26` (`measured`) | `0.08597` (`measured`) | `352` (`3.29 / pos`) (`measured`) | `9 / 107` (`measured`) | `0 / 64` diverged (`measured`) |
| `swap(100 -> 30)` (Rank 7 runner-up) | `14 / 26` (`measured`) | `0.05147` (`measured`) | `340` (`3.18 / pos`) (`measured`) | `5 / 107` (`measured`) | **Fork at step `39` (`24 / 64` differ)** (`measured`) |
| `suppress(100, 0.0x)` (zero 6th expert) | `15 / 26` (`measured`) | `0.09570` (`measured`) | `320` (`2.99 / pos`) (`measured`) | `8 / 107` (`measured`) | **Fork at step `39` (`24 / 64` differ)** (`measured`) |
| `suppress(E15, 0.0x)` (norm-matched control) | `6 / 26` (`measured`) | `0.04994` (`measured`) | `312` (`2.92 / pos`) (`measured`) | `5 / 107` (`measured`) | `0 / 64` diverged (`measured`) |
| `suppress(E205, 0.0x)` (Rank-1 expert) | `14 / 26` (`measured`) | `0.06248` (`measured`) | `288` (`2.69 / pos`) (`measured`) | `4 / 107` (`measured`) | **Fork at step `39` (`24 / 64` differ)** (`measured`) |

Perturbing the **sixth-place** expert `E100` produced a larger same-position routing cascade (`15 / 26` layers) and higher logit KL (`0.08597–0.09570 nats`) than zeroing Rank-1 `E205` (`0.06248 nats`) and nearly `2x` its norm-matched control `E15` (`6 / 26` layers, `0.04994 nats` `measured`). In free-running greedy generation `76` tokens later, challenger identity decided the outcome: `100 -> 179` was absorbed across all `64` generated tokens (`0 / 64` differ), whereas `100 -> 30` and zeroing `E100` forked the live output at step `39` (`24 / 64` tokens diverged — matching Rank-1 `E205` while norm-matched `E15` stayed `0 / 64` `measured`). Across all `40` real hair-trigger decisions swept from `geometry.csv`, **`5 / 40` (`12.5%`) single-expert boundary swaps immediately flipped the next-token argmax** (`measured`).

### 2. Dakota `-pi` animacy: CoT double dissociation and opponent-process circuit

Across `2,400` single-brick ablations, `200` whole-layer ablations, and `49` multi-layer band ablations on Dakota `run-03 / B-notes` and a matched zero-CoT direct-answer probe, we found a sharp **double dissociation** between derivation time and post-Chain-of-Thought emission:

```mermaid
flowchart LR
  Ctx["Dakota B-notes Context"]
  subgraph Live["Live Derivation (1st CoT pos 725/726/905 & Zero-CoT pos 306/336)"]
    Early["L0..34 Routed Experts<br/>1sg / Singular Lexical Prior<br/>(Ablating L15..34 boosts wacipi +5.82 logits)"]
    Backbone["Animate Plural Backbone (manipi)<br/>L28:E11, L34:E251, L36:E17,<br/>L40:E69, L42:E16, L42:E127<br/>(6/240 single bricks flip plural -> singular)"]
    Late["Compositional Override (L40..42 + L17:E156)<br/>L42:E207 & 6th-slot L17:E156<br/>(Ablating L40..42 collapses zero-CoT wacipi 19x)"]
    Early -->|"Competes with"| Backbone
    Early -->|"Overridden by"| Late
  end
  subgraph Post["Post-CoT Final Answer (pos 1050 / 1080)"]
    Copy["Attention + Dense Shared Expert KV Copy<br/>(Zeroing ALL 43 routed layers leaves<br/>p(man)=0.9764 and p(ipi)=0.9913, 0 flips)"]
  end
  Ctx --> Live
  Live -->|"Writes answer into CoT KV"| Post
```

| Decision Point | Regime | Baseline `p(t)` vs `p(a)` | Single-brick flips (`240`) | Zero `last3_L40_42` `p(t)` (`flip`) | Zero `all_learned_L3_42` `p(t)` (`flip`) |
|---|---|---:|---:|---:|---:|
| `first_cot_manipi_branch` (`pos 725`, `' man'` vs `' mani'`) | 1st CoT | `0.6309` vs `0.2413` | **`6 / 240` (all -> `' mani'`)** | `0.1596` (**`True`**) | **`0.0877` (`True`, `p(' mani')=0.9070`)** |
| `first_cot_manipi_suffix` (`pos 726`, `'ipi'` vs `'i'`) | 1st CoT | `0.7084` vs `0.0000` | **`4 / 240` (all -> `'api'`)** | `0.2777` (`False`) | **`0.1700` (`True`)** |
| `first_cot_wacipi_comp` (`pos 905`, `'ipi'` vs `'i'`) | 1st CoT | `0.7303` vs `0.1640` | `0 / 240` (`3 / 40` layers) | **`0.1565` (`True`, `p('i')=0.1831`)** | **`0.1461` (`True`)** |
| `zero_cot_item5_branch` (`pos 306`, `' man'` vs `' mani'`) | Zero-CoT | `0.0663` vs `0.9313` | `0 / 240` (fails without CoT) | `0.0150` (`p(' mani')=0.9841`) | `0.0081` (`-8.2x` plural prob) |
| `zero_cot_item6_wacipi` (`pos 336`, `'ipi'` vs `'i'`) | Zero-CoT | `0.3294` vs `0.2598` | **`2 / 240` (both -> `'i'`)** | **`0.0173` (`True`, `dM=-3.356`)** | **`0.1785` (`True`)** |
| `post_cot_item5_branch` (`pos 1050`, `' man'` vs `' mani'`) | Post-CoT | `0.9891` vs `0.0099` | `0 / 240` | `0.9725` (`False`) | **`0.9255` (`False`, all-43 = `0.9764`)** |
| `post_cot_item6_wacipi` (`pos 1080`, `'ipi'` vs `'i'`) | Post-CoT | `0.9985` vs `0.0001` | `0 / 240` | `0.9934` (`False`) | **`0.9928` (`False`, all-43 = `0.9913`)** |

- **CoT vs. MoE double dissociation:** Ablating routed experts on post-CoT final-answer tokens (`pos 1050`, `pos 1080`) produces `0 / 1,200` single-brick flips and `0` flips even with all `43` routed layers zeroed (`p = 0.9764–0.9913` `measured`), because attention plus the dense shared expert copies the answer from `<|thought|>` KV state. Intervening at the **first live derivation** inside `<|thought|>` (`pos 725`) reverses plural `manipi` to singular `mani` (`p(' mani') = 0.9070`), with **`6` individual `~5 MiB` bricks** (`L34:E251`, `L42:E16`, `L40:E69`, `L36:E17`, `L42:E127`, `L28:E11`) each flipping `argmax` alone (`0 / 6` flips on exact norm-matched controls `measured`). On the separate zero-CoT Item 5 prefix (`pos 306`), the top `3 / 240` bricks replicate identically (`L28:E11`, `L36:E17`, `L42:E127`, `11x–20x` above controls with opposite sign `measured`).
- **Early/mid lexical prior vs. final-3-layer compositional override:** On compositional `waćipi`, zeroing early/mid routed bands (`L0..34`) **increases** `'ipi'` (`mid_L15_34`: `0.3294 -> 0.8016`, `+5.82` logits zero-CoT; `early_L3_14`: `0.7303 -> 0.8974`, `+2.74` logits first-CoT `measured`), whereas zeroing only `L40..42` collapses zero-CoT `'ipi'` `19x` (`0.3294 -> 0.0173`, `dM = -3.356` `measured`) and flips first-CoT `pos 905` back to 1sg `'i'`. Individually, `L42:E207` and sixth-slot `L17:E156` (`slot 5`, `||c|| = 3.77`) each flip zero-CoT `waćipi -> waćiŋ` (`measured`).
- **Scope and limits:** All interventions used the quantized `67.89 GB` `IQ1_S / Q8` weights on `1x H200` (not BF16) on one Dakota session (`run-03 / B-notes`) plus its matched zero-CoT probe; raw `<|thought|>` text is not published, and generalization across other verbs and languages remains to be tested.

## Dec 26 · The 16 GB cache-slab wall on the Pi

We tested two ways to cut NVMe reads on the `16 GB` Raspberry Pi 5 without changing a single output token: offline GPU-trace cache steering ([GPU-TRACE-EXPERIMENT.md](08-intellect4-pi5/agent/GPU-TRACE-EXPERIMENT.md)) and expanding the engine's RAM expert slab (`--cache-mib`). Both produced clear negative results that narrow what actually works on real hardware.

[Full cache-slab wall report](08-intellect4-pi5/pi/results/2026-12-26-cache-slab-wall/) · [Summary JSON](08-intellect4-pi5/pi/results/2026-12-26-cache-slab-wall/summary.json) · [Hardware trial log](08-intellect4-pi5/pi/results/2026-12-26-cache-slab-wall/trials.jsonl)

- **Exact `0`-block replay of all `12` held-out Pi tasks (`2,806,782` selections):** After harvesting `584` GPU sessions (`444,637` positions, `114,716,346` selections) on the `48` training/validation families, `Pi5CacheSimulator(slots=394, prefill_batch=64)` matched all `12 / 12` hardware Condition A runs to **`0` blocks and `0` bytes** (`measured`). Replaying at `2 GiB` falsified offline GPU-trace steering (`Condition D`: `7.7192 TiB`, `-1.94%`) against simple online behavioral residency (`Condition B`: `7.5454 TiB`, `-4.15%` vs `Condition A` `7.8717 TiB`), and showed that pre-prefill hash lookahead under `batch=64` wasted `+91.4 GiB` with `0` hits (`measured`).
- **Physical `7.48 GiB` shared-weight page-cache wall on `wa-pi5`:** On the exact `103`-token `multiply(17, 23)` prompt + `46` decode tokens (`--prefill-batch 64 --kv-f32 --io-mode pread`), enlarging `--cache-mib` from `2048` to `6144` cut logical expert reads by `-23.4%` (`76.01 -> 58.20 GiB`) with byte-identical logits and routes, **yet exploded physical NVMe reads `4.64x` (`85.59 -> 397.18 GiB`) and slowed decode `3.79x` (`5.19 -> 19.66 s/tok` `measured`)**:

| Pi 5 trial (`--prefill-batch 64`, `n=46`) | Slab hit rate | Logical reads (`GiB`) | Physical NVMe (`GiB`) | Decode (`s/tok`) | `0`-byte parity |
|---|---:|---:|---:|---:|---|
| `2048 MiB` `pread` (`394` slots) | `60.71%` (`measured`) | `76.01` (`measured`) | **`85.59`** (`measured`) | **`5.19`** (`measured`) | `True` |
| `2560 MiB` `uring O_DIRECT` (`493` slots) | `63.40%` (`measured`) | `70.80` (`-6.9%`) (`measured`) | **`206.82` (`2.42x`)** (`measured`) | **`17.35` (`3.34x` slower)** (`measured`) | `True` |
| `6144 MiB` `pread` (`1,184` slots) | `69.91%` (`measured`) | `58.20` (`-23.4%`) (`measured`) | **`397.18` (`4.64x`)** (`measured`) | **`19.66` (`3.79x` slower)** (`measured`) | `True` |
| `8192 MiB` `pread` (`1,579` slots) | Aborted (`~5 min`) | — | `33.81%` shared mmap resident | Thrash confirmed via `smaps_rollup` | — |

The engine mmaps **`7,662.53 MiB` (`7.4829 GiB`)** of shared weights (`measured`) that are swept on every decode token. Even an `17.8%` residency shortfall at `2560 MiB` (`Pss_File = 6,299.5 / 7,662.5 MiB = 82.2%` `measured` via `smaps_rollup`) triggers sequential LRU page-cache thrashing (`+136.02 GiB` NVMe overhead even with `io_uring O_DIRECT`, vs `+338.98 GiB` under buffered `pread` at `6144 MiB` `measured`). With desktop/agent processes open, `2048 MiB` remains the fastest verified setting (`5.19 s/tok`); headless `16 GB` deployments are physically bounded near `6.1–6.6 GiB` (`MemAvailable - 7,662.5 - 1,536 MiB` paired with `--io-mode uring`) rather than `10 GiB`.

## Inside the repository

| Start here | What you’ll find |
|---|---|
| [LoopedWSP Pi 5 engine](09-looped-wsp-pi5/) · [Live Pi 5 demo server](09-looped-wsp-pi5/pi/server.py) | 42 KiB zero-`libc` ARM64 looped-transformer engine, weight-space surgery, and live HTTP API |
| [Pi agent runbook](08-intellect4-pi5/agent/RUNBOOK.md) · [Engine runbook](08-intellect4-pi5/pi/RUNBOOK.md) | Build and run instructions, prerequisites and reference checks |
| [ARM64 engine](08-intellect4-pi5/engine/main.S) · [Router](08-intellect4-pi5/engine/router.S) · [Cache](08-intellect4-pi5/engine/cache.S) | How the Pi selects experts and reads their weights |
| [Recorded run](08-intellect4-pi5/pi/results/2026-12-20-multiply/) · [Figure script](08-intellect4-pi5/pi/results/2026-12-20-multiply/plot.py) | Inspect the exchange and rebuild the first-call chart |
| [Run timeline](INTELLECT4-NOTES.md#latest-results--20-december-2026) · [Technical guide](INTELLECT4-NOTES.md#technical-guide) | Conversion, verification, transfer and earlier four-layer tests |
| [Figure notebook](INTELLECT4-NOTES.md#intellect-4-figure-notebook) · [PDF](assets/intellect4/Substrate-INTELLECT-4-inference.pdf) | Illustrated walkthrough of model architecture and inference |

## Credits

Substrate began as a fork of [alesha-pro/llm.asm](https://github.com/alesha-pro/llm.asm) ([`UPSTREAM.md`](UPSTREAM.md)). Following the early Pi 5 v1 NVMe proof on [Thinking Machines' `Inkling 2 Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) with [llama.cpp](https://github.com/ggml-org/llama.cpp) and [Hermes Agent](https://github.com/NousResearch/hermes-agent), Pi 5 v2 ([`08-intellect4-pi5/`](08-intellect4-pi5/PLAN.md)) rebuilds local NVMe-streamed MoE inference from scratch in freestanding ARM64 assembly for [Prime Intellect's `INTELLECT-4`](https://huggingface.co/PrimeIntellect/INTELLECT-4).
