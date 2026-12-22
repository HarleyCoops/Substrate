<p align="center">
  <a id="star-history" href="https://www.star-history.com/#HarleyCoops/Substrate&amp;Date">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/svg?repos=HarleyCoops/Substrate&amp;type=date&amp;legend=top-left&amp;theme=dark">
      <img src="https://api.star-history.com/svg?repos=HarleyCoops/Substrate&amp;type=date&amp;legend=top-left" width="800" alt="GitHub stars for HarleyCoops/Substrate over time">
    </picture>
  </a>
</p>

<p align="center">
  <a href="assets/intellect4/pi5/Wow_signal.jpg">
    <img src="assets/intellect4/pi5/Wow_signal.jpg" width="100%" alt="Big Ear printout with 6EQUJ5 circled vertically in red and Jerry Ehman’s handwritten Wow! to the left.">
  </a>
</p>

*The Wow! signal, 15 August 1977. [Scan of a color copy of the printout](https://commons.wikimedia.org/wiki/File:Wow_signal.jpg) · Big Ear Radio Observatory and North American AstroPhysical Observatory (NAAPO) · Public domain.*

# Substrate · The Intelligence Orchestrator

**We ran all 43 layers of a 284-billion-parameter language model on a 16 GB Raspberry Pi 5.**

Read the circled column from top to bottom: `6`, `E`, `Q`, `U`, `J`, `5`. We typed those six characters and Jerry Ehman’s handwritten note into the Pi: `6EQUJ5 Wow!`. As the model read the text, we [recorded which experts it selected](#from-the-printout-to-the-experts). One detail stands out: the model read `EQU` as a single token.

The model named the telescope, date and observer in its [first search request](08-intellect4-pi5/pi/results/2026-12-20-wow/exchange.jsonl#L3), before any results came back. The [Pi terminal capture](#the-answer-came-on-the-third-run) shows the answer streaming on the third run. At **16:37 UTC on 21 December 2026**, the Pi finished writing its [complete answer](08-intellect4-pi5/pi/results/2026-12-21-wow/visible.txt).

[Substrate](08-intellect4-pi5/) runs [Prime Intellect’s INTELLECT-4](https://huggingface.co/PrimeIntellect/INTELLECT-4) in handwritten ARM64 assembly. We used GPUs to prepare the weights. The Pi ran inference locally, without a GPU or a cloud inference API. It executed multiplication locally and used a separate relay for web searches.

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

Cree and Dakota each supplied one of the last two missing experts in layer 41. By the end, **all 11,008 experts** had usable samples for all three projections. Some had only one sample. The sequence tells us when coverage arrived. It cannot tell us whether an expert specializes in a language. [Datasets and calibration details](INTELLECT4-NOTES.md#which-experts-did-the-probes-reach)

## What would it mean to own your intelligence?

Imagine an accountant tracing a single invoice from the first line of text to a disputed fee. If the same experts repeatedly appear during contract review, the machine could fetch them before the next invoice reaches that step. The test is straightforward. Does the same answer arrive sooner?

Now suppose the model misses a duplicate charge. Faster loading won’t correct that decision. [FailureIsAllYouNeed](https://github.com/HarleyCoops/FailureIsAllYouNeed) studies how to replay a failure and test a proposed change to the weights. [KimiBrainSurgery](https://github.com/HarleyCoops/KimiBrainSurgery) studies how to limit the damage an edit can do to other decisions. Both tested small game-playing networks. Applying those methods to INTELLECT-4 remains an open question.

Our goal is for people and companies to keep their own task histories, private sessions and verified improvements on hardware they control. **The Pi can already run the model and show which experts it used.** The next step is to put those observations to work.

**Future work.** [Can overnight GPU traces make the next Pi tool call faster?](08-intellect4-pi5/agent/GPU-TRACE-EXPERIMENT.md) We propose running the same quantized model on one GPU, learning which experts tend to be needed next, then testing the loading policy on unfamiliar Pi tasks. The model weights stay fixed. A higher cache hit rate only helps if the same correct answer arrives sooner.

[**When the same expert returns, what changes?**](08-intellect4-pi5/agent/EXPERT-CONTRIBUTION.md) Layer 24 selected expert 123 at 93 of 258 positions in the multiplication session and 1,661 of 4,784 in the Wow! run. Almost the same frequency. Did it do similar work? We propose recording the vectors it produces, then replaying one decision with its contribution removed to measure how the prediction changes.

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

## Inside the repository

| Start here | What you’ll find |
|---|---|
| [Pi agent runbook](08-intellect4-pi5/agent/RUNBOOK.md) · [Engine runbook](08-intellect4-pi5/pi/RUNBOOK.md) | Build and run instructions, prerequisites and reference checks |
| [ARM64 engine](08-intellect4-pi5/engine/main.S) · [Router](08-intellect4-pi5/engine/router.S) · [Cache](08-intellect4-pi5/engine/cache.S) | How the Pi selects experts and reads their weights |
| [Recorded run](08-intellect4-pi5/pi/results/2026-12-20-multiply/) · [Figure script](08-intellect4-pi5/pi/results/2026-12-20-multiply/plot.py) | Inspect the exchange and rebuild the first-call chart |
| [Run timeline](INTELLECT4-NOTES.md#latest-results--20-december-2026) · [Technical guide](INTELLECT4-NOTES.md#technical-guide) | Conversion, verification, transfer and earlier four-layer tests |
| [Figure notebook](INTELLECT4-NOTES.md#intellect-4-figure-notebook) · [PDF](assets/intellect4/Substrate-INTELLECT-4-inference.pdf) | Illustrated walkthrough of model architecture and inference |

## Credits

Substrate began as a fork of [alesha-pro/llm.asm](https://github.com/alesha-pro/llm.asm) ([`UPSTREAM.md`](UPSTREAM.md)). Following the early Pi 5 v1 NVMe proof on [Thinking Machines' `Inkling 2 Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) with [llama.cpp](https://github.com/ggml-org/llama.cpp) and [Hermes Agent](https://github.com/NousResearch/hermes-agent), Pi 5 v2 ([`08-intellect4-pi5/`](08-intellect4-pi5/PLAN.md)) rebuilds local NVMe-streamed MoE inference from scratch in freestanding ARM64 assembly for [Prime Intellect's `INTELLECT-4`](https://huggingface.co/PrimeIntellect/INTELLECT-4).
