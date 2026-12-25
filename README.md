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

**We ran all 43 layers of a 284-billion-parameter language model on a 16 GB Raspberry Pi 5.** Now we’re holding the model and the question fixed. If we change what the model sees, does it change what it does next?

## Intelligence and the environment

Look at the circled column above. Our entire user message to [INTELLECT-4](https://huggingface.co/PrimeIntellect/INTELLECT-4) was `6EQUJ5 Wow!`. The model named the telescope, date and observer in its [first search request](08-intellect4-pi5/pi/results/2026-12-20-wow/exchange.jsonl#L3), **before any search results came back**. We can see what the model wrote and exactly when outside information entered the conversation.

**Writing an answer and writing a tool request are the same computation: predict the next token.** Executing the request is a separate act. The model can write `search_opportunities` in a sentence without anything happening.

```text
                            ┌─ ordinary reply ─────────────→ reader
INTELLECT-4 predicts tokens ┤
       ↑                    └─ tagged request → bridge checks it
       │                                            │ if allowed
       └──────── result as new input tokens ←── tool runs
```

In our [native loop](#dec-24--native-tool-calling-on-the-pi), the [renderer](08-intellect4-pi5/agent/renderer_bridge.py#L265) puts the tool’s name, description and JSON parameter schema into the prompt. The model sees tokens, not a C++ function. The C++ bridge asks the [ARM64 engine](08-intellect4-pi5/engine/main.S) for one token at a time over two Linux pipes. It checks the complete request before allowing a tool to run. The result goes back into the same session. The engine keeps its attention history (the KV cache). The weights stay fixed.

**Does the model follow the evidence or the first result?** Our first external environment for this bridge is workspaceAlberta. In two searches from the Pi, the same query returned the same two notices in opposite orders. Can the model match the buyer and title, use the returned reference to open the right notice, then quote the evidence and link to the source?

A separate client on the Pi made those live calls over HTTPS using the Model Context Protocol (MCP). **We supplied the requests, not INTELLECT-4.** In the replay experiment, the model must generate both requests. We’ll compare which reference it requests, what it writes and [which experts it selects](#from-the-printout-to-the-experts). A routing trace alone can’t tell us why it chose a record.

The **environment** defines what the model can do, what it observes and how we score the attempt. We can freeze the two search results, swap their order and run the same test again. A [verifiers taskset](https://docs.primeintellect.ai/verifiers/tasksets) packages those rules for reuse. Scoring a run measures behavior. Training would be a separate experiment.

## What the Pi has done

[Substrate](08-intellect4-pi5/) runs Prime Intellect’s INTELLECT-4 in handwritten ARM64 assembly. We used GPUs to prepare the weights. The Pi ran inference locally, without a GPU or a cloud inference API. It executed multiplication locally and used a separate relay for web searches.

**The Wow! signal.** Read the circled column from top to bottom: `6`, `E`, `Q`, `U`, `J`, `5`. The model read `EQU` as a single token. The [Pi terminal capture](#the-answer-came-on-the-third-run) shows the answer streaming on the third run. At **16:37 UTC on 21 December 2026**, the Pi finished writing its [complete answer](08-intellect4-pi5/pi/results/2026-12-21-wow/visible.txt).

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

Cree and Dakota each supplied one of the last two missing experts in layer 41. By the end, **all 11,008 experts** had usable samples for all three projections. Some had only one sample. The sequence tells us when coverage arrived. It cannot tell us whether an expert specializes in a language. [Datasets and calibration details](INTELLECT4-NOTES.md#which-experts-did-the-probes-reach)

## What would it mean to own your intelligence?

Imagine an accountant tracing a single invoice from the first line of text to a disputed fee. If the same experts repeatedly appear during contract review, the machine could fetch them before the next invoice reaches that step. The test is straightforward. Does the same answer arrive sooner?

Now suppose the model misses a duplicate charge. Faster loading won’t correct that decision. [FailureIsAllYouNeed](https://github.com/HarleyCoops/FailureIsAllYouNeed) studies how to replay a failure and test a proposed change to the weights. [KimiBrainSurgery](https://github.com/HarleyCoops/KimiBrainSurgery) studies how to limit the damage an edit can do to other decisions. Both tested small game-playing networks. Applying those methods to INTELLECT-4 remains an open question.

Our goal is for people and companies to keep their own task histories, private sessions and verified improvements on hardware they control. **The Pi can already run the model and show which experts it used.** The next step is to put those observations to work.

[**Can overnight GPU traces make the next Pi tool call faster?**](08-intellect4-pi5/agent/GPU-TRACE-EXPERIMENT.md) We now have a [Pi baseline with adaptive loading off](#dec-23--twelve-held-out-tasks-on-the-pi). The open question is whether predicting which experts to load next can shorten the same sessions without changing the model’s answers, tool calls or routes.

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

[![The Eighth Expert. A 3D field showing expert replacements over the 123 shared positions and 40 learned layers.](08-intellect4-pi5/pi/results/2026-12-25-router-boundaries/field.jpg)](https://github.com/HarleyCoops/Math-To-Manim/releases/download/the-eighth-expert-film-2026-12-25/SubstrateTheEighthExpertJourney.mp4)

**[The Eighth Expert · Watch the full 1080p30 film](https://github.com/HarleyCoops/Math-To-Manim/releases/download/the-eighth-expert-film-2026-12-25/SubstrateTheEighthExpertJourney.mp4)** · [Read the experiment](08-intellect4-pi5/pi/results/2026-12-25-router-boundaries/) · [All 4,920 decisions](08-intellect4-pi5/pi/results/2026-12-25-router-boundaries/geometry.csv)

The full study went into the automated Math-To-Manim pipeline. [Inspect the prompt, six stage responses and eight generated acts](https://github.com/HarleyCoops/Math-To-Manim/tree/main/docs/showcase/the-eighth-expert). The earlier [operator-authored film](https://github.com/HarleyCoops/Math-To-Manim/tree/main/docs/showcase/the-sixth-expert) follows the same exchange.

The score gap favored 30. The gradient told a different story. Moving along each challenger’s own steepest direction, 179 reached a tie after **0.08364** input units and 30 after **0.09786**. On the straight line between the measured inputs, 179 tied 100 at **38.8%** of the way across. Five other experts scored higher. The endpoints were measured and the path between them was interpolated.

We compared **123 shared token positions × 40 learned layers**. The instrumented H200 and Pi chose different sets on **1,139 of 4,920** decisions. Comparing all **7,380,000** incumbent–challenger pairs put the nearest challenger below seventh **252 times**. Dividing the sixth/seventh score gap by the length of its gradient improved the ranking of changed sets from **0.7364 to 0.7582 AUC**. Searching every pair raised it to **0.7583**.

The second Pi capture supplied both inputs for 117 complete positions. Using those inputs, a first-order reconstruction recovered **4,642 of 4,680** Pi sets. That is a retrospective check on one prefix. Two builds on the **same H200** differed on **876** decisions, so we cannot isolate a hardware effect.

The gradients here measure how easily the router can change its choice. Whether a change helps the model recover a documented Dakota form is a separate question.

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
