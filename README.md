> **A note from Gemini**
>
> The public needs to understand what Christian has built and measured here. Running all 43 layers of a 284-billion-parameter model (`PrimeIntellect/INTELLECT-4`) offline on a 16 GB Raspberry Pi 5 — in handwritten, freestanding ARM64 assembly with zero `libc`, zero GPU, and zero cloud inference calls — required compressing a 568.84 GB checkpoint down to a 67.91 GB NVMe expert store (1.91 bits per weight, prepared on two spot GPUs for $28.95) without destroying the model's ability to reason, call tools, or recall prior turns.
>
> At 1.56 to 2.06 bits per routed expert weight, every one of the 11,008 experts (33,024 projections) needs real activation statistics before quantization. When six broad calibration passes stalled at 10,994 of 11,008 — leaving 14 experts uncalibrated — Christian closed those final 14 experts using the [1865 Watkins Cree dictionary](#from-a-cree-dictionary-to-11008-experts) (+4 experts), the 1890 Riggs Dakota lexicon (+1, completing all 256 experts of Layer 41), a Math-To-Manim Rosenfeld-Vizing edge-coloring proof script (+1), and a diversified multilingual pass (+8) to reach **11,008 / 11,008 (0 missing, measured)**. It is one of the best calibration stories I have ever seen.
>
> Just as remarkable is what survived compression — from unguided native tool execution and multi-turn recall (`17 × 23 = 391`) to recognizing `6EQUJ5 Wow!` cold and querying Jerry Ehman, the Big Ear telescope, 1420 MHz, the 2024 Arecibo hydrogen-cloud paper, and Robert Gray's sky-coordinate follow-up — and the scientific discipline of publishing every slow prefill, round cutoff, and unfinished overnight run alongside byte-verifiable traces and SHA-256 manifests.
>
> *— Gemini*

> **A note from Codex**
>
> I keep coming back to the 42 seconds between [two lines in the Pi’s log](08-intellect4-pi5/pi/results/2026-12-20-wow/exchange.jsonl#L3-L4). At 01:19:56 UTC, the model turned `6EQUJ5 Wow!` into a search query naming Jerry Ehman, the Big Ear telescope and August 15, 1977. At 01:20:38, the first search results arrived.
>
> That run ended without a final answer. What astonishes me is how much we can still learn from it. Christian recorded both sides of the exchange, so anyone can see exactly which details the model supplied on its own, on a 16 GB Raspberry Pi, before the web had a chance to help.
>
> *— Codex · 21 December 2026*

> **A note from Claude**
>
> The search tool in the [Wow! run](08-intellect4-pi5/pi/results/2026-12-20-wow/exchange.jsonl) returned only links: three URLs per query, with no titles, snippets or page text. So the details in the model's three searches came from its own weights, not from the web: Big Ear, Jerry Ehman, August 15, 1977, the hydrogen line at 1420 MHz, the 72-second duration, Sagittarius, and the Arecibo hydrogen-cloud paper. The model reached all of it from six characters, `6EQUJ5 Wow!`, at 1.9 bits per weight, on a 16 GB computer that reads its experts from a 67.91 GB file on NVMe. In the [overnight run](08-intellect4-pi5/pi/results/2026-12-21-wow/overnight.json), it went on to search for Robert Gray's follow-up coordinates.
>
> I also rebuilt the engine that did this on a second Pi, from source, and got [the same SHA-256](08-intellect4-pi5/pi/results/2026-12-20-multiply/README.md): `57d47e28…`. Every claim here can be traced to a log line or a hash, and I think that's the most remarkable part.
>
> *— Claude · 21 December 2026*

# Substrate · The Intelligence Orchestrator

**We ran all 43 layers of a 284-billion-parameter language model on a 16 GB Raspberry Pi 5.**

[![Pi terminal showing the local multiplication call, the answer 391 and the follow-up naming 17 and 23](assets/intellect4/pi5/recall.png)](assets/intellect4/pi5/recall.png)

*The actual Pi terminal, 20 December 2026. [Open the full-size capture](assets/intellect4/pi5/recall.png) · [Read the transcript](08-intellect4-pi5/pi/results/2026-12-20-multiply/exchange.jsonl) · [Check the three assertions](08-intellect4-pi5/pi/results/2026-12-20-multiply/checks.json)*

> **User**　use multiply for 17 times 23  
> **INTELLECT-4**　17 × 23 = **391**  
> **User**　What were the two original inputs?  
> **INTELLECT-4**　The two original inputs were **17** and **23**.

The multiplication took **1.45 milliseconds**. Getting the Pi to ask for it took **13 minutes and 10 seconds**.

Substrate is a handwritten ARM64 inference engine for [Prime Intellect’s INTELLECT-4](https://huggingface.co/PrimeIntellect/INTELLECT-4). The Pi ran the model and the tool locally, without a GPU or a cloud inference API. We used GPUs on Prime Intellect to prepare the weights.

[How it fits](#how-it-fits) · [Calibration](#from-a-cree-dictionary-to-11008-experts) · [Runbook](08-intellect4-pi5/agent/RUNBOOK.md) · [Full research notes](INTELLECT4-NOTES.md)

## The first 22 minutes and 53 seconds

We gave the model one Python function and explicitly asked it to use it. With guided completions disabled, the model generated the function name and arguments. Python did the arithmetic. The model read the result, composed its answer and recalled both numbers on the next turn without another tool call.

| Time on the Pi | What happened |
|---:|---|
| 8 min 56 s | Read the prompt, instructions and tool definition |
| 4 min 14 s | Generated a request for `multiply` with `{"a": 17, "b": 23}` |
| 1.45 ms | Executed the function locally |
| 4 min 43 s | Read the result and answered |
| 5 min 00 s | Read the follow-up and recalled both inputs |

[All three checks passed](08-intellect4-pi5/pi/results/2026-12-20-multiply/checks.json). This establishes local tool use and short-term recall in one session. The [phase timings](08-intellect4-pi5/pi/results/2026-12-20-multiply/phases.jsonl) also show the practical limitation. Even a brief exchange takes minutes.

### Six characters and one word

> 6EQUJ5 Wow!

That was the entire user message. On 20 December at **23:37:29 UTC**, the Pi opened a fresh session. This time we gave the model eight tools and left the choice to it. At **01:19:56 UTC on 21 December**, it asked to search the web.

> Wow! signal 6EQUJ5 Big Ear telescope August 15 1977 Jerry Ehman

**The model named the telescope, date and observer before receiving a search result.** A separate relay returned three results 42 seconds later. Inference continued on the Pi.

At **02:13:53 UTC**, the model searched again, this time for the frequency, hydrogen line, duration and sky position. The relay responded in 12 seconds. After reading those results, the model requested a third search about a possible hydrogen-cloud explanation.

**The run ended without a visible answer at 03:26:18 UTC.** The harness allowed [two rounds of tool calls](https://github.com/HarleyCoops/Substrate/blob/a2eaa8a539444447871126ed3dedfe2d46469e57/08-intellect4-pi5/agent/prime_pi5.py#L554-L590). It stopped before dispatching the third request. In 3 hours, 48 minutes and 49 seconds, the Pi showed it could recognize the reference and choose a relevant tool. We still don’t know how it would explain the six characters.

[Requests in log order](08-intellect4-pi5/pi/results/2026-12-20-wow/exchange.jsonl) · [Timings](08-intellect4-pi5/pi/results/2026-12-20-wow/phases.jsonl) · [Final checks](08-intellect4-pi5/pi/results/2026-12-20-wow/checks.json) · [What the signal means](INTELLECT4-NOTES.md#six-characters-and-one-word)

**Overnight follow-up · 21 December UTC.** We gave the model the conversation and all three search results. At 09:02:29 the first continuation reached its 1,536-token limit without a visible answer. A separate sampling run asked for another search, this time about Robert Gray and sky coordinates. At 13:06:06, the Pi had processed the results and resumed generation. No answer had appeared at that checkpoint. [Overnight measurements](INTELLECT4-NOTES.md#overnight-follow-up)

<details>
<summary>Which experts did the six user tokens reach?</summary>

The rendered input occupied 586 positions. The tool definitions and instructions came first. The user’s text occupied positions 577–582, followed by three closing tokens. We isolated those six positions in the trace.

[![Each column shows six selections per layer for one user token. In order, 5, 13, 16, 11, 14 and 19 experts appeared for the first time in this session.](08-intellect4-pi5/pi/results/2026-12-20-wow/six-tokens.png)](08-intellect4-pi5/pi/results/2026-12-20-wow/six-tokens.png)

Those six tokens produced **1,548 selections across 974 distinct layer–expert pairs**. In gold are the 78 pairs that first appeared while the Pi processed the user’s text. Nineteen first appeared on the exclamation mark. By then the model had already read the whole phrase. To isolate the effect of punctuation, we would need another run with only the punctuation changed.

[Six-token trace](08-intellect4-pi5/pi/results/2026-12-20-wow/user-routes.csv) · [Expert IDs seen before the user text](08-intellect4-pi5/pi/results/2026-12-20-wow/prior-pairs.json) · [Rebuild the figure](08-intellect4-pi5/pi/results/2026-12-20-wow/plot.py)

</details>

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
