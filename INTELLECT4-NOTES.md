# Substrate

**What survives at 1.91 bits per weight?** On a 16 GB Raspberry Pi 5, a 284-billion-parameter model called a local tool, reported **17 × 23 = 391** and recalled both numbers on the next turn.

[The first call](#thirteen-minutes-to-ask-for-a-millisecond) · [The Wow! signal](#six-characters-and-one-word) · [What changed after the pilot](#what-changed-after-the-pilot) · [Run timeline](#latest-results--20-december-2026) · [Figure notebook](#intellect-4-figure-notebook) · [Technical guide](#technical-guide)

## What changed after the pilot

The first tool call proved that the Pi could run the model. The next experiments asked what we could change once it was running.

| Question | Test and result |
|---|---|
| Can we move fewer weights without changing the words? | The [December 23 baseline](README.md#dec-23--twelve-held-out-tasks-on-the-pi) passed 10 of 12 tasks. On a separate [fixed multiplication prompt](08-intellect4-pi5/pi/results/2026-12-26-cache-slab-wall/summary.json), growing the expert cache from 2 to 6 GiB reduced requested expert bytes but displaced shared weights. Physical reads rose from 85.59 to 397.18 GiB with identical outputs. |
| Does a different expert change a reply? | In the [H200 intervention](08-intellect4-pi5/pi/results/2026-12-26-causal-interventions/), replacing layer 16 expert 100 with 179 left 64 generated tokens unchanged. Replacing it with 30 changed 24 of those tokens. A changed route alone was a poor guide to the result. |
| Can we change an answer without changing the selected experts? | In the [December 29 first-person probe](08-intellect4-pi5/pi/results/2026-12-29-alphaedit-pi5/pi5_mduha_control.json), a shared-expert edit changed the first token while all 43 layers selected the same ranked IDs. Both outputs missed first person. |

A useful correction must also survive a change of context. In the [Wow! replay](08-intellect4-pi5/pi/results/2026-12-29-alphaedit-pi5/pi5_wow_prefix_snapshot.json) the unpatched winner depended on how much of the visible answer preceded the decision. In the [Dakota test](08-intellect4-pi5/pi/results/2026-12-29-alphaedit-pi5/README.md#who-has-the-book) the new opening transferred to other nouns but also displaced two correct answers. We need both kinds of comparison before keeping an edit.

## Thirteen minutes to ask for a millisecond

At **23:14:12 UTC on 20 December 2026**, we gave Prime Intellect’s INTELLECT-4 one tool and a short request.

> use multiply for 17 times 23

The terminal stayed quiet. On the Pi’s NVMe drive, a file called `routes.csv` kept growing. Every line recorded one layer choosing six experts. Forty-three lines meant the engine had worked through one position. By the time the model asked for the tool, the file held 6,407 lines.

At **23:27:22 UTC**, the local tool received `{"a": 17, "b": 23}`. It returned `391` in **1.45 milliseconds**. The model still had to read that result and compose a reply. Four minutes and 43 seconds later, at **23:32:05 UTC**, the answer appeared.

> 17 × 23 = **391**

The benchmark immediately asked **“What were the two original inputs?”** Five minutes later, at **23:37:05 UTC**, the model answered without calling the tool again.

> The two original inputs were **17** and **23**.

[![Pi terminal showing the local multiplication call, the answer 391 and the follow-up naming 17 and 23](assets/intellect4/pi5/recall.png)](assets/intellect4/pi5/recall.png)

*Pi terminal capture. Only the shell prompt, settings and window edges were cropped. Select the image for the full-size capture.*

That last line matters. The product came from a function. The follow-up depended on information still available in this conversation. All three [benchmark checks](08-intellect4-pi5/pi/results/2026-12-20-multiply/checks.json) passed in **22 minutes and 53 seconds** from the first prompt. This tests short-term recall within one session.

![Timing and measured expert selections for the first call. Prompt processing took 536.48 seconds and generation took 253.51 seconds. The heatmap shows 38,442 selections across all 43 layers.](assets/intellect4/pi5/first-call.png)

*Read across a row to see which of the 256 experts a layer used. In layer 27, expert 172 appeared at 138 of 149 positions. Across the model, 1,739 experts appeared just once.* [Route data](08-intellect4-pi5/pi/results/2026-12-20-multiply/to-tool.csv) · [Phase timings](08-intellect4-pi5/pi/results/2026-12-20-multiply/to-tool.jsonl) · [Rebuild the figure](08-intellect4-pi5/pi/results/2026-12-20-multiply/plot.py)

<details>
<summary>What did the Pi actually do?</summary>

The [ARM64 assembly engine](08-intellect4-pi5/engine/main.S#L292) ran all 43 layers locally. The Python harness provided a single `multiply` tool. The prompt explicitly requested it. Guided completions were disabled. The model supplied the function name and both arguments, the tool did the arithmetic, and the model used the returned value. This run tests whether one quantized model can carry that exchange through on the Pi. It leaves open how reliably it can choose among competing tools.

| Phase | Work on the Pi | Elapsed |
| --- | --- | ---: |
| Read the prompt | 103 positions including instructions and the tool definition | 536.48 s |
| Generate the request | 47 tokens ending in a tool call | 253.51 s |
| Execute the tool | Multiply 17 by 23 | 1.45 ms |
| Read the result and answer | 25 input tokens and 29 generated tokens | 282.77 s |
| Recall both inputs | 14 input tokens and 43 generated tokens | 300.44 s |

The prompt produced the first sampled token. Feeding 46 sampled tokens through the engine brought the trace to 149 positions. At six selections per layer, that gives **149 × 43 × 6 = 38,442** expert selections before the call. The 2 GiB expert cache served 15,159 of them (**39.43%**). This run used F32 KV, `pread` and no residency steering.

[Recorded exchange](08-intellect4-pi5/pi/results/2026-12-20-multiply/exchange.jsonl) · [All phases](08-intellect4-pi5/pi/results/2026-12-20-multiply/phases.jsonl) · [Benchmark checks](08-intellect4-pi5/pi/results/2026-12-20-multiply/checks.json)

The harness logs tool execution immediately and writes the model’s messages together when the turn finishes. That is why the execution record precedes the model request in the file. We omitted local filesystem paths from the published settings.

</details>

## Six characters and one word

The next experiment starts a fresh conversation. The entire user prompt fits on a line.

> 6EQUJ5 Wow!

The first test told the model which operation to perform. This one gives it no verb, no explanation and no question mark. Can it identify the reference and explain what the six characters measure?

The Pi received the prompt at **23:37:29 UTC on 20 December 2026**. The system instructions, eight tool definitions and prompt together occupied 586 positions. The [six user tokens](README.md#six-characters-and-one-word) occupied positions 577–582. A separate relay supplied public web results to the local engine.

| 21 December (UTC) | Model action | Outcome |
| --- | --- | --- |
| 01:19:56 | Searched for the signal, telescope, date and observer | Three results returned at 01:20:38 |
| 02:13:53 | Searched for frequency, duration and sky position | Three results returned at 02:14:05 |
| 03:26:18 | Requested a search about a proposed astrophysical explanation | Two-round limit reached. No third dispatch and no visible answer. |

The first query already contained `Big Ear telescope August 15 1977 Jerry Ehman`. That is evidence of recognition. The [final checks](08-intellect4-pi5/pi/results/2026-12-20-wow/checks.json) recorded two dispatches, no visible reply and no normal stop. Every model turn ended in `tool_call`. The last phase is labeled `model_after_tool` because the [harness](https://github.com/HarleyCoops/Substrate/blob/a2eaa8a539444447871126ed3dedfe2d46469e57/08-intellect4-pi5/agent/prime_pi5.py#L554-L590) checks the round limit before dispatch.

The engine processed **2,454 positions** and recorded **633,132 selections** across 10,483 distinct layer–expert pairs. The two web lookups took 54 seconds combined. Processing the two returned inputs took another 81 minutes and 10 seconds. The [phase records](08-intellect4-pi5/pi/results/2026-12-20-wow/phases.jsonl) separate input processing from generation. The [exchange](08-intellect4-pi5/pi/results/2026-12-20-wow/exchange.jsonl) retains the model requests and result URLs, omitting local paths, relay IDs, titles and snippets. Model turns were written together at the end. The earlier request events carry the dispatch times.

<details>
<summary>What would count as a good explanation?</summary>

[Jerry Ehman’s explanation of the Big Ear printout](https://bigear.org/6equj5.htm) gives us a way to check the reply. Each character encodes signal intensity in one radio channel over a successive 12-second interval. The six samples rise to a peak at `U` and fall again. Ehman wrote “Wow!” beside them. Identifying the telescope, interpreting the sequence and explaining what remains unknown are three different tests.

</details>

### Overnight follow-up

Both follow-ups replayed the visible conversation with the two earlier results and a recovered result for the third search. Neither restored the original engine state. [Recorded events and timings](08-intellect4-pi5/pi/results/2026-12-21-wow/overnight.json)

| 21 December (UTC) | Observation |
| --- | --- |
| 03:28:45–09:02:29 | The continuation processed 1,916 input tokens and generated 1,536 tokens. It stopped at `max_tokens` with empty visible text. The log does not establish why. |
| 09:03:33 | A separate run began with sampling, visible streaming and no explicit tool-round cap. |
| 11:58:14 | The Pi saved the first 1,915 positions of the 1,916-token input in 2.55 s. It held the last token back to start generation. |
| 12:02:32–12:03:02 | After 35 generated tokens, the model asked about Robert Gray and celestial coordinates. The search relay returned results in 30 seconds. |
| 13:06:06 | The Pi had processed the 438-position tool response and completed 195 subsequent single-token steps. The visible output file was still empty. |
| 15:46:23 | The [live capture](assets/intellect4/pi5/wow-live.png) shows the opening paragraph at position 4,262. |
| 16:37:00 | The model finished with `stop` after 7 h 33 min 27 s from the start of run 3. |

The [phase log](08-intellect4-pi5/pi/results/2026-12-21-wow/phases.jsonl) records 35 generated tokens before the search and 2,397 after it. The two model phases processed 1,950 and 2,834 positions. We counted 205,712 routing rows across those 4,784 positions, 43 per position. The [completion checks](08-intellect4-pi5/pi/results/2026-12-21-wow/checks.json) confirm the stream matched the final message. The [2,307-byte reply](08-intellect4-pi5/pi/results/2026-12-21-wow/visible.txt) retains the model’s error about the peak intensity. It chose `6` where [Ehman’s decoding](https://bigear.org/6equj5.htm) gives `U`.

The [updated repository harness](https://github.com/HarleyCoops/Substrate/blob/bc9d53991dd705cedc614161a42d511cd75530ef/08-intellect4-pi5/agent/prime_pi5.py#L598-L619) now gives the model one final opportunity to answer after a denied tool request. These runs used separate launchers and do not test that change.

## How the model runs on the Pi

[**Open the figure notebook**](#intellect-4-figure-notebook) · [Browse 24 original figures](#original-paper-figures) · [Read the PDF](assets/intellect4/Substrate-INTELLECT-4-inference.pdf) · [Download the editable notebook and images](assets/intellect4/Substrate-figure-notebook.zip?raw=true)

**How the model fits.** Quantization shrank the BF16 model file from 568.84 GB to 67.89 GB, an **8.38× reduction**. The packed weights live on an NVMe SSD. For each token, the [router](08-intellect4-pi5/engine/router.S#L30) selects six of 256 experts in each of 43 layers. The Pi can keep shared weights and a [cache of experts](08-intellect4-pi5/engine/cache.S#L199) in RAM and fetch the rest as needed.

**Why the math can still work.** The 1.91-bit figure describes average storage per weight. Even a dot product with one-bit weights can have thousands of possible results. Imagine 4,096 inputs, all equal to one, with each weight either −1 or +1. Flipping a single weight from −1 to +1 adds two to the sum. That gives **4,097 possible sums**, from −4,096 to +4,096.

In the [ARM64 kernel](08-intellect4-pi5/engine/kernels_iq.S#L16-L117), the CPU accumulates integer products in 32 bits, applies a scale to each block and combines the results in 32-bit floating point. A small shift can still swap the sixth and seventh experts when their scores are close. [Which relationships survive compression](#is-intelligence-fundamentally-structure), and when does a change in routing change the answer?

<details>
<summary>Try the math. If 2,049 weights are positive, what is the dot product?</summary>

**The answer is 2.** The 2,049 positive terms cancel all 2,047 negative terms, with two left over.

If $k$ of the 4,096 weights are positive, the sum is $k-(4096-k)=2k-4096$. There are 4,097 choices for $k$, including zero. This toy example explains how a wide sum can emerge from narrow weights. [Figure 20b](#intellect-4-figure-notebook) shows how the real kernel handles scales and corrections.

</details>

<details>
<summary>Which changed the winning token on the Pi, a larger expert cache or higher KV precision?</summary>

**KV precision changed the winner.** We replayed the same 11 input tokens on the four-layer pilot. Growing the expert cache from 512 MiB to 2 GiB eliminated 125 evictions in F16 and left all 129,280 next-token scores byte-identical.

| Engine setting | Last expert selected at layer 3, input position 7 | Winning token ID |
| --- | ---: | ---: |
| F16 KV, 512 MiB expert cache | 208 | 65802 |
| F16 KV, 2 GiB expert cache | 208 | 65802 |
| F32 KV, 2 GiB expert cache | 6 | 122445 |

The expert cache controls which weights stay in RAM. KV precision controls how the engine rounds attention state. The replay shows both a route change and a different winner. It does not isolate the effect of that one expert swap.

</details>

## 21 December 2026 · Wow! signal result

At 03:26:18 UTC the Pi reached the tool-round limit without a visible answer. [Read the search sequence and final checks](#six-characters-and-one-word).

## Latest results · 20 December 2026

**The full 43-layer model passed the [multiplication and recall test](#thirteen-minutes-to-ask-for-a-millisecond).** The engine processed 258 positions across both turns, recording 66,564 expert selections. The [earlier snapshot](08-intellect4-pi5/pi/results/2026-12-20-routing-snapshot.json) covers only the first 123 positions.

The prompt alone produced **26,574 selections across 5,185 distinct layer–expert pairs**. Some experts appeared repeatedly. Layer 24 selected expert 152 at 94 of the 103 positions. Layer 20 selected expert 90 twice. That expert first met the calibration criterion during the [Manim probe](#which-experts-did-the-probes-reach).

**Prime Intellect charged $28.95 in GPU time for the two conversion runs.** Each used two 96 GB NVIDIA RTX PRO 6000 GPUs on spot pricing. The second run produced the verified 43-layer INTELLECT-4 store for the Raspberry Pi 5.

| Run | Billing window (UTC) | Outcome | GPU charge (USD) |
| --- | --- | --- | ---: |
| Interrupted | 18:25:19–19:05:32 | The worker exited during the BF16 export. | $5.6844 |
| Successful | 19:07:49–21:51:59 | Export, calibration, quantization, packing and verification completed. | $23.2629 |

The two charges total $28.9473 before rounding. Transfer and storage are excluded.

**INTELLECT-4 reached 100% expert calibration coverage on Prime Intellect.** At 21:06:09 UTC, the [first complete report](08-intellect4-pi5/calibration/2026-12-20/first-complete/coverage.json) recorded samples for all 256 routed experts in each of 43 layers. That covers **11,008 experts and 33,024 gate, up and down projections**. Quantization quality and full-model inference on the Pi require separate tests.

**On a 16 GB Raspberry Pi 5, an experimental build matched the native `llama.cpp` reference on 24/24 tokens and 207/208 expert sets.** The test used the first four of INTELLECT-4’s 43 layers with a 16-bit key-value cache (F16 KV). The deployed engine remains unchanged.

Two programs can choose different experts and still produce the same tokens. [When would changing a route change the answer?](#expert-routing-as-a-controllable-interface-for-personalized-intelligence)

| Time (UTC) | Milestone | Result |
| --- | --- | --- |
| 23:37:29 | [Wow! signal prompt](#six-characters-and-one-word) | A fresh session received `6EQUJ5 Wow!` with eight tools available. |
| 23:37:05 | [Recall passed](08-intellect4-pi5/pi/results/2026-12-20-multiply/checks.json) | The model named **17 and 23** without a second tool call. All three checks passed. |
| 23:32:05 | [Model answer](08-intellect4-pi5/pi/results/2026-12-20-multiply/exchange.jsonl) | The model replied **17 × 23 = 391**. The harness immediately asked for the two original inputs. |
| 23:27:22 | [Local tool executed](08-intellect4-pi5/pi/results/2026-12-20-multiply/to-tool.jsonl) | After 790 seconds, the Pi dispatched `multiply(17, 23)`. The tool returned `391` in 1.45 ms. |
| 23:24:58 | [Token generation on the Pi](08-intellect4-pi5/pi/results/2026-12-20-routing-snapshot.json) | The engine completed routing for 103 prompt positions and 20 subsequent single-token steps. The two phases accounted for **31,734 selections** across 5,629 distinct layer–expert pairs. |
| 23:21:26 | Prompt processing | The first 82 positions accounted for 21,156 selections across 4,669 distinct layer–expert pairs. |
| 23:16:09 | Full-model routing on the Pi | The trace contained 20 complete prompt positions × 43 layers × 6 experts, or **5,160 expert selections** across those positions. |
| 23:14:12 | First full-model prompt | The Pi received `use multiply for 17 times 23` with only the local multiplication tool available. |
| 23:14:09 | Native benchmark launched | The unguided benchmark opened a new session for the 43-layer store on the 16 GB Pi. |
| 23:11:20 | Store ready on NVMe | The Pi linked the downloaded file under its final `.store` name. Its `SUBI4ST` header identifies all 43 layers. |
| 23:08:53 | Last write to the Pi download | The local store measured **67,912,630,272 bytes** (63.25 GiB), matching the size recorded on Prime. |
| 22:24:12 | Pi transfer resumed | After the first session expired, the Pi rechecked and reused 592 chunks. Eight new chunks brought it to **600 of 2,024** (20.13 GB). |
| 22:04:19 | Direct download | The Pi verified a test chunk, then began downloading the **67.91 GB** store from a separate Prime CPU sandbox over HTTPS. The Pi checks each chunk against its SHA-256 hash and verifies the whole file before inference. |
| 21:52:31 | GPU worker released | Prime confirmed shutdown after both the BF16 backup and the private result checkpoint were secure. |
| 21:51:57 | Private checkpoint | Prime confirmed durable storage of the quantized GGUF and the 43-layer Pi store. |
| 21:45:19 | Second verification | Both whole-file SHA-256 checks passed. The store again matched the GGUF across all 33,024 expert slices and 1,199 shared tensors. |
| 21:41:41 | First store verification | **Passed.** All 33,024 expert slices and 1,199 shared tensors in the packed Pi store matched the quantized GGUF. This verifies that packing preserved the quantized weights. |
| 21:38:46 | Quantization | The 43-layer GGUF took **22 min 45 s** to quantize and measured **67.89 GB** at **1.91 bits per weight**. Packing began for the Pi. The quantizer flagged missing calibration data for some shared and attention tensors, outside the routed-expert coverage check. |
| 21:06:09 | [Full coverage](08-intellect4-pi5/calibration/2026-12-20/first-complete/coverage.json) | The diversified corpus reached the final eight experts. The saved calibration matrix passed its [SHA-256 check](08-intellect4-pi5/calibration/2026-12-20/first-complete/SHA256SUMS). |
| 21:00:12 | [Mathematical animation script](#which-experts-did-the-probes-reach) | A Manim script added one more expert, bringing coverage to **11,000 of 11,008** across 43 layers. |
| 20:56:33 | [Dakota lexicon](#which-experts-did-the-probes-reach) | The Riggs entries reached expert 230 in layer 41, completing coverage of all 256 experts in that layer. |
| 20:50:41 | [Cree dictionary](#which-experts-did-the-probes-reach) | The Watkins dictionary questions and answers reached four previously uncovered experts across layers 17, 22, 40 and 41. |
| 20:45:17 | Full-model calibration on Prime Intellect | Six passes covered 10,994 experts. **14 remained** for the targeted probes. |
| 19:41 | BF16 archive | All 19 uploaded shards passed verification. The reconstructed file matched the 568,840,827,296-byte export. |
| 19:16 | Full-model export | The converter finished writing the 43-layer BF16 GGUF on Prime Intellect. |

<details>
<summary>Earlier milestones on 20 December 2026</summary>

| UTC | Milestone | Result |
| --- | --- | --- |
| 19:07:49 | Second GPU run | A new two-GPU worker started with the existing model weights. |
| 19:05:32 | First GPU run ended | The worker exited before it finished writing the BF16 GGUF. |
| 19:01 | Full-model export | Prime had written **347.95 GB** to the intermediate BF16 GGUF. |
| 18:58 | Calibration preparation | The calibration binary detected both GPUs. Its dry run matched the original build’s layout for all 1,328 tensors. |
| 18:56 | [Candidate 03](#experimental-build-on-the-pi) | F16 matched every token on the three default prompts. The same build regressed with F32 KV and failed a compressor test. |
| 18:35 | [PR #23](https://github.com/HarleyCoops/Substrate/pull/23) | Merged the pilot launcher, KV precision reporting and F16 rollback support. |
| 18:33 | Candidate 02 | All 32 native tests passed. F32 matched 24/24 token IDs and 193/208 expert sets on the default suite, plus the next token and all 44 expert sets on the fixed replay. |
| 18:29 | [Experimental Pi result](#experimental-build-on-the-pi) | Token agreement rose from 18/24 to 24/24. The programs still chose different expert sets in 16 of 208 comparisons. |
| 18:29 | Weight export | Prime began writing the full BF16 GGUF from the existing checkpoint. |
| 18:28 | Source audit | The converter verified all 44 checkpoint shards and accounted for 34,223 tensors. |
| 18:25 | GPU startup | The replacement worker started after the 18:24 retry. The previous worker timed out at 18:21. |
| 18:04 | [GitHub checks](https://github.com/HarleyCoops/Substrate/pull/23/checks?sha=486cfc0db3ad66aa9c8fc38fcea5f8a2f72902a1) | All 24 checks passed on `486cfc0`. |
| 17:57 | Pi verification | All 32 native tests and all six cache restore checks passed. Switching back to F16 reproduced the original tokens and routing traces. |
| 17:56 | [Fixed-prefix replay](#using-the-disagreement-to-test-a-repair) | With 32-bit KV, the programs agreed on 44/44 expert sets, up from 43/44 at 16 bits. They still chose different next tokens. |
| 17:29 | [First four-layer run](#intellect-4-on-raspberry-pi-5) | The Pi verified 104 shared tensors and 3,072 expert slices on NVMe and generated tokens from the quantized weights. |

</details>

[Compare F16 and F32](#intellect-4-on-raspberry-pi-5) · [Reproduce the pilot](08-intellect4-pi5/pi/RUNBOOK.md#replaying-the-four-layer-pilot) · [Read the 43-layer plan](08-intellect4-pi5/PLAN.md)

### Which experts did the probes reach?

**Cree and Dakota dictionary samples together reached five of the 14 experts missing from the baseline.** Two were in layer 41. The Cree sample reached expert 74 and the Dakota sample reached expert 230. A mathematical animation script then reached a sixth expert in layer 20.

The three targeted probes each added four 512-token chunks to the previous calibration on Prime Intellect. We counted an expert once its gate, up and down projections all had usable samples. The reports use zero-based layer and expert IDs.

| Input, in run order | Newly covered experts (layer / expert) | Total covered | Still missing |
| --- | --- | ---: | ---: |
| [Baseline](08-intellect4-pi5/calibration/2026-12-20/baseline.json) | — | 10,994 | 14 |
| [1865 Watkins Cree dictionary Q&A](08-intellect4-pi5/calibration/2026-12-20/cree.json) | 17 / 30, 22 / 184, 40 / 254, 41 / 74 | 10,998 | 10 |
| [1890 Riggs Dakota lexicon](08-intellect4-pi5/calibration/2026-12-20/dakota.json) | 41 / 230 | 10,999 | 9 |
| [Manim edge-coloring script](08-intellect4-pi5/calibration/2026-12-20/manim.json) | 20 / 90 | 11,000 | 8 |
| [Diversified corpus](08-intellect4-pi5/calibration/2026-12-20/first-complete/coverage.json) | 4 / 6, 4 / 173, 16 / 60, 37 / 130, 39 / 122, 40 / 58, 42 / 121, 42 / 245 | 11,008 | **0** |

Sample counts varied widely. At the first complete checkpoint, the minimum sample count was one in layers 18 and 20 and 612 in layer 1.

This sequence records the first time each expert met the coverage criterion. Changing the order could change which sample gets credit.

[Input hashes](08-intellect4-pi5/calibration/2026-12-20/input.sha256) · [Cree dataset](https://huggingface.co/datasets/HarleyCooper/cree1865-watkins-dictionary-qa/tree/05f6ccf637bad13329d75068d7b7dfdd9b5b4fdf) · [Dakota dataset](https://huggingface.co/datasets/HarleyCooper/riggs1890-lexicon-graph/tree/95e6991236b03d58dd78169c8ad15b1698ad1edb) · [Manim source](https://github.com/HarleyCoops/Math-To-Manim/blob/79300bb84180aef4d82e760857d12c0d2a2263f4/docs/assets/rosenfeld-vizing-disproof/src/rosenfeld_vizing_disproof.py)

### Is intelligence fundamentally structure?

**Our working hypothesis is that intelligence emerges from how a model represents relationships and transforms them.** Substrate lets us test one small part of that idea. If the mathematics stays the same, can the structure of an animation script change which experts the model selects?

We checked **6,340,608 expert selections** against the saved matrices in three separate runs. Together the samples reached eight of the 17 experts missing from an earlier snapshot. The production probes above began with 14 gaps.

Math-To-Manim alone reached **10,859 of 11,008 experts**, including the three least sampled in production. Their activations clustered around timing instructions and repeated validation messages. By the time the model reads a timing cue, its hidden state also carries information from the preceding mathematics. Either could explain the pattern.

**How to test it.** Hold the proof fixed and vary the timing cues and validation messages independently. Then keep the script structure fixed and swap in another proof. Match token budgets and compare how often each of the three experts fires.

At corresponding tokens, **cosine similarity** would tell us how closely the hidden states align. A **partial derivative** would tell us how sensitive an expert’s score is to a small change in one component of that state. The [learned router](08-intellect4-pi5/engine/router.S) picks six experts. When sixth and seventh place are nearly tied, a small shift can change which expert gets the work.

## What if everyone could own their own intelligence?

Imagine a small business that keeps its AI beside the office router. Its invoices stay in the building. Its staff can inspect how the system handles a disputed charge. When they find a better way to handle it, they can keep that improvement on hardware they own.

**Substrate starts with a question of scale. How could a Raspberry Pi with 16 GB of memory run a model with 284 billion parameters?**

We first ran local tools with [Inkling 2 Mini](00-engine/inkling2/pi5/README.md). The [full INTELLECT-4 run](#thirteen-minutes-to-ask-for-a-millisecond) used a 2 GiB expert cache. The larger cache below is a proposed memory budget.

## How the weights fit

A model stores what it learned in numbers called *weights*. At two bytes per weight, INTELLECT-4 would need more than 35 times the Pi’s advertised memory.

```math
284.33 \times 10^9 \times 2\,\mathrm{B} = 568.66\,\mathrm{GB}
```

The trick is that the model uses different groups of weights, called *experts*, for different parts of a task. To generate a token (a word or piece of one), it selects six of 256 experts at each of 43 layers.

```math
43 \times 256 = 11{,}008 \qquad 43 \times 6 = 258
```

That’s 258 selections from 11,008 experts. Including the shared weights, that brings the active share to about **one parameter in twenty**.

```math
\frac{13.80}{284.33} \times 100 \approx 4.85\%
```

Substrate compresses the weights and stores the full expert collection on a solid-state drive (SSD). The Pi keeps shared weights in fast memory (RAM), alongside a rotating selection of experts. When an expert is missing, the Pi fetches its block from storage.

<p align="center">
  <a href="https://mermaid.ink/svg/pako:eNpdk01v4jAQhv_KKFxT1oF8gVaVKKx6YoUC6mXZg2OPISKJke1si9r-9x3ywbL1IVLG88z7jsd-94SW6M3BU6V-FUduHOye9jXQ2v7aewH9wc-XNcJ2u_qem2-PQeAzlgK-nZFy81KLk4V9w1ieAM914yCajdMUnp_23u-ukG3yg-HnI2yoYsbtOUdjLrApIBrIICYAssX6BgHIwqBwha5vjgAWVGFLLlHCKxaHo7OtqXicRvBcXCXh4eERsqsQeUEDFkuqYiEGrWASxb1zC_SFkl_Q3ElmV_ojw8YiaNrWXH7Akor96NoVXBxx8ByPI9aLDvyyVd8RsNTVmfTBUX6Nbw6cPmF9l7puk-o_aCxvm7SOO2y7YePJf93sOgZr2Q-md8klVIW1RX3o50BeuwxRcmtXqOgM7QlUUZbzUZBMoij0rTPkZD6KGY8U94UutZmPVLu-wBVWmubU4UKoXAU3nMlZmKYDHkxDDPkXXPRH0PEK1VQkN17OkoTFA5-k04jdy1OPV-v3kYW_9Ne9p_t45u8Gqf66uUuJsBl0AxWp2b-2wyRM80GXKToV7vngVWgqXkh6Ce8ezaxq34RExZvSeZ-UwBunt5daUNyZBinSnCVNbFVwutxVH_78C1lzBlQ?bgColor=white"><img src="https://mermaid.ink/svg/pako:eNpdk01v4jAQhv_KKFxT1oF8gVaVKKx6YoUC6mXZg2OPISKJke1si9r-9x3ywbL1IVLG88z7jsd-94SW6M3BU6V-FUduHOye9jXQ2v7aewH9wc-XNcJ2u_qem2-PQeAzlgK-nZFy81KLk4V9w1ieAM914yCajdMUnp_23u-ukG3yg-HnI2yoYsbtOUdjLrApIBrIICYAssX6BgHIwqBwha5vjgAWVGFLLlHCKxaHo7OtqXicRvBcXCXh4eERsqsQeUEDFkuqYiEGrWASxb1zC_SFkl_Q3ElmV_ojw8YiaNrWXH7Akor96NoVXBxx8ByPI9aLDvyyVd8RsNTVmfTBUX6Nbw6cPmF9l7puk-o_aCxvm7SOO2y7YePJf93sOgZr2Q-md8klVIW1RX3o50BeuwxRcmtXqOgM7QlUUZbzUZBMoij0rTPkZD6KGY8U94UutZmPVLu-wBVWmubU4UKoXAU3nMlZmKYDHkxDDPkXXPRH0PEK1VQkN17OkoTFA5-k04jdy1OPV-v3kYW_9Ne9p_t45u8Gqf66uUuJsBl0AxWp2b-2wyRM80GXKToV7vngVWgqXkh6Ce8ezaxq34RExZvSeZ-UwBunt5daUNyZBinSnCVNbFVwutxVH_78C1lzBlQ?bgColor=white" width="440" alt="The SSD holds 11,008 expert blocks. RAM holds 6.85 GiB of shared weights, a 6.50 GiB expert cache and 0.25 GiB of conversation state."></a>
</p>

<details>
<summary>View the diagram in GitHub’s Mermaid renderer</summary>

```mermaid
flowchart TB
    S["1 TB NVMe SSD<br/>11,008 expert blocks · about 59.88 GB"]
    subgraph P["Raspberry Pi 5 · 16 GB RAM"]
      direction TB
      A["Shared weights<br/>6.85 GiB"] --> R["Router selects 6 of 256 experts per layer"]
      R -->|Reuse or load| C["Expert cache · 6.50 GiB"]
      C --> T["Compute the next token"]
      M["Conversation state<br/>0.25 GiB"] --> T
    end
    S -->|Read missing blocks| C
    classDef disk fill:#172554,stroke:#60a5fa,color:#ffffff
    classDef memory fill:#ccfbf1,stroke:#0d9488,color:#134e4a
    classDef compute fill:#fef3c7,stroke:#d97706,color:#78350f
    class S disk
    class A,C,M memory
    class R,T compute
    style P fill:#f1f5f9,stroke:#64748b,color:#0f172a
```

</details>

The plan reserves another 1.50 GiB for Linux and 0.90 GiB for headroom. The big question is how often the Pi can reuse an expert before it has to read from the drive again.

## Follow one invoice from start to finish

An accountant sees two $75 call-out fees for one visit covering two work orders. Under a contract that allows one fee per visit, the second charge is a duplicate. Under a contract that allows one fee per work order, both charges are valid. Can a local model flag the first case and approve the second?

Imagine recording the review as **one private trace**. At each step, line up the contract clause, the model’s decision and the experts it selected.

Across hundreds of invoices, how often does a particular expert get selected? For task **T**, count the tokens processed at that layer, **N(T)**, and the ones that selected expert **i**, **Nᵢ(T)**. Dividing the second count by the first gives the observed selection rate.

```math
P(E_i \mid T) = \frac{N_i(T)}{N(T)}
```

If the same experts recur during contract checks, the Pi could load them before the next check begins. An accountant and an engineer could develop different memory profiles while using identical weights.

## Expert routing as a controllable interface for personalized intelligence

**What can the owner change?** Substrate can already use a trace to decide which experts to keep in RAM. Our hypothesis is that an owner could also enable a small, reversible change to expert selection for a specific task. The accountant could turn it on for invoice review, leave it off for drafting emails and compare both settings on the same bill.

At each layer the [router](08-intellect4-pi5/engine/router.S) selects six experts. Layers 0–2 look up their IDs by token. Layers 3–42 select them using learned scores. In the four-layer pilot, only layer 3 makes that learned choice. If the sixth and seventh scores are close, a small change can swap one expert. The [pilot replay](#experimental-build-on-the-pi) shows why we should measure both the route and the answer. Either can change while the other stays the same.

Three projects contribute different parts of the experiment.

| Project | What it contributes | Question for the invoice |
| --- | --- | --- |
| [Substrate](08-intellect4-pi5/agent/RUNBOOK.md) | Record selected experts and control which weight blocks are in memory. | Can the Pi review the next invoice faster with identical decisions? |
| [FailureIsAllYouNeed](https://github.com/HarleyCoops/FailureIsAllYouNeed/blob/37d2dee30e268afc908922402d98a79715ccad8a/docs/IDEA.md) | Start with a recorded failure and replay the decision that needs to change. | At what point did the model accept a second fee for the same visit? |
| [KimiBrainSurgery](https://github.com/HarleyCoops/KimiBrainSurgery/blob/d12efcbf5142a8aa93fae8dced0a565baa40adbc/README.md#L37-L52) | Constrain a small edit and measure which other decisions it changes. | Can we catch the duplicate while preserving valid per-work-order charges? |

## Can a mistake become a repair?

The two Breakout studies illustrate why a repair needs more than one test.

- **Did the original mistake go away?** In [FailureIsAllYouNeed](https://github.com/HarleyCoops/FailureIsAllYouNeed/blob/37d2dee30e268afc908922402d98a79715ccad8a/README.md#L30-L58), an editor changed three of 17,253 parameters. Across 1,024 games the mean score with sampled actions rose from 1.28 to 4.05. Greedy play got worse and the original miss persisted.
- **What else changed?** In [KimiBrainSurgery](https://github.com/HarleyCoops/KimiBrainSurgery/blob/d12efcbf5142a8aa93fae8dced0a565baa40adbc/README.md#L37-L52), eight successive edits fixed eight targeted decisions. The median edit changed 1.8% of decisions in a separate set of test states. Mean return fell from 8.16 to 7.34.

For the invoice experiment, we would first freeze the checkpoint, KV precision, prompt and decoding settings. We would reserve unseen suppliers, legitimate recurring fees and unrelated tasks before choosing any edit.

1. **Test memory placement.** Replay the same invoices with and without [preloading and pinning](08-intellect4-pi5/agent/residency_harness.py). Measure NVMe bytes read and time per invoice. Require identical expert sets and token IDs.
2. **Test one routing decision.** Replay the missed fee up to the same token. Log the scores around the sixth-place cutoff. At one learned layer, temporarily select the seventh-ranked expert in place of the sixth, recompute the mixture weights and finish the review. Undo the swap and replay. Repeat at an unrelated position as a control.
3. **Test a reusable correction.** If the intervention reliably rescues the miss, try a small, reversible change to the router scores for that workflow. Compare it with the unchanged model and with simply spelling out the billing rule in the prompt. Measure missed duplicates and false alarms separately on the reserved cases.

Keep a correction only if it rescues the original case, improves detection on unseen invoices, and passes predefined limits for false alarms and regressions elsewhere. A faster review with identical answers is a useful memory optimization in its own right.

## Intelligence you can keep

```math
W_{\mathrm{personalized}} = W_{\mathrm{original}} + \sum_{i=1}^{n} \Delta W_i
```

For edits to a fixed set of weights, each term represents a correction that passed verification. The owner could keep a local record of each change with the model version, the failing example, the tests it passed and a way to disable it. Memory profiles stay separate. After adding an edit, replay the earlier tests with all edits enabled to catch interactions.

Whether such edits can work reliably at 284 billion parameters remains open. The ambition is for **each person or company to own the record of their experience**, control their private task traces and carry verified improvements from one machine to the next, subject to the base model’s license.

---

## The research program

<p align="center">
  <a href="assets/research-program.svg"><img src="assets/research-program.svg" width="600" alt="One private invoice trace supports two experiments. Preload recurring experts and check for faster, identical output. Separately, test a weight edit against the missed fee, valid charges and unrelated tasks. Keep passing edits with their tests and retest them together."></a>
</p>

The duplicate-charge study is still proposed. The [December 29 invoice prompt](08-intellect4-pi5/pi/results/2026-12-29-alphaedit-pi5/pi5_284b_edit_verification.json) tested completion of a rule. The edit changed “once per day per site” to “once per site visit.” Both start with the [accepted prefix](08-intellect4-pi5/edit/run_alphaedit_suite.py#L474-L480) “once.” A stronger test would present two visits on one day and a duplicate fee for one visit, then score whether the model bills each case correctly.

## Technical guide

[Pi 5 v2 Architecture Plan](08-intellect4-pi5/PLAN.md) · [`SUBI4ST` Expert Store Spec](08-intellect4-pi5/store/FORMAT.md) · [Pi 5 Baseline Runbook](08-intellect4-pi5/baseline/RUNBOOK.md) · [Early Hardware Proof (`Inkling 2 Mini`)](#early-hardware-proof-thinking-machines-inkling-2-mini-frozen-v1) · [Hugging Face Companion](https://huggingface.co/HarleyCooper/Substrate-Pi5)

<p align="center">
  <a href="assets/pi5-hermes.png"><img src="assets/pi5-hermes.png" width="660" alt="Live Pi server and Hermes session. The model called multiply with 17 and 23, returned 391 and recalled both inputs on the next turn."></a>
</p>

*Earlier Inkling 2 Mini demonstration with Hermes. The laptop displays the terminal while the Pi runs the model.*

---

## INTELLECT-4 figure notebook

Expand a question to follow one part of inference. [Browse the original figures](#original-paper-figures) to compare them with the annotations.

**To draw on the figures**, [download the notebook ZIP](assets/intellect4/Substrate-figure-notebook.zip?raw=true), extract it and open `figure-notebook.html` in a browser. If you cloned the repository, open the [standalone HTML file](assets/intellect4/figure-notebook.html) directly. Drag labels, draw on any figure and choose **Save notebook** to keep your edits. The ZIP includes the [seven-page PDF](assets/intellect4/Substrate-INTELLECT-4-inference.pdf) and all 31 PNGs.

The diagrams come from the [Prime Intellect Team’s INTELLECT-4 paper](https://www.primeintellect.ai/papers/intellect-4.pdf). We added the numbered notes to show where the Pi follows the model architecture and where its implementation differs from Prime’s GPU system.

Start with [Figure 20b](https://www.primeintellect.ai/papers/intellect-4.pdf#page=41). The highlighted row shows a GPU running part of expert E7. For the same kind of matrix multiplication on the Pi, the [ARM64 kernel](08-intellect4-pi5/engine/kernels_iq.S#L81-L112) uses `SDOT` to accumulate integer products, then `SCVTF` and `FMADD` to convert and scale the result in FP32.

![Figure 20b with the Pi’s ARM64 instructions and the calculation for one IQ1_S block. The model averages 1.91 bits per stored weight and uses 32-bit accumulators.](assets/intellect4/06-fig-20b-arm64.png)

<details>
<summary>How the weights and messages reach the engine · Figures 2 and 11</summary>

The [packer](08-intellect4-pi5/store/pack.py) puts each expert’s matrices together. The [renderer](08-intellect4-pi5/agent/renderer_bridge.py#L664-L691) converts the conversation into token IDs.

![Figure 2 shows where conversion begins after training. The 568.84 GB BF16 export becomes a 67.89 GB GGUF and then a 67.91 GB Pi store.](assets/intellect4/01-fig-02-weights.png)

![Figure 11 shows how the INTELLECT-4 renderer preserves message roles and connects a tool result to its request.](assets/intellect4/02-fig-11-renderer.png)

</details>

<details>
<summary>What the Pi remembers between tokens · Figures 6 and 15</summary>

Every layer reads up to 128 recent tokens. [Compressed sparse attention](08-intellect4-pi5/engine/attention.S#L258) adds up to 512 selected entries. [Heavily compressed attention](08-intellect4-pi5/engine/attention.S#L425) adds one entry per complete 128-token block. A layer uses at most one of these two compressed paths.

![Figure 6 distinguishes the key-value cache from the expert weight cache and shows how changing KV precision affected the four-layer pilot.](assets/intellect4/03-fig-06-caches.png)

![Figure 15 shows the 128-token window and two forms of compressed attention. The Pi bounds temporary sparse attention storage by the smaller of 512 and the visible entry count.](assets/intellect4/04-fig-15-attention.png)

</details>

<details>
<summary>How the Pi finds six experts per layer · Figure 20</summary>

The [router](08-intellect4-pi5/engine/router.S#L344) chooses the experts before the [cache lookup](08-intellect4-pi5/engine/router.S#L363). The engine then [weights the six outputs and adds the shared expert](08-intellect4-pi5/engine/router.S#L451-L527).

![Figure 20 compares Prime’s GPU load balancing with the Pi’s RAM and NVMe reads after routing. Six selections in each of 43 layers give 258 selections per token.](assets/intellect4/05-fig-20-routing.png)

</details>

<details>
<summary>Who multiplies 17 by 23? · Figure 8</summary>

The model supplies the arguments. [Local Python](08-intellect4-pi5/agent/prime_pi5.py#L190-L206) calculates the product. The [tool loop](08-intellect4-pi5/agent/prime_pi5.py#L585-L620) sends that result back to the model. This figure shows the test protocol.

![Figure 8 maps the local tool test. The model requests multiply, Python computes 391, and the renderer passes the result back for the next model turn.](assets/intellect4/07-fig-08-tool-use.png)

</details>

### Original paper figures

Open a group to view the diagrams here. Each title links to its page in the paper.

<details>
<summary>Benchmarks and training · Figures 1–5</summary>

[**Figure 1. Benchmark quality and inference cost** · p. 1](https://www.primeintellect.ai/papers/intellect-4.pdf#page=1)

![Benchmark quality and inference cost, figure 1 from INTELLECT-4](assets/intellect4/originals/fig-01-benchmark-quality-and-inference-cost.png)

[**Figure 2. Unified post-training stack** · p. 3](https://www.primeintellect.ai/papers/intellect-4.pdf#page=3)

![Unified post-training stack, figure 2 from INTELLECT-4](assets/intellect4/originals/fig-02-unified-post-training-stack.png)

[**Figure 3. Benchmark highlights** · p. 4](https://www.primeintellect.ai/papers/intellect-4.pdf#page=4)

![Benchmark highlights, figure 3 from INTELLECT-4](assets/intellect4/originals/fig-03-benchmark-highlights.png)

[**Figure 4. Components of prime-rl** · p. 5](https://www.primeintellect.ai/papers/intellect-4.pdf#page=5)

![Components of prime-rl, figure 4 from INTELLECT-4](assets/intellect4/originals/fig-04-components-of-prime-rl.png)

[**Figure 5. Reinforcement learning stack** · p. 5](https://www.primeintellect.ai/papers/intellect-4.pdf#page=5)

![Reinforcement learning stack, figure 5 from INTELLECT-4](assets/intellect4/originals/fig-05-reinforcement-learning-stack.png)

</details>

<details>
<summary>Serving a session and running an agent · Figures 6–10</summary>

[**Figure 6. Serving one agent session** · p. 6](https://www.primeintellect.ai/papers/intellect-4.pdf#page=6)

![Serving one agent session, figure 6 from INTELLECT-4](assets/intellect4/originals/fig-06-serving-one-agent-session.png)

[**Figure 7. Agent rollouts** · p. 10](https://www.primeintellect.ai/papers/intellect-4.pdf#page=10)

![Agent rollouts, figure 7 from INTELLECT-4](assets/intellect4/originals/fig-07-agent-rollouts.png)

[**Figure 8. One model call** · p. 10](https://www.primeintellect.ai/papers/intellect-4.pdf#page=10)

![One model call, figure 8 from INTELLECT-4](assets/intellect4/originals/fig-08-one-model-call.png)

[**Figure 9. Data Factory architecture** · p. 12](https://www.primeintellect.ai/papers/intellect-4.pdf#page=12)

![Data Factory architecture, figure 9 from INTELLECT-4](assets/intellect4/originals/fig-09-data-factory-architecture.png)

[**Figure 10. Base model selection** · p. 14](https://www.primeintellect.ai/papers/intellect-4.pdf#page=14)

![Base model selection, figure 10 from INTELLECT-4](assets/intellect4/originals/fig-10-base-model-selection.png)

</details>

<details>
<summary>Rendering messages and evaluating agents · Figures 11–14</summary>

[**Figure 11. Messages and the INTELLECT-4 renderer** · p. 14](https://www.primeintellect.ai/papers/intellect-4.pdf#page=14)

![Messages and the INTELLECT-4 renderer, figure 11 from INTELLECT-4](assets/intellect4/originals/fig-11-messages-and-the-intellect-4-renderer.png)

[**Figure 12. Architecture of nano-rlm** · p. 16](https://www.primeintellect.ai/papers/intellect-4.pdf#page=16)

![Architecture of nano-rlm, figure 12 from INTELLECT-4](assets/intellect4/originals/fig-12-architecture-of-nano-rlm.png)

[**Figure 13. Online evaluation on DeepSWE** · p. 23](https://www.primeintellect.ai/papers/intellect-4.pdf#page=23)

![Online evaluation on DeepSWE, figure 13 from INTELLECT-4](assets/intellect4/originals/fig-13-online-evaluation-on-deepswe.png)

[**Figure 14. Harness tax** · p. 26](https://www.primeintellect.ai/papers/intellect-4.pdf#page=26)

![Harness tax, figure 14 from INTELLECT-4](assets/intellect4/originals/fig-14-harness-tax.png)

</details>

<details>
<summary>Attention and expert computation · Figures 15–20</summary>

[**Figure 15. Attention for one query** · p. 38](https://www.primeintellect.ai/papers/intellect-4.pdf#page=38)

![Attention for one query, figure 15 from INTELLECT-4](assets/intellect4/originals/fig-15-attention-for-one-query.png)

[**Figure 16. Context parallelism** · p. 38](https://www.primeintellect.ai/papers/intellect-4.pdf#page=38)

![Context parallelism, figure 16 from INTELLECT-4](assets/intellect4/originals/fig-16-context-parallelism.png)

[**Figure 17. Halo exchange** · p. 39](https://www.primeintellect.ai/papers/intellect-4.pdf#page=39)

![Halo exchange, figure 17 from INTELLECT-4](assets/intellect4/originals/fig-17-halo-exchange.png)

[**Figure 18. Compressor entry ownership** · p. 39](https://www.primeintellect.ai/papers/intellect-4.pdf#page=39)

![Compressor entry ownership, figure 18 from INTELLECT-4](assets/intellect4/originals/fig-18-compressor-entry-ownership.png)

[**Figure 19. Indexer load balancing** · p. 39](https://www.primeintellect.ai/papers/intellect-4.pdf#page=39)

![Indexer load balancing, figure 19 from INTELLECT-4](assets/intellect4/originals/fig-19-indexer-load-balancing.png)

[**Figure 20. Fused load balancing in Mega MoE** · p. 41](https://www.primeintellect.ai/papers/intellect-4.pdf#page=41)

![Fused load balancing in Mega MoE, figure 20 from INTELLECT-4](assets/intellect4/originals/fig-20-fused-load-balancing-in-mega-moe.png)

</details>

<details>
<summary>Data, precision and scientific tasks · Figures 21–24</summary>

[**Figure 21. Pretraining data swarm** · p. 47](https://www.primeintellect.ai/papers/intellect-4.pdf#page=47)

![Pretraining data swarm, figure 21 from INTELLECT-4](assets/intellect4/originals/fig-21-pretraining-data-swarm.png)

[**Figure 22. Training loss** · p. 49](https://www.primeintellect.ai/papers/intellect-4.pdf#page=49)

![Training loss, figure 22 from INTELLECT-4](assets/intellect4/originals/fig-22-training-loss.png)

[**Figure 23. Update kept and surviving moves** · p. 50](https://www.primeintellect.ai/papers/intellect-4.pdf#page=50)

![Update kept and surviving moves, figure 23 from INTELLECT-4](assets/intellect4/originals/fig-23-update-kept-and-surviving-moves.png)

[**Figure 24. Synthetic scientific tasks** · p. 51](https://www.primeintellect.ai/papers/intellect-4.pdf#page=51)

![Synthetic scientific tasks, figure 24 from INTELLECT-4](assets/intellect4/originals/fig-24-synthetic-scientific-tasks.png)

</details>

[Back to the notebook](#intellect-4-figure-notebook) · [Back to the opening experiment](#substrate)

## Why `INTELLECT-4`'s MoE Architecture Makes Custom Inference Easier When You Divide Weight Storage

Trying to run a monolithic `284.33B`-parameter **dense** checkpoint (`~67.76 GB` / `63.11 GiB` quantized, estimated) on a `16.00 GiB` (measured) device is an engineering nightmare: every single matrix multiply overflows physical RAM, every token must stream over `50 GB` (estimated) off flash (`~70` to `85 s/token` of raw PCIe Gen 3 x1 I/O alone, estimated) with a `0%` LRU cache hit rate, and kernels stall mid-loop waiting on OS page faults.

[**Prime Intellect's `INTELLECT-4`**](https://huggingface.co/PrimeIntellect/INTELLECT-4) ([`INTELLECT-4-BF16`](https://huggingface.co/PrimeIntellect/INTELLECT-4-BF16) — `284,332,230,231` total parameters, `568.75 GB` in `BF16`, `296.28 GB` in `MXFP8`, all measured) flips that problem on its head. Once you **stop treating the checkpoint as one undifferentiated `mmap()` blob** and instead **divide weight storage along the MoE boundary across RAM and NVMe**, writing a freestanding handwritten ARM64 assembly engine (`08-intellect4-pi5/`) becomes dramatically simpler and cleaner:

<p align="center">
  <a href="https://mermaid.ink/svg/pako:eNqNlHlv20YQxb_KA4EUNCqyJHUxAVJU8iEbjuxAVBKgVWGsyLG4CC9wlzqQ47N3lowS2UiA8q_lkPv2zW9m9pMVlwlZr2A9ZuUuTkWtsZyuCvCjmvWmFlWK2ezd1T8ra14WZSZ1KuM2gq0UWIgd7iPkuajsM9gf0gPuhNwS3oqNLDZYprVQKa5FVVGhzlbWv522eWY-i-582Buh6YH2lTrrYdeH3VTf3wLYSbkruneoWGhNNSXYyI1YHzQpiIo9sy4c50_MApbsQxEHWRSV2JDzKJpMQ2mRZQoV1WAx4jxzmTi50HmTPbUVdFJ9lop0TSI3iXR7FBQjIryRRbNv1RGLOCXsmEv3LYHxWGhZFvgNddmwYQUWpK2MWSAtNXTdFB-_H0pFsiqeIY_eTc3xzVrpNpELuZUJa88pL-sDJnWcSk2xbtiMzT_fDKIlfoc_cj0PMznFW4khFpP5U-RLg3wpmYGPVeN56zH_WBQsHHXel8YZZGG2wv46csOhkeuBlJYMi5Kz48ax2_enMKBzhdcI3OH4BcpH5NxQGeychGJ3yTMDwdFAcNTx_Z7nhbhJDLRYZLjsyjOtZfxRgTHevZ9zll-HL90wxOynZoLx2PX6J3Zejt1B_3_46R_99I9SV3LPIPxeEAZOlHG17h8ubhaX58uWSZSJNeyRO_R-xWXo-uF4iDkX4TXL9IOwbZSu9dYmKdg_dj11Mzi6GRzVIm6-jJzb9841iQTnZV7VpBSZZaFprxmM5wZtlfAXBreI9f5ntqIPE26QwSsf55FZ-UHI6-vzybP6mOb_vLJ8xKwvN03ZKMjyoanNFFzMJ20auWwtfBske2Q4B8MRRKx5-P_IxIHqHk6Qf2bSp23YjtgtZ3tVE3sVRWLkJ4v5NnQDZ4K7y_s7NqkS5n9LdUE8usd-8bwXphSOLp0FbaTiAcObsqxUD39TXTL5xOn24MqMvnpW8e7sU-qnkXYarR6snOpcyITvxk-WTilvb8mE2tvE-sI_iEaX0aGIOc4DTRxpqoSZX0jBQ5x_C3_5D2M4pFM?bgColor=white"><img src="https://mermaid.ink/svg/pako:eNqNlHlv20YQxb_KA4EUNCqyJHUxAVJU8iEbjuxAVBKgVWGsyLG4CC9wlzqQ47N3lowS2UiA8q_lkPv2zW9m9pMVlwlZr2A9ZuUuTkWtsZyuCvCjmvWmFlWK2ezd1T8ra14WZSZ1KuM2gq0UWIgd7iPkuajsM9gf0gPuhNwS3oqNLDZYprVQKa5FVVGhzlbWv522eWY-i-582Buh6YH2lTrrYdeH3VTf3wLYSbkruneoWGhNNSXYyI1YHzQpiIo9sy4c50_MApbsQxEHWRSV2JDzKJpMQ2mRZQoV1WAx4jxzmTi50HmTPbUVdFJ9lop0TSI3iXR7FBQjIryRRbNv1RGLOCXsmEv3LYHxWGhZFvgNddmwYQUWpK2MWSAtNXTdFB-_H0pFsiqeIY_eTc3xzVrpNpELuZUJa88pL-sDJnWcSk2xbtiMzT_fDKIlfoc_cj0PMznFW4khFpP5U-RLg3wpmYGPVeN56zH_WBQsHHXel8YZZGG2wv46csOhkeuBlJYMi5Kz48ax2_enMKBzhdcI3OH4BcpH5NxQGeychGJ3yTMDwdFAcNTx_Z7nhbhJDLRYZLjsyjOtZfxRgTHevZ9zll-HL90wxOynZoLx2PX6J3Zejt1B_3_46R_99I9SV3LPIPxeEAZOlHG17h8ubhaX58uWSZSJNeyRO_R-xWXo-uF4iDkX4TXL9IOwbZSu9dYmKdg_dj11Mzi6GRzVIm6-jJzb9841iQTnZV7VpBSZZaFprxmM5wZtlfAXBreI9f5ntqIPE26QwSsf55FZ-UHI6-vzybP6mOb_vLJ8xKwvN03ZKMjyoanNFFzMJ20auWwtfBske2Q4B8MRRKx5-P_IxIHqHk6Qf2bSp23YjtgtZ3tVE3sVRWLkJ4v5NnQDZ4K7y_s7NqkS5n9LdUE8usd-8bwXphSOLp0FbaTiAcObsqxUD39TXTL5xOn24MqMvnpW8e7sU-qnkXYarR6snOpcyITvxk-WTilvb8mE2tvE-sI_iEaX0aGIOc4DTRxpqoSZX0jBQ5x_C3_5D2M4pFM?bgColor=white" width="560" alt="How the expert store groups weights into blocks for direct reads"></a>
</p>

<details>
<summary>View the diagram in GitHub’s Mermaid renderer</summary>

```mermaid
flowchart TB
    subgraph GGUF["Monolithic GGUF via Raw OS mmap() (Why Naive Paging Thrash Happens)"]
        G1["w1 (gate_exps), w3 (up_exps), w2 (down_exps) scattered gigabytes apart"] --> G2["3 separate page-fault stalls per expert mid-matmul"]
        G2 --> G3["Streaming experts share Linux page cache with shared attention & routers -> evicts hot trunk"]
    end

    subgraph SUB["Substrate Divided Memory Architecture (SUBI4ST + 16.00 GiB Pi 5 RAM)"]
        T1["Tier 1 · Pinned Shared Trunk in RAM (~6.85 GiB, estimated) · 7.31B params = 2.57% of model (measured)"]
        T2["Tier 2 · 11,008 Identical Expert Bricks on NVMe (~59.88 GB, estimated) · 277.03B params = 97.43% of model (measured)"]
        T3["Tier 3 · Fixed 1,282-Slot O_DIRECT RAM Slab (6.50 GiB, estimated) · 5.1875 MiB = 1,328 pages per brick (estimated)"]
        T4["Tier 4 · Single-KV-Head Compressed Context (~0.25 GiB @ 4K ctx, estimated) · SWA + 4:1 CSA + 128:1 HCA"]
        T2 -->|"1 contiguous io_uring DMA per missed expert (6 of 256 active/layer, measured)"| T3
        T1 --> K["Freestanding ARMv8.2-A NEON + sdot Kernels · 100% RAM-to-Register Loops, Zero Mid-Kernel Faults"]
        T3 --> K
        T4 --> K
    end
```

</details>

### Five Reasons Dividing MoE Weight Storage Simplifies Custom Assembly

1. **Every Complex Operator Lives 100% Permanently in RAM (`Tier 1: ~6.85 GiB`, estimated)**:
   - Only `7,306,839,639` parameters (`7.31B`, or **`2.57%` of the model** — measured) belong to the always-active shared trunk: Q/KV/O-LoRA attention, `4`-stream `20`-iteration Sinkhorn Hyper-Connections (`hc_mult = 4`, measured), `CSA`/`HCA` token compressors, the `64`-head Walsh-Hadamard Lightning Indexer (`top-512`, measured), router gates, `tid2eid` lookup tables, and the `1` shared expert per layer (`ffn_shexp`).
   - Kept in `Q8_0` and `F32`, that entire shared trunk fits permanently inside `~6.85 GiB` of RAM (estimated; `~3.70 GiB` estimated with optional `Q4_0` shared 2D projections). **None of those complex operators ever touch disk I/O or handle asynchronous page faults** — their assembly routines are pure, linear pointer-to-register math running at LPDDR4X memory speed (`~15` to `20 GB/s`, estimated).
2. **97.43% of the Model Collapses into `11,008` Identical, Self-Contained `5.1875 MiB` Bricks (`Tier 2 -> Tier 3`)**:
   - The remaining `277,025,390,592` parameters (`277.03B`, measured) are `43` layers x `256` routed experts = `11,008` structurally identical SwiGLU blocks, of which only **`6` per layer (`2.34%`, measured)** fire on a token (`13.80B` total active parameters per token — measured).
   - In standard GGUF, a single expert's `w1`, `w3`, and `w2` matrices sit in three separate multi-gigabyte tensors, causing scattered seeks. [`store/pack.py`](08-intellect4-pi5/store/pack.py) repacks each `(layer, expert)` triplet byte-for-byte (`[w1 (IQ1_S) | w3 (IQ1_S) | w2 (IQ2_XXS)]`) into **one contiguous `5,439,488`-byte (`5.1875 MiB` = exact `1,328` x `4 KiB` pages, `0` bytes padding — estimated) [`SUBI4ST`](08-intellect4-pi5/store/FORMAT.md) extent**.
3. **Zero `malloc`, Zero Fragmentation, and `O(1)` Assembly Addressing**:
   - Because all `11,008` (measured) expert bricks have the exact same byte length (`5,439,488` B, estimated), the freestanding engine needs **no dynamic heap allocator and no variable-size eviction logic** in assembly.
   - `engine/cache.S` manages a flat `6.50 GiB` (`1,282`-slot, estimated) `MAP_ANONYMOUS` slab where every slot is `5,439,488` bytes, resolving any `(layer, expert)` NVMe address in one multiply-add (`experts_offset + (layer * 256 + expert) * 5439488`) and transferring misses via `io_uring` + `O_DIRECT` without polluting the Linux page cache or evicting `Tier 1`.
4. **Compute Only Launches on Complete RAM-Resident Bricks (Zero Mid-Kernel I/O Stalls)**:
   - Layers `0..2` (`num_hash_layers = 3`, measured) select their `6` experts from a static `[129280, 6]` `I32` `tid2eid` table (`8.88 MiB` in RAM, measured), letting `uring.S` prefetch all `18` early-layer bricks **before layer `0` even starts**.
   - Layers `3..42` (`40` learned `sqrtsoftplus` layers, measured) submit `io_uring` reads for any of the `6` selected bricks missing from the `1,282`-slot slab **before** evaluating the resident shared expert (`ffn_shexp`), overlapping PCIe NVMe DMA (`~800 MB/s` on PCIe Gen 3 x1, estimated) with Cortex-A76 NEON `sdot` compute. By the time `gemv_iq1_s_q8_1` and `gemv_iq2_xxs_q8_1` run, all `6` bricks sit contiguously in RAM.
5. **Single-Head Compressed Context Isolates Conversation Growth (`Tier 4: ~0.25 GiB`, estimated)**:
   - Standard multi-head KV caches balloon with sequence length and squeeze out weight caches. `INTELLECT-4` shares **`1` `512`-dim KV vector (`K == V`, measured)** compressed via a `128`-token sliding window (`layers 0, 1`), `4:1` CSA (`21` even layers), and `128:1` HCA (`20` odd layers — all measured), keeping the entire `4,096`-token state + `4`-stream mHC scratch inside `~0.25 GiB` (estimated) and leaving `~1.50 GiB` for Linux plus `~0.90 GiB` free safety headroom inside `16.00 GiB` (measured).

| Pi 5 Memory / Storage Tier | Physical Device | Capacity / Footprint | What Lives There & Why It Simplifies Inference |
| --- | --- | ---: | --- |
| **Backing Expert Store** | `1 TB` PCIe x1 NVMe SSD | `~67.76 GB` / `63.11 GiB` (estimated) | Complete [`SUBI4ST`](08-intellect4-pi5/store/FORMAT.md) single-file store (`< 7%` of `1 TB` drive — estimated), SHA-256 verified byte-for-byte against the reference `llama.cpp` oracle GGUF. |
| **Tier 1 — Pinned Shared Trunk** | Pi 5 LPDDR4X RAM | `~6.85 GiB` (estimated) | All `43` layers of attention, Sinkhorn mHC, compressors, Lightning Indexers, routers, `tid2eid`, and shared experts (`7.31B` params — measured). Always hot; zero disk I/O. |
| **Tier 2/3 — Fixed Expert Slab** | NVMe -> LPDDR4X RAM | `6.50 GiB` (`1,282` bricks, estimated) | Uniform `5.1875 MiB` (`1,328`-page, estimated) `(layer, expert)` slots populated via `io_uring` `O_DIRECT`. Worst-case cold token reads `<= 1.31 GiB` (`258` bricks, estimated); decode target `~2.0` to `4.8 s/token` on PCIe Gen 3 x1 (estimated). |
| **Tier 4 — Compressed Context** | LPDDR4X RAM <-> NVMe | `~0.25 GiB` @ `4,096` ctx (estimated) | Single-head SWA + `4:1` CSA + `128:1` HCA + LID caches; `SAVE_KV` / `LOAD_KV` snapshots dump or restore full `4,096`-token state in `< 0.35 s` (estimated). |
| **Kernel + Free Safety Margin** | Pi 5 LPDDR4X RAM | `~2.40 GiB` (`1.50 + 0.90`, estimated) | Linux AArch64 kernel, `io_uring` SQ/CQ rings, and free headroom preventing OOM or swap thrashing inside `16.00 GiB` (measured). |

---

## Closed-Loop Harness Adaptation: Steering Divided Memory from User Behavior

Dividing memory into explicit tiers unlocks something an opaque OS page cache cannot do: **the agent harness can observe live routing and user behavior, then actively reshape which expert bricks and KV states sit in RAM**.

Slow local inference has a distinct physical cadence. Multi-minute model generation phases alternate with tool executions, file reads, and user reading/typing pauses (`Plate V`), while a concentrated subset of `(layer, expert)` bricks recurs across related turns (`Plate VI`):

<p align="center">
  <a href="assets/pi5-phases.png"><img src="assets/pi5-phases.png" width="580" alt="One question, three phases on the Pi 5: 74.36 seconds model-to-tool, 2.09 seconds GitHub lookup, and 217.48 seconds model reply."></a>
</p>

<p align="center">
  <a href="assets/pi5-experts.png"><img src="assets/pi5-experts.png" width="580" alt="Top five layer and expert pairs in rank order across runs, with repeated pairs highlighted in red."></a>
</p>

*Measured Pi 5 execution cadence (`Plate V`, `293.93 s` across `454` positions) and recurring `(layer, expert)` rankings (`Plate VI`, rolling profile estimates). Because routing math (`Tier 1`) and brick residency (`Tier 3`) are decoupled, steering the cache changes latency and SSD reads while keeping greedy logits and token IDs `100%` bit-identical.*

<p align="center">
  <a href="https://mermaid.ink/svg/pako:eNptkltv2kAQRv_KJz9EoJprLo2qqKq5hKAEgoCSh1KhxR5ghdm1dtcBFNLf3jG3VG394tVqdOZ8M_vmhToi7wu8WazX4UIYh6f-WIG_WvMhGP0Ye98tGVwgmJNyqNFCvEptME7L5elnBKGTr4R7GROG24R8DLWOURdx7KNn9Cpx6HALH-2IS16kivR67P1EofAVD0G_yw2CSCR7Sm_rFlrhQRhF1p5a9MgUMgRqRobLDDrjbhaf8DjCQInELjQ3EUrMyTD6YN_sthh9b4isEyqSao6g37m5QlPNpaITvOJXb6uFA3kQiylTy8XqNVqyluGHkrPnGCFXwlGUP5rvxt5TJtzXqSPUByPkYrEl4yPR1geVi0W6zjOrlBgdliJpl2zhLGpbR3bs7fbRD6LZ6cisFPHCkiih1-7C6eSMpU1CxuUxzUQtotRkgVw26guk2YISwb89utEJOLnUk0PR86TR7jfrw1PiX7flMjq1kkWv3ia0SOESm8pfKQ9ujNoviof5j2y1iEEwak54SiU8PQeN7LTWZmkTERISQzO5Qe6O53l5jWwqf_B3GHSDHmt2Rx0eoFaONu68zPPq7z6W8Q1Xjwjd5r-eGexD1PPhrcishIz4Zb95bkGr_RuPaCbS2HnvXCBSpwdbFfK9Mym_Ty9NIqY2pJgbsTpev_8GGPL34Q?bgColor=white"><img src="https://mermaid.ink/svg/pako:eNptkltv2kAQRv_KJz9EoJprLo2qqKq5hKAEgoCSh1KhxR5ghdm1dtcBFNLf3jG3VG394tVqdOZ8M_vmhToi7wu8WazX4UIYh6f-WIG_WvMhGP0Ye98tGVwgmJNyqNFCvEptME7L5elnBKGTr4R7GROG24R8DLWOURdx7KNn9Cpx6HALH-2IS16kivR67P1EofAVD0G_yw2CSCR7Sm_rFlrhQRhF1p5a9MgUMgRqRobLDDrjbhaf8DjCQInELjQ3EUrMyTD6YN_sthh9b4isEyqSao6g37m5QlPNpaITvOJXb6uFA3kQiylTy8XqNVqyluGHkrPnGCFXwlGUP5rvxt5TJtzXqSPUByPkYrEl4yPR1geVi0W6zjOrlBgdliJpl2zhLGpbR3bs7fbRD6LZ6cisFPHCkiih1-7C6eSMpU1CxuUxzUQtotRkgVw26guk2YISwb89utEJOLnUk0PR86TR7jfrw1PiX7flMjq1kkWv3ia0SOESm8pfKQ9ujNoviof5j2y1iEEwak54SiU8PQeN7LTWZmkTERISQzO5Qe6O53l5jWwqf_B3GHSDHmt2Rx0eoFaONu68zPPq7z6W8Q1Xjwjd5r-eGexD1PPhrcishIz4Zb95bkGr_RuPaCbS2HnvXCBSpwdbFfK9Mym_Ty9NIqY2pJgbsTpev_8GGPL34Q?bgColor=white" width="640" alt="How observed routes guide prefetching and cache placement"></a>
</p>

<details>
<summary>View the diagram in GitHub’s Mermaid renderer</summary>

```mermaid
flowchart LR
    BEHAV["User & Agent Behavior · Active File Type, Tool Call, Prompt Mode, Idle Window"] --> HARN["Adaptive Python Harness · Per-Mode Brick Profiles + KV Snapshot Manager"]
    ENG["Freestanding ARM64 Engine · 1,282-Brick Slab + 0.25 GiB KV Tier (estimated)"] -->|"Live Route CSV (layer, pos, e0..e5) + /proc/diskstats Bytes"| HARN
    HARN -->|"1. WARM / PIN top (layer, expert) bricks during tool & user pauses"| DMA["io_uring O_DIRECT · ~800 MB/s PCIe Gen 3 x1 (estimated)"]
    DMA --> ENG
    HARN -->|"2. SAVE_KV / LOAD_KV workspace prefix (< 0.35 s, estimated)"| SNAP["NVMe Context Snapshots · < 0.25 GiB @ 4K ctx (estimated)"]
    SNAP --> ENG
```

</details>

1. **Workflow-Clustered Brick Profiles (`profile_<mode>.json`)**: Extending v1's two-horizon rolling profiler ([`00-engine/inkling2/pi5/live.py`](00-engine/inkling2/pi5/live.py), `256`- and `65,536`-position half-lives — measured), the harness clusters observed `(layer, pos, e0..e5)` traces by user activity (Python RLM coding, shell diagnostics, JSON tool calls, prose Q&A) and pre-stages the matching `(layer, expert)` bricks on mode switch.
2. **Free-Window NVMe Prefetching During Tool Runs and User Think-Time**: While external tools execute or the user reads output and types a follow-up, CPU cores and PCIe Gen 3 x1 bandwidth (`~800 MB/s`, estimated) sit completely idle. Just `2.0 seconds` (estimated) of pause time streams `~300` predicted `5.1875 MiB` (estimated) bricks (`~1.52 GiB`, estimated) into cold slab slots before the next prompt arrives.
3. **Segmented Pinning Inside the `1,282`-Brick Slab**: A `1`-bit protected tier pins the user's highest-hit habitual `(layer, expert)` bricks (`256` to `512` slots = `1.30` to `2.59 GiB`, estimated) so pasting a noisy log cannot flush core syntax and reasoning bricks, while `770` to `1,026` dynamic LRU slots (`3.91` to `5.20 GiB`, estimated) absorb transient misses.
4. **Incremental `tid2eid` Staging and Sub-Second `SAVE_KV` / `LOAD_KV` Swaps**: Tokenizing incoming user text or tool stdout immediately reveals `100%` of layers `0..2` (`3` hash-routed layers, measured) via `tid2eid` before `PROMPT` dispatch, while `LOAD_KV` swaps pre-computed `4,096`-token project prefixes (`< 0.25 GiB`, estimated) from NVMe into `Tier 4` in **`< 0.35 seconds` (estimated)** — bypassing minutes of prompt prefill I/O.

---

## Production Rollout Gates & Tooling ([`08-intellect4-pi5/`](08-intellect4-pi5/PLAN.md))

All v2 components are designed for air-gapped on-Pi verification (one command returning one JSON telemetry report per hardware gate) paired with deterministic tiny-model parity tests under `qemu-aarch64` / ARM64 CI:

| Gate | Tooling & Specs in `08-intellect4-pi5/` | Verification Contract |
| --- | --- | --- |
| **Step 0 — Architecture & Memory Plan** | [`PLAN.md`](08-intellect4-pi5/PLAN.md) | Primary-source verification of `INTELLECT-4` (`43` layers, `284.33B` total / `13.80B` active — measured), converter patches, rejection of incomplete community shard `persadian/DeepSeek-V4-Flash-IQ1_S-XL` (`61.54 GB`, missing layers `35..42` — measured), and `16.00 GiB` tiered RAM budget. |
| **Gate 1 — On-Pi Demand-Paged Baseline** | [`baseline/RUNBOOK.md`](08-intellect4-pi5/baseline/RUNBOOK.md) · [`baseline/build.sh`](08-intellect4-pi5/baseline/build.sh) · [`baseline/measure.py`](08-intellect4-pi5/baseline/measure.py) · [`baseline/run.sh`](08-intellect4-pi5/baseline/run.sh) | Builds pinned CPU-only `llama.cpp` (`165d8a2f`, `armv8.2-a+dotprod`) offline with whole-file prefetch disabled; records greedy token IDs, prompt/decode `s/tok`, major faults, `/proc/diskstats` NVMe read bytes, peak RSS, swap delta, and PCIe link speed into `baseline.json`. |
| **Gate 2 — Converter & `SUBI4ST` Packer** | [`store/FORMAT.md`](08-intellect4-pi5/store/FORMAT.md) · [`store/convert_intellect4.py`](08-intellect4-pi5/store/convert_intellect4.py) · [`store/pack.py`](08-intellect4-pi5/store/pack.py) · [`store/verify.py`](08-intellect4-pi5/store/verify.py) · [`tests/test_store.py`](08-intellect4-pi5/tests/test_store.py) | Converts `INTELLECT-4-BF16` (`rope_parameters["compress"]` YaRN + `BF16`/`MXFP8` expert stacking) and stream-repacks (`<= 64 MiB` buffer — estimated) byte-identical quantized weights into `Tier 1` shared tensors and `11,008` `4 KiB`-aligned `Tier 2` expert bricks with SHA-256 verification. |
| **Gate 3 — Freestanding ARM64 Engine** | `engine/*.S` · [`tests/make_tiny_intellect4.py`](08-intellect4-pi5/tests/make_tiny_intellect4.py) · [`pi/experiment.py`](08-intellect4-pi5/pi/experiment.py) · [`pi/RUNBOOK.md`](08-intellect4-pi5/pi/RUNBOOK.md) | Freestanding static ELF (`0` `libc`, verified via `readelf -d`) implementing `IQ1_S`, `IQ2_XXS`, and `Q8_0` NEON + `sdot` kernels, `20`-step Sinkhorn mHC, SWA/CSA/HCA + Lightning Indexer, `io_uring` `O_DIRECT` slab cache, `SAVE_KV`/`LOAD_KV`, and NumPy kernel tests. Passing requires `100%` greedy token agreement with the reference. |

## INTELLECT-4 on Raspberry Pi 5

**2026-12-20 · 17:29 UTC — Four-layer pilot.** Substrate’s ARM64 engine generated tokens on a 16 GB Raspberry Pi 5 using quantized weights from the first four layers and output head of [Prime Intellect’s BF16 checkpoint](https://huggingface.co/PrimeIntellect/INTELLECT-4-BF16/tree/8864ca58f881f4f9190f45b478aa86d79201d30d). The [store verifier](08-intellect4-pi5/store/verify.py) matched all 104 shared tensors and 3,072 expert slices on the NVMe drive against the GGUF.

The [test harness](08-intellect4-pi5/pi/experiment.py) compared the engine with the pinned `llama.cpp` reference, both running natively on the Pi. On the nine-token prompt (`prompt_swa_9`), the first observed routing difference was at the seventh input token in layer 3. With an F16 key-value (KV) cache, the engine selected expert 208 and the reference selected expert 6. They agreed on the other five experts and the first two generated tokens.

**2026-12-20 · 17:56 UTC — F32 comparison.** The [pilot launcher at `46cbdb0`](https://github.com/HarleyCoops/Substrate/commit/46cbdb0e917e9f934bb8657d632041814088b9ec) confirmed 32-bit KV in both programs. All three F32 cache save and restore checks passed. Each expert set below covers one layer at one token position.

| Native Pi 5 measurement | F16 KV | F32 KV |
| --- | ---: | ---: |
| Short suite, matching token IDs | 3 / 3 | 3 / 3 |
| Default suite, matching token IDs | 18 / 24 | 18 / 24 |
| Default suite, matching expert sets | 185 / 208 | 176 / 208 |
| Fixed 11-token replay, matching expert sets | 43 / 44 | 44 / 44 |
| Replay, engine’s next token | `65802` | `122445` |
| Replay, reference’s next token | `40046` | `65802` |

**The replay recovered the missing expert set, but the third prediction still differed.** The reverse also occurred. On the 18-token prompt, F32 showed routing differences at 12 positions even though all eight generated IDs matched. The default suite lets each program continue with its own predictions. Once those diverge, later routing differences can reflect different input histories. The replay holds the history fixed.

**2026-12-20 · 17:57 UTC — Rollback verified.** All 32 native tests passed. Switching back to F16 reproduced the original short and default token IDs and routing traces exactly.

### Experimental build on the Pi

**20 December 2026 · Four-layer pilot.** Each candidate ran separately from the deployed engine against the native `llama.cpp` reference at matching KV precision. The [default suite](08-intellect4-pi5/pi/experiment.py) requests eight tokens for each of three prompts. It compares 52 positions across four layers, giving 208 expert sets. Only layer 3 uses learned scores to choose the six experts. The full model has 40 such layers.

| Reported by (UTC) | Build | KV | Matching token IDs | Matching expert sets |
| --- | --- | --- | ---: | ---: |
| 17:57 | Deployed (`46cbdb0`) | F16 | 18 / 24 | 185 / 208 |
| 17:57 | Deployed (`46cbdb0`) | F32 | 18 / 24 | 176 / 208 |
| 18:29 | Candidate 01 | F16 | 18 / 24 | 187 / 208 |
| 18:29 | Candidate 01 | F32 | 24 / 24 | 192 / 208 |
| 18:33 | Candidate 02 | F16 | 18 / 24 | 188 / 208 |
| 18:33 | Candidate 02 | F32 | 24 / 24 | 193 / 208 |
| 18:56 | Candidate 03 | F16 | 24 / 24 | 207 / 208 |

**Candidate 02 shows why we measure both outcomes.** On the fixed 11-token replay, all 44 expert sets matched at both precisions. Only F32 matched the next token. On the default F32 suite, every generated token matched despite 15 different expert sets. Identical token histories rule out earlier text divergence as the cause of those 15 differences.

**Candidate 03 remains isolated.** It missed just one expert set with F16, regressed with F32 and failed a compressor test. The investigation traced the test failure to how the compressor reads rotation parameters. The deployed pilot still uses `46cbdb0`.

### Using the disagreement to test a repair

Layers 0–2 look up experts by token ID. Layer 3 is the [first to select experts from learned scores](08-intellect4-pi5/engine/router.S), so it can reveal numerical differences introduced earlier. The differing token gives us a specific decision to investigate. For engine parity, the reference defines the target. For the invoice example, success means catching a duplicate fee while accepting legitimate charges.

On the Pi and under **Cortex-A76 QEMU**, increasing the expert cache from 512 MiB to 2 GiB reduced evictions from 125 to zero. All 129,280 next-token scores stayed byte-identical within each run pair. Raising the Pi’s context limit from 256 to 1,024 also left the scores unchanged. At each KV precision, the assembly engine produced identical score hashes on the Pi and under QEMU. The native Pi and x86-64 reference hashes differed, so the table uses the Pi reference throughout.

The [four-layer pilot launcher](08-intellect4-pi5/pi/RUNBOOK.md#replaying-the-four-layer-pilot) uses F32 KV for both programs and keeps F16 available for comparison. The full 43-layer model needs its own parity test.

To test an engine fix, we use the same replay method as the [proposed personalization experiment](#expert-routing-as-a-controllable-interface-for-personalized-intelligence).

1. Replay `1,2,3,4,5,6,7,8,9,22059,2133` with the pilot weights and fixed KV precision.
2. Vary the NVMe read method, [expert cache residency](08-intellect4-pi5/agent/RUNBOOK.md) and KV restoration one at a time. Compare the bytes read, layer outputs and routing scores to locate the earliest difference.
3. Check the first differing layer against the reference at both KV precisions. Rerun the compressor tests, the default suite and independent prompts before changing the deployed engine.

---

## Early Hardware Proof: Thinking Machines' Inkling 2 Mini (Frozen v1)

Before redesigning the entire runtime into freestanding ARM64 assembly and `SUBI4ST` expert bricks for `INTELLECT-4`, Substrate v1 ([`00-engine/inkling2/pi5/`](00-engine/inkling2/pi5/README.md), frozen baseline) validated local NVMe-backed MoE inference and router observation on the same 16 GB Raspberry Pi 5 + 1 TB Lexar NVMe SSD using [Thinking Machines' `Inkling 2 Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (`10.32 GB` `IQ2_XXS` GGUF — measured):

- **Deterministic cross-platform smoke test (December 15, 2026)**: Two Cortex-A76 CPU workers running [`00-engine/inkling2/pi5/build.sh`](00-engine/inkling2/pi5/build.sh) (custom `llama.cpp` with whole-file prefetch disabled via [`install.py`](00-engine/inkling2/pi5/install.py) and ARM64 `48`-visit recurrent layer scheduling + BPE merges in [`mini_arm64.S`](00-engine/inkling2/snapdragon/mini_arm64.S)) generated ` Ottawa. The` (`[220, 37429, 13, 149917]` — measured) on `"The capital of Canada is"`, matching the Snapdragon X Elite reference token-for-token.
- **Offline multi-turn tool execution**: Paired with [Hermes Agent](https://github.com/NousResearch/hermes-agent) over an SSH tunnel, the Pi completed multi-turn arithmetic (`17 * 23 = 391` and input recall in `assets/pi5-hermes.png`), single-repo push verification (`293.93 s` across `454` evaluated positions — measured), and a two-repository timestamp diff (`728.11 s` across `1,018` positions and `390,912` routed expert selections — measured in [`assets/pi5-github-phases.json`](assets/pi5-github-phases.json)).
- **First closed-loop residency test**: Observing `10` positions on a France prompt ([`assets/pi5-first-run.json`](assets/pi5-first-run.json)) selected `46` of `3,072` physical expert sets under a `128 MiB` `POSIX_FADV_WILLNEED` budget ([`residency.py`](00-engine/inkling2/pi5/residency.py)), covering `21.93%` of Canada selections (measured) with identical routes and tokens (`PASS token and observed route agreement`). Controlled `312`-prompt follow-up traces (`16,866` positions — measured) in [`00-engine/inkling2/e124/`](00-engine/inkling2/e124/README.md) ([`assets/Expert-124.png`](assets/Expert-124.png)) showed `42.395%` pass-aware coverage across repeated layers (`56.249%` in Layer `17` — measured), directly motivating v2's dedicated `O_DIRECT` expert slab.

<details>
<summary>Reproduce the frozen Pi 5 v1 Inkling 2 Mini smoke test & explore earlier platforms</summary>

Place `Inkling-2-Mini-IQ2_XXS.gguf` ([`bartowski/Inkling-2-Mini-GGUF`](https://huggingface.co/bartowski/Inkling-2-Mini-GGUF)) on the Pi's NVMe drive and run from [`00-engine/inkling2/pi5/`](00-engine/inkling2/pi5/README.md):

```bash
set -e
umask 077
model="$HOME/substrate-pi5/Inkling-2-Mini-IQ2_XXS.gguf"
echo "bd4eb9ded7cabdafe9d94051fb75df947a75086f0575e09f69e61971e9029432  $model" | sha256sum -c -
bash build.sh "$HOME/substrate-pi5/bin"
python3 experiment.py --server "$HOME/substrate-pi5/bin/inkling-pi5" --model "$model" --learn --mib 128
```

<p align="center">
  <a href="assets/pi5-transfer.png"><img src="assets/pi5-transfer.png" width="660" alt="Inkling IQ2_XXS at 30% during the SSH transfer to the Pi NVMe"></a>
</p>

- **Pi 5 v1 guide & `systemd` service**: [`00-engine/inkling2/pi5/README.md`](00-engine/inkling2/pi5/README.md) · [Frozen v1 commit](https://github.com/HarleyCoops/Substrate/tree/0623d3b99d165e83fd046dfc883269f6a93b167b) · [Deployed ARM64 build](https://github.com/HarleyCoops/Substrate/actions/runs/49553556723)
- **Layer 17, Expert 124 routing study**: [`00-engine/inkling2/e124/README.md`](00-engine/inkling2/e124/README.md) · [Colab routing notebook](https://colab.research.google.com/github/HarleyCoops/Substrate/blob/main/00-engine/inkling2/e124/Expert124.ipynb)
- **Other platforms in this repo**: [Windows ARM64 + Snapdragon Adreno OpenCL](00-engine/inkling2/snapdragon/README.md) · [Hermes on NVIDIA L4 (`COLAB.md`)](COLAB.md) · [L4 stock comparison (`L4-results.md`)](L4-results.md) · [Freestanding `llm.asm` upstream phases (`01`–`07`, `UPSTREAM.md`)](UPSTREAM.md)

</details>

---

## Credits

Substrate began as a fork of [alesha-pro/llm.asm](https://github.com/alesha-pro/llm.asm) ([`UPSTREAM.md`](UPSTREAM.md)). Following the early Pi 5 v1 NVMe proof on [Thinking Machines' `Inkling 2 Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) with [llama.cpp](https://github.com/ggml-org/llama.cpp) and [Hermes Agent](https://github.com/NousResearch/hermes-agent), Pi 5 v2 ([`08-intellect4-pi5/`](08-intellect4-pi5/PLAN.md)) rebuilds local NVMe-streamed MoE inference from scratch in freestanding ARM64 assembly for [Prime Intellect's `INTELLECT-4`](https://huggingface.co/PrimeIntellect/INTELLECT-4).
