# Substrate

## Recurrent expert routing

[Open the expert mapping notebook in Colab](https://colab.research.google.com/github/HarleyCoops/Substrate/blob/colab/expert-124/00-engine/inkling2/e124/Expert124.ipynb) · [Read the protocol](00-engine/inkling2/e124/README.md)

**Can the execution schedule predict which expert weights to bring into RAM before a request arrives?** Substrate studies this question in Inkling 2 Mini, which visits the same 12 middle layers three times. On a 16 GB Raspberry Pi 5 we noticed Layer 17, Expert 124 recurring during GitHub lookups. On an NVIDIA L4 we tested what changed when we varied the subject, tool descriptions and supplied results.

### One expert across three passes

Across 312 controlled prompts, switching from GitHub pushes to warehouse deliveries changed E124 selection by zero percentage points on the eight matched closing tokens in the primary comparison. Across all input positions, selection varied sharply by pass.

| Layer 17 across 16,866 input positions | Pass 1 | Pass 2 | Pass 3 |
|---|---:|---:|---:|
| E124 selections | 16,866 | 16,866 | 21 |
| Selection rate | 100% | 100% | 0.125% |
| Effective expert count | 17.93 | 25.32 | 70.00 |

Each visit selects eight experts. The effective count measures how widely those selections spread across positions. The same 12 layer–expert pairs had the largest absolute changes from pass 1 to pass 3 in the 52-prompt pilot and the other 260 prompts. All were in layers 15–17.

### Predicting demand before the next request

We ranked experts using only the 52 pilot prompts, then froze the rankings. On the other 260 prompts, we predicted eight IDs per layer visit without reading the new prompt or its routing history.

| Share of actual expert selections covered | Fixed list per layer | Separate list per layer and pass |
|---|---:|---:|
| All 12 repeated layers | 39.566% | 42.395% |
| Layer 17 | 36.834% | 56.249% |

The pass-aware predictor can name more distinct weights across a loop. Its advantage could disappear once we account for loading and eviction. These figures measure prediction coverage. Cache hits, SSD traffic and speed remain unmeasured.

### Two memory policies to test

- **Structural residency** uses a fixed schedule learned from prior traces to anticipate demand by layer and pass.
- **Adaptive residency** updates that schedule using the individual workload and recent routing history.

Compare both under equal RAM and transfer budgets, preserving the model’s routing decisions. Test longer generations, natural workloads, other quantizations and independent runtimes. The current results cover related input templates on one L4 with IQ2_XXS and CUDA fusion disabled. [Replay the study](00-engine/inkling2/e124/README.md#replay-the-full-study).


## Inkling 2 Mini runs on a 16 GB Raspberry Pi 5 without CUDA

We ran Thinking Machines’ [Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) entirely on the Pi’s ARM CPU. Two CPU workers ran a custom build of llama.cpp with handwritten ARM64 assembly. The 10.32 GB quantized model lived on a 1 TB NVMe SSD. No GPU or cloud inference was involved.

[Run it on a Pi 5](https://github.com/HarleyCoops/Substrate/tree/0623d3b99d165e83fd046dfc883269f6a93b167b/00-engine/inkling2/pi5) · [See the build](https://github.com/HarleyCoops/Substrate/blob/0623d3b99d165e83fd046dfc883269f6a93b167b/00-engine/inkling2/pi5/build.sh) · [ARM64 assembly](00-engine/inkling2/snapdragon/mini_arm64.S) · [Snapdragon](#local-inference-on-snapdragon) · [Map every expert in Colab](https://colab.research.google.com/github/HarleyCoops/Substrate/blob/colab/expert-124/00-engine/inkling2/e124/Expert124.ipynb) · [Hermes on Colab](COLAB.md)

![Live Pi server and Hermes session. The model called multiply with 17 and 23, returned 391 and recalled both inputs on the next turn.](assets/pi5-hermes.png)

*The terminal is on the laptop. The model is on the Pi.*

We asked Hermes to multiply 17 by 23. Inkling generated a tool call on the Pi. Hermes executed the multiplication on the laptop and sent the result back through an SSH tunnel over Tailscale. Inkling answered **391**. When we asked “What were the two original inputs?”, Hermes sent the conversation history and Inkling answered **17 and 23**.

### What runs on the Pi

| Component | Implementation |
| --- | --- |
| Model | [IQ2_XXS GGUF](https://huggingface.co/bartowski/Inkling-2-Mini-GGUF) mapped from NVMe. Linux brings file pages into RAM as needed. |
| Custom ARM64 code | [Assembly](00-engine/inkling2/snapdragon/mini_arm64.S) schedules 48 visits to 24 physical layers and handles eligible BPE token merges. The middle 12 layers run three times with separate history for each pass. |
| Inference | [Patched llama.cpp](00-engine/inkling2/patch.py) uses ggml CPU kernels for matrix operations. The Linux build disables CUDA and Vulkan. |
| Serving | A [systemd user service](https://github.com/HarleyCoops/Substrate/tree/0623d3b99d165e83fd046dfc883269f6a93b167b/00-engine/inkling2/pi5#persistent-hermes-conversations-over-tailscale) keeps an authenticated loopback API available after logout. The server reported a 65,536-token context. We tested short requests, leaving full-window operation unverified. |

**Frozen baseline · [Pi 5 v1](https://github.com/HarleyCoops/Substrate/tree/0623d3b99d165e83fd046dfc883269f6a93b167b)** · [ARM64 build and tests](https://github.com/HarleyCoops/Substrate/actions/runs/49571916230) · [Client changes](https://github.com/HarleyCoops/Substrate/pull/14) · [Run data](assets/pi5-github-phases.json)

The deployed executable came from [ARM64 build 49553556723](https://github.com/HarleyCoops/Substrate/actions/runs/49553556723). The frozen revision includes the updated client and tests. The graph patch, router observer and ARM64 assembly match that build. The Pi, Inkling and CodeQL checks passed. An unrelated [Qwen benchmark](https://github.com/HarleyCoops/Substrate/actions/runs/49571916278) stopped during package setup with HTTP 403.

## Two repositories, two tool calls

We asked Inkling which repository had the more recent push, how far apart the pushes were and what commit each pointed to. The Pi generated two calls to the same tool with different arguments. Hermes retrieved the latest visible push event for each repository on the laptop.

| Repository | Returned push time (UTC) | Head on main |
| --- | --- | --- |
| Math-To-Manim | 2026-12-13 16:45:51 | `45fedd8542cac21e04b5f17d3e7b4ea885432737` |
| Substrate | 2026-12-14 13:25:23 | `2c834bc64a2c25ae3c3aaf86ed79b0280caa6f65` |

Inkling reproduced both hashes and timestamps. It identified Substrate as more recent and calculated the gap across midnight correctly, **20 hours, 39 minutes and 32 seconds**. The answer was checked against the events returned during this run. GitHub's event feed can lag.

The four measured intervals totaled **728.11 seconds**, including 3.77 seconds for the GitHub tools. The shared observer counted 1,018 evaluated positions and 448 profile updates. At 48 visits and eight experts per visit, this implies 390,912 selections with repetition.

[Three recorded queries and the final reply](assets/pi5-github-phases.json) · [Frozen v1 runtime card on Hugging Face](https://huggingface.co/HarleyCooper/Substrate-Pi5) · [Expert rankings](#six-observations-of-layer-17-expert-124)

## A GitHub question the model could not answer from its weights

> When did I last push Math-To-Manim?

Inkling selected `github_push`. The laptop queried GitHub for recent push events by the signed-in account. The tool returned the event separately, then Inkling generated this reply on the Pi.

> Last visible push to `refs/heads/main`: **2026-12-13T16:45:51Z UTC** (head `45fedd8542cac21e04b5f17d3e7b4ea885432737`). Events can be delayed.

The branch, UTC timestamp and commit matched the event visible on December 15, 2026. The client explicitly instructed the model to use the push tool and report the branch and UTC time. The earlier client substituted the tool JSON for its answer. Only the second run verified the model's wording.

![The two inference phases took 74.36 and 217.48 seconds. The GitHub call took 2.09 seconds.](assets/pi5-phases.png)

The three measured intervals totaled **293.93 seconds** excluding sampling overhead. The observer counted **454 evaluated positions and 39 profile updates** across the two model intervals. This is one short, successful task. The lookup took about two seconds, while local generation and prompt processing accounted for almost all of the wait.

## First Pi run

![Inkling IQ2_XXS at 30% during the SSH transfer to the Pi NVMe](assets/pi5-transfer.png)

*Transferring the same 10.32 GB GGUF used on Snapdragon to a 1 TB Lexar NVMe SSD. The Pi verified the file checksum before inference.*

On December 15, 2026, two ARM CPU workers completed four short requests on a 16 GB Pi 5. The baseline prompt, “The capital of Canada is”, produced ` Ottawa. The` with token IDs `[220, 37429, 13, 149917]`. Those IDs also matched the earlier Snapdragon run.

## The next question for a month of use

Can the Pi learn which weights to bring into RAM by observing everyday use, without anyone labeling the task? The live service already collects aggregate expert counts. The month-long comparison is planned.

The server reads expert IDs through a private pipe across all 48 visit slots and maintains two rolling horizons: a fast working-set trace with a **256-position half-life** for immediate turn bursts and phase attribution, and a slow monthly trace with a **65,536-position half-life** so a single long prompt cannot erase weeks of observed habits. Both preserve per-pass slot structure (`0..47`) in `rolling.json`, then blend (**30% fast, 70% slow**) onto physical `(layer, expert)` byte spans for page-cache advice. The scores persist across conversations and service restarts. An earlier single-horizon snapshot after the multiplication exchange recorded **420 positions and 24 profile updates**. Those counters measure activity. They cannot tell us whether an answer was correct or whether a page was in RAM when needed.

Over a month, compare ordinary Linux paging, a fixed list of experts and a rolling profile with the same prefetch budget as the fixed list. Record predictions **before** the next request. Track disk reads, page faults and pauses after tool calls. Check answer quality and tool success independently. Repeated system prompts and globally popular experts could explain much of the reuse.

### Six observations of layer 17, expert 124

![Layer 17, expert 124 ranked third, second and first in the three queries, both before and after tool use.](assets/Expert-124.png)

The third query added a second repository. Across all three queries, the same layer and expert pair appeared in every top-five list. These six intervals share a model, tool schema and similar prompts. They cannot tell us whether this expert is generally popular or responds specifically to GitHub requests. The next control is to repeat the measurement with unrelated questions and without tools.

### Repeating the GitHub question

![Ranked layer and expert pairs before and after two GitHub lookups. Four of five pairs recur within each phase.](assets/pi5-experts.png)

Four of the five highest-ranked pairs recurred before the lookup. Four of five also recurred after it. Layer 17, expert 124 appeared in all four lists. The client estimates contributions by subtracting the decayed prior profile from the next snapshot. These are rankings for two closely related requests. Prompt reuse, checkpoint timing and other clients can influence them. Assigning a semantic role to any expert would require further tests.

### What the first routing test showed

After the Canada baseline, we recorded ten positions from “The capital of France is” and ranked physical experts by selections per compressed byte. We repeated the Canada prompt twice, first with tracing and then with tracing plus Linux prefetch hints.

The [saved JSON](assets/pi5-first-run.json) separates the prefetch plan from the checks on the model’s output.

```mermaid
flowchart LR
    R["pi5-first-run.json"] --> P["Plan from France prompt"]
    R --> C["Canada prompt"]
    R --> V["Checks"]
    P --> E["planned_experts · 46 of 3,072"]
    P --> B["budget_mib · 128"]
    P --> A["advised_bytes · 133,087,232"]
    C --> H["selection_coverage · 21.93%"]
    V --> T["same_tokens · true"]
    V --> S["same_routes · true"]
    classDef root fill:#10263a,color:#ffffff,stroke:#10263a
    classDef field fill:#edf3fa,color:#10263a,stroke:#86a6c4
    classDef pass fill:#e1f5eb,color:#104831,stroke:#539779
    class R root
    class E,B,A,H field
    class T,S pass
```

The plan covered **46 of 3,072 physical expert sets (1.50%)**. Those sets accounted for **21.93% of selections** on the Canada prompt. All three Canada runs produced identical token IDs. Both traced runs recorded the same expert IDs in the same order.

This checks that observing and prefetching preserved this output. The prompts share most of their wording and the OS cache was already warm. Coverage counts selections in the plan. We did not measure cache hits, speedup or generalization to unrelated tasks.

[Run summary](assets/pi5-first-run.json) · [Experiment code](https://github.com/HarleyCoops/Substrate/pull/13)

## A harness below the agent

Hermes chooses tools. Inkling’s router chooses experts. A third decision belongs to the machine running the model. **Which expert weights should it try to have in RAM before they are needed?**

A tool call changes the next input when its result enters the conversation. The router may then select a different set of experts. The memory policy can observe those choices directly, without labeling the task as coding, research or conversation. Whether a particular kind of work produces predictable reuse is a hypothesis to test.

```mermaid
flowchart TD
    A["Prompt or tool result"] --> B["Inkling router"]
    B --> C["Eight selected expert IDs"]
    C --> D["Run all selected experts"]
    D --> E["Text or tool call"]
    E -->|Tool result| A
    C --> F["Count selections by layer, pass and expert"]
    F --> G["Rank physical weights by use per byte"]
    G --> H["Advise Linux to prefetch selected file ranges"]
    H -->|Pages available for later computation| D
```

### Why the repeated layers matter

Physical layer 6 runs three times per token. If expert 17 is selected on all three passes, its weights occupy one place in the file. We count three uses against one storage cost. Expert 17 in layer 7 has different weights and its own cost. The attention and convolution histories stay separate across passes.

The IQ2_XXS file used here contains 24 × 128 = **3,072 physical expert sets**. Their gate, up and down projections occupy 8,896,905,216 bytes. The 48 visits select 384 expert instances per token. Adding their compressed sizes gives 1,105,477,632 bytes before reuse. Actual disk traffic depends on the page cache and access pattern.

Profiles can reveal usage patterns even without prompt text. Keep them local.

## Four experiments

| Stage | Question | Evidence |
| --- | --- | --- |
| 1 · Bare metal | How little software does it take to generate a token? | The [original llm.asm project](UPSTREAM.md) boots from UEFI and runs Qwen on physical hardware. Substrate began as a fork. This result belongs to the upstream authors. |
| 2 · Cloud GPU | Can an agent work beside the model on one rented GPU? | [On a Colab L4](COLAB.md), Hermes called a local Inkling server, read a Python file, reproduced a failure, applied an approved patch and passed three tests. The build uses x86-64 assembly and a CUDA kernel with inline PTX. |
| 3 · Snapdragon laptop | Can a 16 GB laptop generate text with weights on an external drive? | **Yes, in a short text test.** The Windows ARM64 server mapped a 10.32 GB IQ2_XXS file from a USB hard drive. The Adreno kernel ran during generation. A cabled SSD is a separate storage comparison. |
| 4 · Raspberry Pi 5 | Can a 16 GB Pi use its attached NVMe SSD and learn what to prefetch? | **Passed on hardware.** The Pi generated the same four tokens with tracing off, tracing on and selective prefetch enabled. [See the run](#first-pi-run). |

## Local inference on Snapdragon

![Substrate on Snapdragon X Elite. ARM64 schedules three passes through the shared core. Adreno computes the SiTU activation.](assets/snapdragon.png)

[Plate II source](assets/snapdragon.tex) · [Run it on Windows ARM64](#run-it-on-windows-arm64)

We asked the same server for the capitals of Canada, France and Canada again. It produced Ottawa, Paris and Ottawa. For the Canada prompt, the CPU activation and Adreno activation runs both emitted `[220, 37429, 13, 149917]`, decoding to ` Ottawa. The`. The four-token limit explains the unfinished sentence.

The original server aborted when multiple CPU workers entered the full-tensor GPU callback. [PR #12](https://github.com/HarleyCoops/Substrate/pull/12) assigns the operation to worker zero. The patched build completed the same Canada request with four workers and logged `MINI_DISPATCH Adreno OpenCL SiTU 1152x8`. This checks the activation path on one prompt. It leaves long conversations and full stock-model parity open.

## What the server does

`inkling-arm64.exe` is a native build of [llama.cpp’s HTTP server](https://github.com/ggml-org/llama.cpp/tree/0f8f3d7b93ffb4db5b0ab5b159fe94b13d6593c9/tools/server) with the changes below. The executable contains the inference code. The separate GGUF file contains the trained model. PowerShell starts the server on `127.0.0.1:8080` so a local client can send prompts and receive generated text without a hosted model API.

```mermaid
flowchart TD
    client["Local client"] -->|Prompt| server["Windows ARM64 server"]
    disk["External drive · GGUF"] -->|Pages read on demand| ram["Windows file cache in shared RAM"]
    ram -->|Weights| cpu["Oryon CPU · attention, routing and matrix products"]
    server -->|Token IDs and layer schedule| cpu
    cpu -->|Eligible gate and up values| gpu["Adreno X1-85 · OpenCL SiTU"]
    gpu -->|9,216 activation values| cpu
    cpu -->|Logits| server
    server -->|Generated text| client
```

The CPU runs the main model graph. Adreno handles one operation during single-token decoding. Windows, the Qualcomm driver and llama.cpp remain part of the system. The Hexagon NPU is unused.

## Run it on Windows ARM64

Use the [patched Windows build](https://github.com/HarleyCoops/Substrate/actions/runs/49547364877) or build the [PR #12 source](https://github.com/HarleyCoops/Substrate/tree/f4d119a4c4c36f5bb02963f2a05915d11a79119e). From the repository root, open PowerShell 7 with the [build prerequisites](00-engine/inkling2/snapdragon/README.md) installed. Change the drive letter to match your external volume. The [download script](00-engine/inkling2/snapdragon/download.ps1) resumes interrupted transfers and verifies SHA-256 before the launcher opens the 10.3 GB IQ2_XXS model.

```powershell
Set-Location .\00-engine\inkling2\snapdragon
.\build.ps1
$model = .\download.ps1 -Directory D:\Substrate
.\build\serve.ps1 -Model $model
```

If you already have the [prebuilt ARM64 server](https://github.com/HarleyCoops/Substrate/actions/runs/49547364877), extract the artifact into the `build` folder and skip `build.ps1`. Keep the drive connected while the server runs.

In a second PowerShell window, wait for health status `ok` before sending the first request.

```powershell
Invoke-RestMethod http://127.0.0.1:8080/health
$body = @{ prompt = "The capital of Canada is"; n_predict = 8; temperature = 0; cache_prompt = $false } | ConvertTo-Json
(Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8080/completion -ContentType application/json -Body $body).content
```

Look for `MINI_DISPATCH Adreno OpenCL SiTU 1152x8` in the server window. The message appears after the first successful GPU computation. A healthy server alone does not establish GPU use. Stop with Ctrl+C. To compare the upstream CPU activation, restart with `-CpuOnly`. The ARM64 assembly stays active in both modes.

## Custom code for local inference

### 1. Schedule the same weights with separate history

Inkling revisits its middle 12 layers three times at the same token position. **The weights are shared. The history is separate.** For example, the model reads layer 6's weights three times, but those visits use cache slots 6, 24 and 36.

| Execution order | Physical layers | KV and convolution slots | Visits |
| --- | --- | --- | ---: |
| Prelude | 0–5 | 0–5 | 6 |
| Core, first pass | 6–17 | 6–17 | 12 |
| Core, second pass | 6–17 | 24–35 | 12 |
| Core, third pass | 6–17 | 36–47 | 12 |
| Final layers | 18–23 | 18–23 | 6 |

[`mini_schedule`](00-engine/inkling2/snapdragon/mini_arm64.S) emits a 12-byte record for each visit. The first instruction below stores the physical layer and cache slot as a pair. The next stores the pass number.

```asm
stp w5, w8, [x0]
str w6, [x0, #8]
add x0, x0, #12
```

[The graph patch](00-engine/inkling2/patch.py) consumes the records when it builds the graph. On each repeat it restores the prelude state and mixes in a gated message from the previous pass. The layer order stays the same across token positions. llama.cpp manages the actual caches.

### 2. Merge token pairs on Oryon

[`mini_merge`](00-engine/inkling2/snapdragon/mini_arm64.S) scans eligible byte-pair encoding segments of 2–512 symbols. It skips negative ranks, chooses the leftmost pair with the lowest valid rank, combines its byte lengths and compacts both arrays. The C++ caller recomputes adjacent ranks. Unicode splitting, vocabulary lookup, special tokens and the fallback path remain upstream.

### 3. Compute the expert activation on Adreno

Inkling selects eight of 128 experts. Each selected expert contributes 1,152 channels. [The graph integration](00-engine/inkling2/snapdragon/install.py) registers a custom operation when both inputs match the required float32 shape and strides. [The callback](00-engine/inkling2/snapdragon/dispatch.hpp) passes the model’s activation parameters to [the OpenCL kernel](00-engine/inkling2/snapdragon/adreno.hpp).

```c
float g=gate[i], u=up[i];
float act=beta*tanh(g*(1.0f/beta));
float lin=lb>0.0f ? lb*tanh(u*(1.0f/lb)) : u;
out[i]=(act*(1.0f/(1.0f+exp(-g))))*lin;
```

The host packs the two input views, writes them to OpenCL buffers, launches 72 groups of 128 work items and reads back 9,216 results. These transfers are synchronous. If the driver or kernel fails, the callback uses a scalar CPU calculation. Other shapes use the original llama.cpp graph.

### 4. Leave weights on the external volume

[The launcher](00-engine/inkling2/snapdragon/serve.ps1) requests memory mapping, disables warmup and weight repacking, and uses one 2,048-token slot. [The loader patch](00-engine/inkling2/snapdragon/install.py) suppresses whole-file prefetch when `MINI_DEMAND_PAGE` is set. Windows decides which mapped pages stay in RAM. Substrate does not yet track expert popularity or manage its own cache.

Choosing eight experts saves computation. It does not guarantee that only eight experts’ worth of data will be read. A different set can be selected at every layer and pass. If frequently used pages are evicted, the model has to wait for the drive.

## Verification

| Test | Result |
| --- | --- |
| [Windows ARM64 build](https://github.com/HarleyCoops/Substrate/actions/runs/49547364877) | Cross-compiled for Windows ARM64. The executable reported Clang 19.1.5 and llama.cpp commit `0f8f3d7` on the X Elite. |
| [Assembly tests](00-engine/inkling2/test.c) | Layer and slot checks passed, along with 10,000 randomized BPE merge cases. |
| [Adreno test](00-engine/inkling2/snapdragon/check_adreno.cpp) | 64 GPU launches across two input layouts. All 589,824 outputs passed the scalar tolerance check. |
| [External storage test](00-engine/inkling2/snapdragon/drive.cpp) | 64 uncached 4 MiB reads per pattern on one drive. Sequential reads averaged 60 MB/s and scattered reads averaged 73 MB/s. These are storage measurements only. |

## Run it in Colab

[Open the routing study](https://colab.research.google.com/github/HarleyCoops/Substrate/blob/colab/expert-124/00-engine/inkling2/e124/Expert124.ipynb) to map expert selection. Use the separate agent notebook below for interactive Hermes tasks.

[Open the agent notebook](https://colab.research.google.com/github/HarleyCoops/Substrate/blob/main/00-engine/inkling2/v2/Agent.ipynb) · [Read the full Colab guide](COLAB.md)

The original Linux build uses x86-64 assembly and CUDA with inline NVIDIA PTX. Its 65,536-token server supports the Hermes Agent exercise. The local Windows launcher starts with a smaller context for direct inference tests.

## What happened on the L4

Hermes read a Python function, reproduced an ordering bug, applied the permitted repair and passed three tests. [The trace](COLAB.md#what-happened-on-the-l4) and [stock comparison](L4-results.md) cover the NVIDIA build only.

## Credits

Substrate is a fork of [alesha-pro/llm.asm](https://github.com/alesha-pro/llm.asm). The [original project](UPSTREAM.md) explores bare-metal inference. This fork specializes parts of [llama.cpp](https://github.com/ggml-org/llama.cpp) for [Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) and connects the Pi and Colab builds to [Hermes Agent](https://github.com/NousResearch/hermes-agent).
