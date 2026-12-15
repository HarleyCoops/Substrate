# Substrate

## Inkling 2 Mini on a 16 GB Raspberry Pi 5

Substrate runs [Thinking Machines’ Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) on **two ARM CPU workers with a 10.32 GB model stored on a 1 TB NVMe SSD**. The Pi runs Linux and a custom build of llama.cpp with handwritten ARM64 assembly. All text generation happens on the Pi, without CUDA, GPU offload or a cloud inference service.

[Run it on a Pi 5](00-engine/inkling2/pi5/README.md) · [Get the IQ2_XXS weights](https://huggingface.co/bartowski/Inkling-2-Mini-GGUF) · [Inspect the build](00-engine/inkling2/pi5/build.sh) · [Hugging Face companion](https://huggingface.co/HarleyCooper/Substrate-Pi5)

![Live Pi server and Hermes session. The model called multiply with 17 and 23, returned 391 and recalled both inputs on the next turn.](assets/pi5-hermes.png)

*The terminal is on the laptop. The model is on the Pi.*

We asked Hermes to multiply 17 by 23. Inkling generated a tool call on the Pi. Hermes executed the multiplication on the laptop and sent the result back through an SSH tunnel over Tailscale. Inkling answered **391**. When we asked “What were the two original inputs?”, Hermes sent the conversation history and Inkling answered **17 and 23**.

## How inference works on the Pi

### Weights on NVMe

![Inkling IQ2_XXS at 30% during the SSH transfer to the Pi NVMe](assets/pi5-transfer.png)

*Transferring the same 10.32 GB GGUF used on Snapdragon to a 1 TB Lexar NVMe SSD. The Pi verified the file checksum before inference.*

The [server](00-engine/inkling2/pi5/live.py) memory-maps the GGUF file and skips the initial warmup and weight repacking. A [loader patch](00-engine/inkling2/pi5/install.py) disables the initial whole-file prefetch for this run. When the CPU needs a page that is absent from RAM, Linux reads it from the SSD. Later requests can reuse cached pages until Linux reclaims them.

That distinction matters on a 16 GB machine. The model competes for RAM with the operating system, conversation history and working buffers. The file size alone tells us little about how much data the Pi reads during a particular answer.

### What we customized

| Part of inference | Implementation |
| --- | --- |
| Tokenization | [Handwritten ARM64 routines](00-engine/inkling2/snapdragon/mini_arm64.S) merge eligible byte-pair encoding tokens. llama.cpp handles the rest of tokenization. |
| Layer execution | The [graph patch](00-engine/inkling2/patch.py) uses an ARM64 schedule for 48 visits to 24 physical layers. Layers 0–5 run once, 6–17 run three times, and 18–23 run once. Each pass through the middle layers reuses their weights and has its own attention history. |
| Model computation | The [Linux build](00-engine/inkling2/pi5/build.sh) uses ggml CPU kernels for matrix operations. It disables CUDA and Vulkan. |
| Expert selection | A [router observer](00-engine/inkling2/pi5/router.hpp) records the eight expert IDs selected at each visit. A separate process reads the records through a private pipe. |
| Serving | A [systemd user service](00-engine/inkling2/pi5/substrate-inkling.service) keeps an authenticated API on the Pi’s loopback interface. The server advertised a 65,536-token context. We tested short requests. |

### First Pi run

On December 15, 2026, two ARM CPU workers completed four short requests on a 16 GB Pi 5. The baseline prompt, “The capital of Canada is”, produced ` Ottawa. The` with token IDs `[220, 37429, 13, 149917]`. Those IDs also matched the earlier Snapdragon run.

To reproduce the short test, place `Inkling-2-Mini-IQ2_XXS.gguf` on the Pi’s NVMe volume. From [the Pi source directory](00-engine/inkling2/pi5/README.md#install-in-a-private-directory), run the following on 64-bit Linux with Git, CMake, Python 3 and a C++17 toolchain.

```bash
set -e
umask 077
model="$HOME/substrate-pi5/Inkling-2-Mini-IQ2_XXS.gguf"
echo "bd4eb9ded7cabdafe9d94051fb75df947a75086f0575e09f69e61971e9029432  $model" | sha256sum -c -
bash build.sh "$HOME/substrate-pi5/bin"
python3 experiment.py --server "$HOME/substrate-pi5/bin/inkling-pi5" --model "$model" --learn --mib 128
```

[Set up persistent Hermes conversations over Tailscale](00-engine/inkling2/pi5/README.md#persistent-hermes-conversations-over-tailscale) · [Run a local endpoint without observation](00-engine/inkling2/pi5/README.md#keep-a-local-endpoint-running-without-the-observer) · [Frozen Pi v1 source](https://github.com/HarleyCoops/Substrate/tree/0623d3b99d165e83fd046dfc883269f6a93b167b) · [Deployed ARM64 build](https://github.com/HarleyCoops/Substrate/actions/runs/49553556723)

## Two repositories, two tool calls

We asked Inkling which repository had the more recent push, how far apart the pushes were and what commit each pointed to. The Pi generated two calls to the same tool with different arguments. Hermes retrieved the latest visible push event for each repository on the laptop.

| Repository | Returned push time (UTC) | Head on main |
| --- | --- | --- |
| Math-To-Manim | 2026-12-13 16:45:51 | `45fedd8542cac21e04b5f17d3e7b4ea885432737` |
| Substrate | 2026-12-14 13:25:23 | `2c834bc64a2c25ae3c3aaf86ed79b0280caa6f65` |

Inkling reproduced both hashes and timestamps. It identified Substrate as more recent and calculated the gap across midnight correctly, **20 hours, 39 minutes and 32 seconds**. The answer was checked against the events returned during this run. GitHub's event feed can lag.

The four measured intervals totaled **728.11 seconds**, including 3.77 seconds for the GitHub tools. The shared observer counted 1,018 evaluated positions and 448 profile updates. At 48 visits and eight experts per visit, this implies 390,912 selections with repetition.

[Three recorded queries and the final reply](assets/pi5-github-phases.json) · [Frozen v1 runtime card on Hugging Face](https://huggingface.co/HarleyCooper/Substrate-Pi5) · [Expert rankings](#six-observations-of-layer-17-expert-124)

<details>
<summary>How we checked the single-repository answer</summary>

> When did I last push Math-To-Manim?

Inkling selected `github_push`. The laptop queried GitHub for recent push events by the signed-in account. The tool returned the event separately, then Inkling generated this reply on the Pi.

> Last visible push to `refs/heads/main`: **2026-12-13T16:45:51Z UTC** (head `45fedd8542cac21e04b5f17d3e7b4ea885432737`). Events can be delayed.

The branch, UTC timestamp and commit matched the event visible on December 15, 2026. The client explicitly instructed the model to use the push tool and report the branch and UTC time. The earlier client substituted the tool JSON for its answer. Only the second run verified the model's wording.

![The two inference phases took 74.36 and 217.48 seconds. The GitHub call took 2.09 seconds.](assets/pi5-phases.png)

The three measured intervals totaled **293.93 seconds** excluding sampling overhead. The observer counted **454 evaluated positions and 39 profile updates** across the two model intervals. This is one short, successful task. The lookup took about two seconds, while local generation and prompt processing accounted for almost all of the wait.

</details>

## Observing expert activations

The Pi can answer a question and record which experts it used along the way. We observe **router selections**. The trace identifies which weights the model requested. It cannot tell us what an expert means, whether its pages were already in RAM or whether the answer was correct.

### The feedback loop running today

1. **Observe.** For each evaluated position, record 48 layer visits and eight selected IDs per visit. Keep the three passes distinct. Cached positions that skip computation produce no observations.
2. **Update.** The [live service](00-engine/inkling2/pi5/live.py) maintains two rolling profiles with half-lives of 256 and 65,536 evaluated positions. It saves them across conversations and restarts. Clients of the same server share the profile.
3. **Plan.** Blend 30% of the fast profile with 70% of the slow profile. Combine visits that refer to the same physical weights. The [planner](00-engine/inkling2/pi5/residency.py) ranks experts by estimated demand per compressed byte and locates their projections in the GGUF.
4. **Advise Linux.** Under a 128 MiB advice budget, issue `POSIX_FADV_WILLNEED` hints for selected file ranges when enough memory is available. Linux decides which pages to load and retain. The model weights and routing decisions remain unchanged by the planner.

In the [first placement test](assets/pi5-first-run.json), ten positions from a France prompt yielded a plan for **46 of 3,072 physical expert sets**. Those sets covered **21.93%** of selections on the Canada prompt. The baseline, observed and prefetched runs produced the same four token IDs. Both traced runs agreed on expert order. The prompts shared wording and the cache was warm, so this test establishes output agreement only for that example.

### Six observations of Layer 17, Expert 124

![Layer 17, expert 124 ranked third, second and first in the three queries, both before and after tool use.](assets/Expert-124.png)

In [three GitHub queries](assets/pi5-github-phases.json), the same layer–expert pair appeared in the top five before and after each lookup. The original Pi rankings pooled passes. We wanted to know whether the subject of the question or the pass through the layer better predicted that pattern.

## Does the subject or the pass predict expert selection?

[Run the routing notebook in Colab](https://colab.research.google.com/github/HarleyCoops/Substrate/blob/main/00-engine/inkling2/e124/Expert124.ipynb) · [Read the protocol](00-engine/inkling2/e124/README.md) · [Download the replay archive](https://huggingface.co/HarleyCooper/Substrate-Pi5/resolve/main/results/e124/Substrate-E124-replay.zip)

We traced **312 controlled prompts on an NVIDIA L4** using the same IQ2_XXS checkpoint with CUDA fusion disabled. Switching from GitHub pushes to warehouse deliveries produced a zero percentage point difference in E124 selection on the eight matched closing tokens in the primary comparison. Across all input positions, the pass through Layer 17 made a much larger difference.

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

![All 12 repeated layers across three passes. The fourth panel shows changes in expert selection frequency between passes one and three.](https://huggingface.co/HarleyCooper/Substrate-Pi5/resolve/53b5edf3e88c6c02830946464dd9533fcd320f04/images/e124/expert-map.png)

### Can the Pi use this to reduce SSD reads?

The current Pi planner combines the passes before advising Linux. The next experiment will keep them separate and compare three policies under equal RAM and transfer budgets.

| Policy | What determines which weights to keep? |
| --- | --- |
| Baseline | Ordinary Linux demand paging, without explicit prefetch hints |
| Structural residency | A fixed schedule learned from prior traces, indexed by layer and pass |
| Adaptive residency | The schedule plus recent selections from the running workload |

Record predictions before each request. Count bytes read from NVMe, major page faults and evictions. Measure time to first token and pauses after tool calls. Check the generated tokens and expert selections against the baseline. Repeat across longer generations, unrelated workloads, quantizations and independent runtimes.

The open question is whether anticipating a pass saves more I/O than changing the resident set costs. [Replay the prediction study](00-engine/inkling2/e124/README.md#replay-the-full-study).

## Other platforms

Substrate began as a fork of [llm.asm](UPSTREAM.md). The original authors demonstrated bare-metal inference. We first adapted the approach to a rented NVIDIA GPU, then to a Snapdragon laptop with external storage and finally to the Pi.

[Hermes on an NVIDIA L4](COLAB.md) · [Windows ARM64 and Adreno](00-engine/inkling2/snapdragon/) · [NVIDIA measurements](L4-results.md)

<details>
<summary>Snapdragon implementation, setup and verification</summary>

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

[The launcher](00-engine/inkling2/snapdragon/serve.ps1) requests memory mapping, disables warmup and weight repacking, and uses one 2,048-token slot. [The loader patch](00-engine/inkling2/snapdragon/install.py) suppresses whole-file prefetch when `MINI_DEMAND_PAGE` is set. Windows decides which mapped pages stay in RAM. The Windows launcher leaves page replacement to the operating system.

Choosing eight experts saves computation. It does not guarantee that only eight experts’ worth of data will be read. A different set can be selected at every layer and pass. If frequently used pages are evicted, the model has to wait for the drive.

## Verification

| Test | Result |
| --- | --- |
| [Windows ARM64 build](https://github.com/HarleyCoops/Substrate/actions/runs/49547364877) | Cross-compiled for Windows ARM64. The executable reported Clang 19.1.5 and llama.cpp commit `0f8f3d7` on the X Elite. |
| [Assembly tests](00-engine/inkling2/test.c) | Layer and slot checks passed, along with 10,000 randomized BPE merge cases. |
| [Adreno test](00-engine/inkling2/snapdragon/check_adreno.cpp) | 64 GPU launches across two input layouts. All 589,824 outputs passed the scalar tolerance check. |
| [External storage test](00-engine/inkling2/snapdragon/drive.cpp) | 64 uncached 4 MiB reads per pattern on one drive. Sequential reads averaged 60 MB/s and scattered reads averaged 73 MB/s. These are storage measurements only. |

</details>

## Run it in Colab

[Open the routing study](https://colab.research.google.com/github/HarleyCoops/Substrate/blob/main/00-engine/inkling2/e124/Expert124.ipynb) to map expert selection. Use the separate agent notebook below for interactive Hermes tasks.

[Open the agent notebook](https://colab.research.google.com/github/HarleyCoops/Substrate/blob/main/00-engine/inkling2/v2/Agent.ipynb) · [Read the full Colab guide](COLAB.md)

The original Linux build uses x86-64 assembly and CUDA with inline NVIDIA PTX. Its 65,536-token server supports the Hermes Agent exercise. The local Windows launcher starts with a smaller context for direct inference tests.

## What happened on the L4

Hermes read a Python function, reproduced an ordering bug, applied the permitted repair and passed three tests. [The trace](COLAB.md#what-happened-on-the-l4) and [stock comparison](L4-results.md) cover the NVIDIA build only.

## Credits

Substrate is a fork of [alesha-pro/llm.asm](https://github.com/alesha-pro/llm.asm). The [original project](UPSTREAM.md) explores bare-metal inference. This fork specializes parts of [llama.cpp](https://github.com/ggml-org/llama.cpp) for [Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) and connects the Pi and Colab builds to [Hermes Agent](https://github.com/NousResearch/hermes-agent).
