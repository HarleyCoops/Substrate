# Substrate

![Substrate on Snapdragon X Elite. ARM64 schedules three passes through the shared core. Adreno computes the SiTU activation.](assets/snapdragon.png)

**Can an inference engine learn which parts of a model to keep close to the processor?** On a 16 GB Raspberry Pi 5, Substrate ran Inkling 2 Mini from NVMe and used the model’s own routing decisions to choose what to prefetch. A plan built from one short prompt covered **21.93% of expert selections** on a second, closely related prompt.

[Snapdragon setup](#run-it-on-windows-arm64) · [Colab and Hermes](COLAB.md) · [Pi 5 experiment](https://github.com/HarleyCoops/Substrate/pull/13) · [ARM64 source](00-engine/inkling2/snapdragon/mini_arm64.S) · [Plate II source](assets/snapdragon.tex)

## Four experiments

| Stage | Question | Evidence |
| --- | --- | --- |
| 1 · Bare metal | How little software does it take to generate a token? | The [original llm.asm project](UPSTREAM.md) boots from UEFI and runs Qwen on physical hardware. Substrate began as a fork. This result belongs to the upstream authors. |
| 2 · Cloud GPU | Can an agent work beside the model on one rented GPU? | [On a Colab L4](COLAB.md), Hermes called a local Inkling server, read a Python file, reproduced a failure, applied an approved patch and passed three tests. The build uses x86-64 assembly and a CUDA kernel with inline PTX. |
| 3 · Snapdragon laptop | Can a 16 GB laptop generate text with weights on an external drive? | **Yes, in a short text test.** The Windows ARM64 server mapped a 10.32 GB IQ2_XXS file from a USB hard drive. The Adreno kernel ran during generation. A cabled SSD is a separate storage comparison. |
| 4 · Raspberry Pi 5 | Can a 16 GB Pi use its attached NVMe SSD and learn what to prefetch? | **Passed on hardware.** The Pi generated the same four tokens with tracing off, tracing on and selective prefetch enabled. [See the run](#first-pi-run). |

## First Pi run

![Inkling IQ2_XXS at 30% during the SSH transfer to the Pi NVMe](assets/pi5-transfer.png)

*Transferring the same 10.32 GB GGUF used on Snapdragon to a 1 TB Lexar NVMe SSD. The Pi verified the file checksum before inference.*

On December 15, 2026, two ARM CPU workers completed four short requests on a 16 GB Pi 5. The baseline prompt, “The capital of Canada is”, produced ` Ottawa. The` with token IDs `[220, 37429, 13, 149917]`. Those IDs also matched the earlier Snapdragon run.

We then recorded ten positions from “The capital of France is” and ranked physical experts by selections per compressed byte. We repeated the Canada prompt twice, first with tracing and then with tracing plus Linux prefetch hints.

| Measurement | Result |
| --- | --- |
| Physical experts chosen | 46 of 3,072 (1.50%) |
| File ranges advised | 133,087,232 bytes within a 128 MiB budget |
| Canada selections covered by the France plan | 21.93% |
| Greedy token IDs | Identical in all three Canada runs |
| Recorded expert IDs and order | Identical in both traced Canada runs |

This checks that observing and prefetching preserved this output. The prompts share most of their wording and the OS cache was already warm. Coverage counts selections in the plan. We did not measure cache hits, speedup or generalization to unrelated tasks.

[Run summary](assets/pi5-first-run.json) · [Experiment code](https://github.com/HarleyCoops/Substrate/pull/13)

### Keeping the Pi running

The [persistent Linux service](https://github.com/HarleyCoops/Substrate/tree/a1e42c3d5e796601194021fcb6bb1e4b461e63ec/00-engine/inkling2/pi5#persistent-hermes-conversations-over-tailscale) passed its startup check on the same Pi. It reported a **65,536-token context**, reproduced the four Ottawa token IDs and recorded two profile updates. This verifies a short generation at the configured context capacity. A full 65,536-token conversation remains untested.

The Pi reads expert IDs from a private pipe and saves aggregate scores between chats. Every 256 newly evaluated positions halve the influence of earlier observations. The server uses those scores to refresh its Linux page-cache hints and reloads the profile on restart. The half-life is an experimental setting. No model weights change.

Hermes runs on the laptop and connects through an SSH tunnel over Tailscale. The authenticated model endpoint listens only on Pi loopback. Closing the client leaves the systemd user service running. The profile is shared by all conversations on that server.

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

### How to test the idea

1. **Establish a baseline.** Generate a short greedy completion on the Pi with tracing off. Save the token IDs and confirm the model runs entirely on the device.
2. **Observe the router.** Record the eight selected IDs after top-k selection. Keep the visit slot so each pass can be studied separately. Map visits back to physical layers before assigning memory.
3. **Learn from an earlier request.** Rank experts by observed selections per byte. Within a 128 MiB starting budget, request the corresponding pages from the kernel. The SSD remains the source of truth. Linux may evict pages at any time.
4. **Test a different request.** Compare ordinary execution, observation alone and observation with prefetch. Require identical greedy token IDs across all three and identical recorded routes across the two instrumented runs. Report what fraction of later selections the plan covered. Coverage does not measure cache hits.
5. **Evaluate the user experience.** In a later agent trial, compare time to first useful output, pauses after tool calls, successful tasks, page faults and memory pressure. Vary run order and include an equally sized static policy. Keep a policy only if it helps on unseen work without breaking output or tool behavior.

The [Pi prototype](https://github.com/HarleyCoops/Substrate/pull/13) tests steps 1–4. It leaves routing, model parameters and tool permissions unchanged. Profiles can reveal usage patterns even without prompt text. Keep them local.

## Local inference on Snapdragon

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

[Open the agent notebook](https://colab.research.google.com/github/HarleyCoops/Substrate/blob/main/00-engine/inkling2/v2/Agent.ipynb) · [Read the full Colab guide](COLAB.md)

The original Linux build uses x86-64 assembly and CUDA with inline NVIDIA PTX. Its 65,536-token server supports the Hermes Agent exercise. The local Windows launcher starts with a smaller context for direct inference tests.

## What happened on the L4

Hermes read a Python function, reproduced an ordering bug, applied the permitted repair and passed three tests. [The trace](COLAB.md#what-happened-on-the-l4) and [stock comparison](L4-results.md) cover the NVIDIA build only.

## Credits

Substrate is a fork of [alesha-pro/llm.asm](https://github.com/alesha-pro/llm.asm). The [original project](UPSTREAM.md) explores bare-metal inference. This fork specializes parts of [llama.cpp](https://github.com/ggml-org/llama.cpp) for [Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) and connects the Colab build to [Hermes Agent](https://github.com/NousResearch/hermes-agent).
