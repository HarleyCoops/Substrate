# Substrate

![Substrate on Snapdragon X Elite. ARM64 schedules three passes through the shared core. Adreno computes the SiTU activation.](assets/snapdragon.png)

**Can a 16 GB Snapdragon laptop run Inkling 2 Mini with its weights on an external drive?** Substrate explores that question with a native Windows ARM64 server, handwritten assembly for Qualcomm’s Oryon CPU and a custom OpenCL kernel for the Adreno GPU.

[Windows setup](00-engine/inkling2/snapdragon/README.md) · [ARM64 assembly](00-engine/inkling2/snapdragon/mini_arm64.S) · [Adreno kernel](00-engine/inkling2/snapdragon/adreno.hpp) · [Colab and Hermes](COLAB.md) · [Plate II source](assets/snapdragon.tex)

> **Status** — The ARM64 server builds and runs `--version` on a Snapdragon X Elite X1E-84-100. The assembly tests and isolated Adreno kernel tests pass. Full text generation from an external GGUF and token agreement with the reference build still need verification on this device.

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

From the repository root, open PowerShell 7 with the [build prerequisites](00-engine/inkling2/snapdragon/README.md) installed. Change the drive letter to match your external volume. The [download script](00-engine/inkling2/snapdragon/download.ps1) resumes interrupted transfers and verifies SHA-256 before the launcher opens the 10.3 GB IQ2_XXS model.

```powershell
Set-Location .\00-engine\inkling2\snapdragon
.\build.ps1
$model = .\download.ps1 -Directory D:\Substrate
.\build\serve.ps1 -Model $model
```

If you already have the [prebuilt ARM64 server](https://github.com/HarleyCoops/Substrate/actions/runs/49541887430), extract the artifact into the `build` folder and skip `build.ps1`. Keep the drive connected while the server runs.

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
| [Windows ARM64 build](https://github.com/HarleyCoops/Substrate/actions/runs/49541887430) | Cross-compiled for Windows ARM64. The executable reported Clang 19.1.5 and llama.cpp commit `0f8f3d7` on the X Elite. |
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
