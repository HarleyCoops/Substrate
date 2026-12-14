# Substrate

![Substrate — From handwritten assembly to autonomous agents. Inkling’s three-pass schedule and SiTU equation alongside x86-64 and NVIDIA PTX instructions, followed by the Hermes repair trace.](assets/substrate-social.png)

**[Run Substrate in Google Colab →](https://colab.research.google.com/github/HarleyCoops/Substrate/blob/main/00-engine/inkling2/v2/Agent.ipynb)** · [Setup guide](#run-it-in-colab) · [x86-64 assembly](00-engine/inkling2/mini.S) · [CUDA and PTX](00-engine/inkling2/mini_situ.cuh)

Substrate runs **Inkling 2 Mini and Hermes Agent on one rented NVIDIA L4**. The notebook builds a specialized version of llama.cpp, loads the model and connects Hermes to it over localhost. The model generates tool calls. Hermes executes them in the same Linux VM and sends the results back to the model. You need Colab compute, but no hosted inference API key.

In the first exercise, a Python function removes duplicates but sorts the result. Hermes reads the file, sees why `[3, 1, 3, 2]` became `[1, 2, 3]` instead of `[3, 1, 2]`, applies the one permitted patch and runs the tests again. **All three tests passed on the L4.**

## What we changed in llama.cpp

Inkling already runs in [upstream llama.cpp](https://github.com/ggml-org/llama.cpp/tree/0f8f3d7b93ffb4db5b0ab5b159fe94b13d6593c9). Substrate builds that revision twice so you can check the custom build against the original. Handwritten x86-64 assembly schedules the repeated layers and merges eligible token pairs. A CUDA kernel with inline NVIDIA PTX computes the gated activation for eight selected experts during single-token decoding.

## 24 sets of weights, 48 layer visits

Inkling revisits its middle 12 layers three times at the same token position. **The weights are shared. The history is separate.** For example, the model reads layer 6's weights three times, but those visits use cache slots 6, 24 and 36.

| Execution order | Physical layers | KV and convolution slots | Visits |
| --- | --- | --- | ---: |
| Prelude | 0–5 | 0–5 | 6 |
| Core, first pass | 6–17 | 6–17 | 12 |
| Core, second pass | 6–17 | 24–35 | 12 |
| Core, third pass | 6–17 | 36–47 | 12 |
| Final layers | 18–23 | 18–23 | 6 |

[`mini_schedule`](00-engine/inkling2/mini.S) writes three integers per visit on the x86-64 host CPU. They identify the physical weights, the cache slot and the pass. [The graph patch](00-engine/inkling2/patch.py) consumes that plan. On each later pass it restores the prelude state and feeds in a gated message from the previous pass. llama.cpp implements the underlying layer operations and manages the caches.

The second assembly routine, `mini_merge`, handles eligible byte-pair encoding segments of 2–512 symbols. It picks the leftmost pair with the lowest valid rank, merges the byte lengths and compacts the tables. The C++ caller updates neighboring ranks. Unicode splitting, vocabulary lookup, special tokens, decoding and the fallback path stay in llama.cpp.

## One NVIDIA kernel for exactly 9,216 outputs

The [GGUF validator](00-engine/inkling2/layout.py) checks the loop metadata, router and expert tensors before loading the model. Mini routes a token to **8 of 128 experts**. Each selected expert has **1,152 channels** at the SiTU activation.

That fixed shape lets [`mini_situ_decode`](00-engine/inkling2/mini_situ.cuh) assign exactly one output to each thread.

| CUDA launch | Work |
| --- | --- |
| 128 threads per block | 128 consecutive channels |
| 9 blocks across | 1,152 channels, with no partial block |
| 8 rows | One row per selected expert |
| 72 blocks total | 9,216 outputs per matching invocation |

The kernel loads two values per channel, computes the gated activation and writes one result. Inline NVIDIA PTX handles the global loads, two rounded FP32 multiplies and the store. CUDA C++ handles the indexing and nonlinear functions. The CUDA compiler generates the GPU machine code for the detected architecture.

```cpp
// From mini_situ.cuh, after computing act, sig and lin
asm("mul.rn.f32 %0, %1, %2;" : "=f"(y) : "f"(act), "f"(sig));
asm("mul.rn.f32 %0, %1, %2;" : "=f"(y) : "f"(y), "f"(lin));
```

[Upstream already fuses SiTU](https://github.com/ggml-org/llama.cpp/blob/0f8f3d7b93ffb4db5b0ab5b159fe94b13d6593c9/ggml/src/ggml-cuda/inkling2.cu). Our change specializes the launch geometry and indexing. The [dispatch guard](00-engine/inkling2/gpu_patch.py) selects it only for the matching shape and compatible strides. Other shapes use the stock implementation. Attention, expert routing and quantized matrix multiplication also stay upstream.

## What happened on the L4

```text
Engine candidate PID 24647 port 58111 model inkling-2-mini context 65536
MINI_DISPATCH situ 1152x8
PASS ['read', 'test', 'patch', 'test']
Task wall time 12.81 seconds
```

These lines come from one text-only Colab session using the [Q4_K_M GGUF](https://huggingface.co/bartowski/Inkling-2-Mini-GGUF/tree/ad66863fd3b7f3236c0b7a0862412c9e00f78a6e). After the fixture, the GPU reported 19,910 MiB in use out of 23,034 MiB. The server had one 65,536-token slot. The task used only a small fraction of that window.

The dispatch marker confirms the custom kernel was selected. In a [separate L4 comparison](https://github.com/HarleyCoops/Substrate/blob/bf3afea67a45b4008c1a36bb66a932a77b30feba/L4-results.md), all 18 completions matched the reference token for token. Those checks cover the tested prompts only.

## Run it in Colab

![Substrate architecture with Hermes Agent, Inkling on an L4 and workspace tools](assets/substrate.svg)

1. Open the [agent notebook](https://colab.research.google.com/github/HarleyCoops/Substrate/blob/main/00-engine/inkling2/v2/Agent.ipynb) with an L4 and at least 28 GiB of free runtime disk. The initial CUDA build uses the CPU, so GPU utilization can stay at zero during compilation.
2. Run setup and verification. Look for `Exact prompt and greedy token match`, then check the engine, effective context and dispatch line with `station.status()`.
3. Run `proof = station.task()` for the restricted repair exercise. The fixture allows one specific edit. It tests the model-to-tool loop.
4. For interactive work, run the CLI launcher cell and enter `/content/substrate-v2/ink` in the Colab terminal. It opens native Hermes against the same model over `127.0.0.1`. Desktop is optional. The CLI has normal Hermes permissions and a wider tool set than the fixture.

**Open issue with follow-up questions.** In a live Colab CLI session, Hermes returned a first answer after reconnecting, then failed on the next question. The cause is unknown. The [CLI smoke test](00-engine/inkling2/v2/smoke.py) checks a single query against a scripted endpoint. A full live check needs two replies in the same Hermes session, fresh server timings for both and the same model PID throughout.

For a separate, bounded repository task, use the notebook worker. It checks context before each request and records its budget and tool calls. Each call starts a fresh conversation.

```python
answer = station.task(
    "Read 00-engine/inkling2/gpu_patch.py. When does SiTU fall back to stock? Cite lines.",
    repo="HarleyCoops/Substrate",
    max_iterations=32,
    time_budget_seconds=900,
    max_tokens=4096,
)
print(answer["answer"])
```

The notebook and the terminal share a single inference slot. Run one task at a time. Model inference happens inside the rented VM. Colab compute charges still apply. Repository reads use the network.

<details>
<summary>Watch a request, recover a stopped server, or release the GPU</summary>

Print `station.log` in the notebook. In a separate terminal, run `tail -n 0 -F` followed by that path. Send a prompt to Hermes and watch for fresh prompt and decode timings. A GPU sample taken between requests can show 0% utilization.

If the server exited, preserve any logs you need first. Starting the station again rewrites its log and can change its port. In the same notebook, reuse the compiled binary and downloaded weights.

```python
from ink import install_cli

station.start()
ink = install_cli(station)
```

Reopen the terminal launcher to pick up the new endpoint. When finished, exit Hermes, run `station.stop()` and disconnect the Colab runtime to stop compute use.

</details>

## How to check the result

| Check | What it establishes |
| --- | --- |
| [Host tests](00-engine/inkling2/test.c) | Schedule and merge behavior on CPU test cases |
| [CUDA comparison](00-engine/inkling2/check_gpu.cu) | Bitwise comparison with upstream over 64 synthetic trials, 589,824 outputs in total |
| [Model comparison](00-engine/inkling2/run.py) | Exact prompt IDs and greedy output IDs on three inputs, including whitespace, accents and a long repeated sequence |
| [Three-way benchmark](00-engine/inkling2/bench.py) | Compares stock, host changes alone and host changes plus PTX, checking token IDs and GPU offload counts |

The [build script](00-engine/inkling2/build.sh) patches a temporary checkout. To isolate the GPU change, the benchmark sets `MINI_STOCK_SITU=1` on the candidate for the host-only runs. Compare the full candidate with that arm for the incremental GPU effect. Compare with stock for the combined decode effect. Measure tokenization separately.

[Engine build and verification](00-engine/inkling2/README.md) · [Agent setup and drawdown exercise](00-engine/inkling2/v2/README.md) · [Station lifecycle](00-engine/inkling2/v2/station.py)

[Social preview](assets/substrate-social.png) · [LaTeX source](assets/substrate-social.tex)

## Credit

Substrate is a fork of [alesha-pro/llm.asm](https://github.com/alesha-pro/llm.asm). Its [original README](UPSTREAM.md) covers bare-metal x86-64 and hand-assembled NVIDIA SASS. This fork explores model-specific assembly inside a Linux and CUDA runtime, using [Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini), [llama.cpp](https://github.com/ggml-org/llama.cpp) and [Hermes Agent](https://github.com/NousResearch/hermes-agent).
