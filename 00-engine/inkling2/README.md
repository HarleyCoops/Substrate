# Inkling 2 Mini on Colab

[Run the agent notebook](https://colab.research.google.com/github/HarleyCoops/Substrate/blob/main/00-engine/inkling2/v2/Agent.ipynb) · [Inference notebook source](Mini.ipynb) · [Hermes setup](v2/README.md)

**Experimental · text only · candidate observed on an L4**

This experiment asks whether handwritten assembly can improve inference while preserving the tokens produced by stock llama.cpp. The inference notebook runs both engines sequentially on one GPU using the same GGUF. Each invocation stops its server when it finishes. The agent notebook keeps the selected server loaded.

The [L4 run](../../README.md#what-happened-on-the-l4) recorded the custom SiTU dispatch. The [completed stock comparison](../../L4-results.md) measured similar full-model decode throughput and a small isolated SiTU improvement.

## First run

1. Choose an **L4** in Colab or an A100 for more memory. Allow at least 28 GiB of free runtime disk. No local GPU, Drive mount or external inference key is required.
2. Select **Runtime → Run all**. The notebook compiles two engines, downloads the [18.7 GB Q4_K_M text model](https://huggingface.co/bartowski/Inkling-2-Mini-GGUF/tree/main) and runs three test prompts. The context is 4,096 tokens. The server can place layers in CPU memory if GPU memory is tight.
3. Check **Verify the model** before interpreting the answer in **Ask Mini**. Leave `force_stock` off to use the selected engine. Rerun just the question cell to change prompts.
4. Save the verification output before disconnecting. Stop the Colab runtime when finished to avoid unnecessary compute use.

## Did the hybrid run?

| Output | What it proves |
|---|---|
| `schedule and BPE tests passed` | The CPU assembly tests passed on this runtime. |
| `SiTU bit parity passed for 589824 outputs` | The isolated GPU kernel matched the upstream kernel bit for bit on synthetic inputs. |
| `Mini layout validated` | The GGUF passed the metadata and tensor shape checks. |
| `Exact prompt and greedy token match` | Stock and candidate produced identical prompt and generated IDs on the test cases. |
| **`Selected engine candidate`** | The notebook also found the custom kernel dispatch marker in the candidate log. |
| **`Selected engine reference`** | The notebook kept stock llama.cpp. Inspect the first earlier error or missing marker before retrying. |

If the stock build or inference fails, execution can stop before selection. Check the first compiler error or `reference.log`. For a candidate mismatch, record the case, field and first differing token. **Ask Mini** overwrites per-engine logs and JSON traces. Keep personal prompts private.

### Record a run

Copy these fields from the notebook output into the draft PR after reviewing them for private data. A run on another GPU should name that GPU.

```text
GPU and driver
Port commit printed by setup
GGUF revision printed by download
Kernel comparison result
Prompt and generated ID comparison
Selected engine
Offloaded layer count if available
Optional benchmark medians for reference / host / ptx
First error if any
```

## What changed

| Component | Hybrid implementation | Still handled by llama.cpp |
|---|---|---|
| Loop scheduling | [mini.S](mini.S) builds the weight and cache schedule. [patch.py](patch.py) applies it to the graph. | Gated messages, relative position, attention, convolution and cache storage |
| Tokenization | x86 assembly selects and merges ranked BPE pairs for eligible inputs of up to 512 symbols. | Unicode splitting, vocabulary, special tokens, long inputs and decoding |
| Expert activation | [mini_situ.cuh](mini_situ.cuh) uses inline PTX for single-token SiTU across eight rows of 1,152 channels. | Routing, quantized matrix operations, prompt processing and other shapes |

The [model configuration](https://huggingface.co/thinkingmachines/Inkling-2-Mini/blob/main/config.json) specifies 24 physical layers and 48 visits per token. The token position stays fixed across all visits. Each core pass starts from the prelude. Later passes receive gated messages from the preceding pass and keep separate KV and convolution histories.

| Stage | Weights | Cache slots |
|---|---|---|
| Prelude | 0–5 | 0–5 |
| Core pass 1 | 6–17 | 6–17 |
| Core pass 2 | 6–17 | 24–35 |
| Core pass 3 | 6–17 | 36–47 |
| Final layers | 18–23 | 18–23 |

[layout.py](layout.py) validates the GGUF before the candidate runs. The [pinned upstream implementation](https://github.com/ggml-org/llama.cpp/blob/0f8f3d7b93ffb4db5b0ab5b159fe94b13d6593c9/ggml/src/ggml-cuda/inkling2.cu) already fuses SiTU. The new kernel uses a fixed 9 × 8 grid of 128 threads to remove general row indexing and tail handling. [check_gpu.cu](check_gpu.cu) checks the arithmetic. The dispatch marker shows selection, not speed.

## Profile a running V2 station

Exit Hermes and stop any overnight test first. Run the optional comparison cell in [Agent.ipynb](v2/Agent.ipynb) or, in the notebook that owns an existing V2 station, run the following after updating the checkout.

```python
%run -i /content/substrate-agent/00-engine/inkling2/v2/profile_station.py
```

This uses the existing reference and candidate binaries beside the selected engine. No model download or llama.cpp rebuild is needed. The station temporarily releases the GPU. The wrapper compares six server starts at 65,536 context, archives results and attempts to restore a previously live station, including its terminal launcher. Reopen Hermes after the port changes. The original server log is retained outside the ZIP.

For a separate 4,096-context run use the optional benchmark in Mini.ipynb. The two notebook profiles have different context sizes. Compare arms within a single report.

### Reading benchmark.json

[bench.py](bench.py) runs A, B, C, C, B, A sequentially on one GPU. Each start warms up for 12 tokens and generates three 128-token continuations from the same prompt with prompt caching disabled. Batch size is 256 and microbatch size is 128. The GPU, driver, binary hashes, traces, timings and dispatch evidence are recorded. Each launch directory has its own level 4 server log and device-wide GPU CSV sampled every 500 ms, including load time.

| Arm | Executable | Comparison |
|---|---|---|
| A · reference | Stock llama.cpp | Baseline |
| B · host | Candidate with `MINI_STOCK_SITU=1` | B/A measures the host build's decode rate relative to stock |
| C · ptx | Candidate with specialized SiTU | C/B isolates the dispatch change. C/A measures the combined decode effect |

Only use `status=complete` reports. Ratios above 1 indicate higher median decode throughput. Check the spread across both launches before interpreting small differences. This is one short-prompt workload. The 65,536-token setting allocates capacity, it does not fill the window. Tokenization and completion RPC times include local HTTP overhead. Decode timing excludes tokenization and prompt processing. The comparison requires matching prompt and output IDs, dispatch and positive matching offload counts. A failed run retains diagnostics and withholds ratios.

The separate `--kernel` check recompiles only [check_gpu.cu](check_gpu.cu) against the patched checkout in build-path. It first tests bit parity, then times two synthetic memory layouts with CUDA events. For each layout it alternates stock and specialized kernels across 10 pairs of 1,000 launches after warm-up. The kernel speedup is stock microseconds divided by candidate microseconds. These stream timings include possible gaps between launches and exclude graph capture. They cannot predict full-model speedup. If the temporary checkout is missing, look for `kernel_error` in the report. The model comparison remains available.

## Linux

Use x86-64, GCC, git, CMake, Python 3, and a CUDA toolkit supporting the GPU. Run in this directory. Leave GPU_ARCH unset for CPU.

```bash
cc -O2 test.c mini.S -o test-mini && ./test-mini
export GPU_ARCH=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d '. ')
bash build.sh
python3 -m pip install huggingface_hub numpy sentencepiece pyyaml tqdm xxhash
model=$(python3 -c 'from huggingface_hub import hf_hub_download; print(hf_hub_download("bartowski/Inkling-2-Mini-GGUF","Inkling-2-Mini-Q4_K_M.gguf"))')
PYTHONPATH="$(cat build-path)/gguf-py" python3 layout.py "$model"
python3 run.py "$model"
# Optional on GPU after parity
python3 bench.py "$model" --kernel
python3 run.py "$model" --engine reference --prompt "What is a residual stream?" --tokens 1024
```

Probes select a local port automatically. Ordinary run.py calls overwrite the selected engine's JSON and log, including prompt text. Benchmarks write a new profile directory each time. Keep those files private. The build directory printed by build.sh contains the patched checkout. If candidate compilation fails after the stock build, the reference command still works. Use the notebook’s **Ask Mini** cell with stock selected if candidate verification fails.
