# Inkling 2 Mini on Colab

[Open Mini.ipynb in Colab](https://colab.research.google.com/github/HarleyCoops/llm.asm/blob/inkling2-mini-colab/00-engine/inkling2/Mini.ipynb) · [Draft PR #1](https://github.com/HarleyCoops/llm.asm/pull/1) · [Version 2 plan](V2.md)

**Experimental • text only • awaiting L4 confirmation**

This experiment asks whether a small amount of handwritten assembly can improve inference while preserving the tokens produced by stock llama.cpp. The notebook runs both engines sequentially on one GPU using the same GGUF. Each invocation stops its server when it finishes. [Hermes Desktop and a Linux workspace](V2.md) are planned for the next version.

[Build checks passed](https://github.com/HarleyCoops/llm.asm/actions/runs/49193086431) for both Linux CPU servers and standalone compilation of the CUDA comparison. GPU execution, model parity and speed remain unconfirmed.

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

If the stock build or inference fails, execution can stop before selection. Check the first compiler error or `reference.log`. For a candidate mismatch, record the case, field and first differing token. **Ask Mini** and the benchmark overwrite per-engine logs and JSON traces. Keep personal prompts private.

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

## Optional benchmark

Set `benchmark = True` in the last cell and run it after candidate verification. [bench.py](bench.py) starts six servers sequentially in the order A, B, C, C, B, A. Each start includes a warm-up and three timed 128-token completions on one fixed prompt.

| Arm | Executable | Purpose |
|---|---|---|
| A · reference | Stock llama.cpp | Baseline |
| B · host | Candidate with `MINI_STOCK_SITU=1` | Measure the build with CPU changes only |
| C · ptx | Candidate with custom SiTU | Compare C/B for the GPU change and C/A for the combined change |

The benchmark checks token IDs, dispatch and matching nonzero GPU offload counts. The final cell downloads `benchmark.json` on success. Use only a completed report with `median_decode_tps`. A ratio above 1 means faster decoding on this workload. Decode timing excludes tokenization and prompt evaluation. Measure those separately before attributing any gain to BPE. Report slowdowns too.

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
python3 bench.py "$model"
python3 run.py "$model" --engine reference --prompt "What is a residual stream?" --tokens 1024
```

Use a free localhost port 18086. Each invocation overwrites the selected engine's local JSON and log, including prompt text. Keep those files private. The build directory printed by build.sh contains the patched checkout. If candidate compilation fails after the stock build, the reference command still works. Use the notebook’s **Ask Mini** cell with stock selected if candidate verification fails.
