# Inkling 2 Mini on x86-64 and CUDA

[Open the text notebook in Colab](https://colab.research.google.com/github/HarleyCoops/llm.asm/blob/inkling2-mini-colab/00-engine/inkling2/Mini.ipynb)

Experimental hybrid port. No measured GPU results yet. The stock executable is also usable by itself. No UEFI, driver replacement, vision projection, or speculative decoding. The candidate specializes one fused GPU operation. Both builds use the stock attention, routing and quantized matrix operations. Do not attribute the Qwen engine's throughput to this path.

## What runs where

* [Model configuration](https://huggingface.co/thinkingmachines/Inkling-2-Mini/blob/main/config.json) sets 24 physical layers and 48 visits. The assembly planner emits weights 0–5, 6–17 three times, then 18–23. Cache indices are 0–17, 24–35, 36–47, 18–23. Token position stays fixed across visits. The graph restores the prelude, passes the previous bank through Q/K/V/FFN controllers, and separates convolution history and KV per slot.
* mini.S also selects and merges ranked BPE pairs on GPT4o-style ignore-merges inputs up to 512 symbols. llama.cpp retains Unicode splitting, whole-word lookup, rank tables, long inputs, special tokens and decoding. This is a correctness experiment. The linear scan per merge can lose to the stock heap.
* layout.py validates router, packed expert and loop control shapes in GGUF dimension order. The [pinned loader and graph](https://github.com/ggml-org/llama.cpp/tree/0f8f3d7b93ffb4db5b0ab5b159fe94b13d6593c9/src/models/inkling2.cpp) handle mapping, relative bias, sinks, convolution, sigmoid routing and SiTU. The new CUDA kernel uses inline PTX. Native SASS remains future work.
* A 4,096-token context is intentional. Q4_K_M is [18.7 GB](https://huggingface.co/bartowski/Inkling-2-Mini-GGUF/tree/main) before caches and workspace. Prefer a 40 GB GPU. Smaller devices may use system RAM. Inspect the logs for actual offload.

## Colab workflow

Select an A100 if available and use Run all. No local NVIDIA GPU or Drive mount needed. The notebook installs dependencies, builds the pinned stock server and candidate, and downloads one text GGUF. It falls back to stock on candidate build, kernel, layout, token or dispatch failures. Inspect reference.log if stock fails. Disconnect the runtime after use.

mini_situ.cuh replaces only single-token SiTU with 8 rows of 1,152 channels. A 9 by 8 grid of 128 threads removes the general row division, loop and tail. Inline PTX handles loads, rounded multiplies and stores. The pinned upstream already fuses SiTU. The candidate may be slower. check_gpu.cu compares 589,824 float outputs against that upstream kernel before building the candidate. The host dispatch log confirms selection, not timing.

Enable the last cell for a six-start benchmark. Each arm gets two starts and six timed completions. The host arm sets MINI_STOCK_SITU=1 on the candidate to isolate the GPU change. The benchmark checks GPU offload counts, dispatch and token parity, then downloads benchmark.json. Report medians as observations for this runtime only. No throughput result has been measured yet.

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

Use a free localhost port 18086. Each invocation overwrites the selected engine's local JSON and log, including prompt text. Keep those files private. The build directory printed by build.sh contains the patched checkout. If candidate compilation fails after the stock build, the reference command still works. The notebook's final cell can use reference after running the model download cell.

## Reading results

Compare prompt IDs and generated greedy IDs before considering performance. This detects changes introduced by the assembly integration, not shared upstream errors. The server's predicted_per_second excludes tokenization and prompt evaluation. Tokenization RPC time includes localhost overhead. For speed claims repeat warm runs, alternate order, and hold GPU, offload, quantization, context and output length constant. A mismatch prints its first index. Inspect both traces before drawing conclusions.
