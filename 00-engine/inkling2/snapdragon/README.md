# Inkling 2 Mini on Snapdragon X Elite

Experimental Windows ARM64 port for text inference. The GGUF can stay on an external NTFS volume. Windows maps the file and caches pages in shared memory. The CPU still runs the expert matrix multiplications. The GPU handles only the matching SiTU operation. This build uses the operating system and Qualcomm's OpenCL driver.

## Run a short test

Use a native PowerShell 7 session. From this folder, build with Visual Studio 2022 MSVC ARM64 tools, Windows SDK, CMake, Python, Git and clang on PATH. The build creates a fresh checkout of the same pinned llama.cpp revision as the Colab notebook. Alternatively, extract the Windows ARM64 CI artifact containing the server and serve.ps1 into build.

```powershell
./build.ps1
$model = ./download.ps1 -Directory D:\Substrate
./build/serve.ps1 -Model $model
```

The optional download writes one [10.3 GB IQ2_XXS model](https://huggingface.co/bartowski/Inkling-2-Mini-GGUF/blob/main/Inkling-2-Mini-IQ2_XXS.gguf) and checks SHA256. This is a more aggressive quantization than the Colab Q4_K_M model. Use a path to an existing Inkling 2 Mini GGUF instead if available. Close memory-heavy applications first and leave the drive connected until the server exits. Windows can still page heavily. No minimum working set is guaranteed.

From another PowerShell session, request eight greedy tokens.

```powershell
$body = @{prompt='The capital of Canada is'; n_predict=8; temperature=0; cache_prompt=$false; return_tokens=$true} | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8080/completion -ContentType application/json -Body $body
```

Look for `MINI_DISPATCH Adreno OpenCL SiTU 1152x8` in the server log. Stop with Ctrl+C. Add `-CpuOnly` to serve.ps1 to compare the original CPU activation with the same assembly schedule. The 2,048-token configuration is for a direct server test. Hermes has a higher context requirement.

## What runs on each processor

* mini_arm64.S emits the same physical layer, cache slot and pass rows as mini.S. It also implements the leftmost-minimum BPE merge for eligible segments. The existing patch.py supplies the graph and tokenizer integration.
* The decoder uses ggml_map_custom2 for two 1,152 by 8 float views. It packs strided inputs, submits one OpenCL work item per output and reads the result synchronously. If the native Qualcomm OpenCL backend fails the callback computes a scalar fallback. Other shapes retain the upstream graph. No performance advantage is assumed.
* The launcher disables model prefetch, warmup and repacking. It leaves the model on the CPU with a file mapping. This relies on Windows paging. It does not implement an expert-aware disk cache.

## Standalone validation

From this directory with LLVM MinGW on Windows ARM64, or run the first command on Linux ARM64 with cc.

```powershell
aarch64-w64-mingw32-clang -O2 ../test.c mini_arm64.S -o test-arm.exe
./test-arm.exe
aarch64-w64-mingw32-clang++ -std=c++17 -O2 -static check_adreno.cpp -o gpu.exe
./gpu.exe
aarch64-w64-mingw32-clang++ -std=c++17 -O2 -static -municode drive.cpp -o drive.exe
./drive.exe D:\Substrate\Inkling-2-Mini-IQ2_XXS.gguf
```

The GPU test requires a real Qualcomm GPU. It checks 589,824 outputs from separate and interleaved inputs against a scalar reference. The read-only drive test samples 64 sequential and 64 scattered 4 MiB blocks. Its numbers cannot establish tokens per second.

Native CPU and isolated GPU tests have passed on an X1E-84-100 with Adreno X1-85. Full generation and token parity on a real model remain unverified.
