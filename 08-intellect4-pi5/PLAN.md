# Pi 5 v2 plan: INTELLECT-4 with an ARM64 assembly engine

Status: **Step 0 complete. Gates 1 to 3 are not started. They start after the
owner approves this plan.**

Each number in this file has a label: **(measured)** or **(estimated)**.
"Measured" means that a command in this session, or a file read from a primary
source, gave the value. "Estimated" means arithmetic or judgment.

Target: Raspberry Pi 5, 16 GB RAM, 4x Cortex-A76 (ARMv8.2-A, NEON and dotprod,
no SVE), 1 TB external NVMe, Linux AArch64, no GPU, no network.

## 1. Summary of the decisions that need approval

| # | Decision | Proposal |
|---|---|---|
| 1 | Directory | `08-intellect4-pi5/` (next free number). One file must be outside it: `.github/workflows/intellect4-pi5.yml`, because CI cannot start from a sub-directory. |
| 2 | Reference oracle | Upstream `ggml-org/llama.cpp`, pinned at `7e99755453eb8bde3054c969bc737ae8c5433268`, with a small converter patch kept in this directory. The antirez fork is not necessary. |
| 3 | Quantization | Routed experts `IQ1_S`. Other matrices, embedding and head `Q8_0`. Small tensors `F32`. File size about 62 GB (estimated). |
| 4 | Importance matrix | `IQ1_S` cannot be made without one (measured). First choice: use the existing matrix for the base model. See section 4.3. |
| 5 | Gate 1 baseline file | `unsloth/DeepSeek-V4-Flash-0731-GGUF`, `UD-IQ1_S`, 82.54 GB (measured). The 61.5 GB community file is an optional second run. See section 4.4. |
| 6 | Real conversion (Gate 2) | The owner runs it on a large machine: about 1.3 TB disk (estimated). This session has 15 GiB RAM (measured) and cannot do it. |

## 2. Repository conventions (Step 0, item 1)

Sources: `README.md`, `UPSTREAM.md`, `CONTRIBUTING.md`, `00-engine/`,
`01-qwen3-inference/`, `00-engine/inkling2/pi5/README.md`, `.github/workflows/`.

| Topic | Convention in this repository |
|---|---|
| Assembler | GNU `as` and `ld` with `$(CROSS_COMPILE)`. Flags: `as -march=armv8-a --fatal-warnings`, `ld -static -z noexecstack`. CI also assembles each ARM64 target with `clang --target=aarch64-linux-gnu -nostdlib -static -fuse-ld=lld`. |
| Source files | `.S` for code, `.inc` for constants. GAS directives only (`.include`, `.equ`, `.macro`). No C preprocessor. |
| Syscalls | Raw `svc #0`. Wrappers in `syscalls.S` are plain functions (`sys_openat_ro`, `sys_mmap_file`, `sys_write_all`). They return a negative errno in `x0`. |
| libc | None. Freestanding static binary, entry `_start`. `readelf -d` must show no dynamic section. |
| Style | `snake_case` global functions, `.L` local labels, AAPCS64, `/* */` comments, context structure with `.equ` offsets, 64-byte data alignment. |
| Make | One `Makefile` per directory. Off-target hosts set `CROSS_COMPILE ?= aarch64-linux-gnu-` and `RUNNER ?= qemu-aarch64 -cpu cortex-a72`. Objects go in `build/`. Shared code comes from `shared/` with `vpath`. |
| Tests | Python scripts with `assert` that print `PASS ...`, or `unittest`. No pytest. NumPy is the reference for kernels (`scripts/test_math.py`, tolerance 1e-6). Engine parity: the engine prints `GEN_TOKENS:id,id,...` and the test compares exact token IDs (`01-qwen3-inference/arm64/test_parity.py`). |
| CI | `ubuntu-latest` with `binutils-aarch64-linux-gnu clang lld qemu-user python3-numpy`. The v1 Pi job uses `ubuntu-24.04-arm`. Each workflow has `permissions: contents: read` and a `paths:` filter. |
| Pi 5 v1 | `build.sh` pins llama.cpp and builds `llama-server` for `armv8.2-a+dotprod`. `experiment.py` runs greedy generation, writes `session-*/result.json`, and prints `PASS token and observed route agreement`. `router.hpp` writes selected expert IDs as CSV. |

What the repository does **not** have for ARM64 today: `madvise`, `pread`,
`io_uring`, sockets, threads (`clone`, `futex`), dotprod (`sdot`) kernels, and
a GGUF reader. Gate 3 must add each of these.

Differences that this work needs, and the reason:

- `-march=armv8.2-a+dotprod` and `qemu-aarch64 -cpu cortex-a76`. The target is
  a Cortex-A76 and the integer kernels use `sdot`.
- The frozen v1 tree `00-engine/inkling2/pi5` and its results stay unchanged.
  The new directory does not import from it.

## 3. Verified facts (Step 0, item 2)

### 3.1 INTELLECT-4 architecture

Sources: [`config.json` of INTELLECT-4](https://huggingface.co/PrimeIntellect/INTELLECT-4/blob/main/config.json),
[`config.json`](https://huggingface.co/PrimeIntellect/INTELLECT-4-BF16/blob/main/config.json) and
[`model.safetensors.index.json`](https://huggingface.co/PrimeIntellect/INTELLECT-4-BF16/blob/main/model.safetensors.index.json)
of the BF16 repository, the safetensors shard headers (read by HTTP range), and the DeepSeek reference code
[`inference/model.py`](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/main/inference/model.py).
All values in this table are **measured** (read from these files).

| Item | Value |
|---|---|
| Class, type | `DeepseekV4ForCausalLM`, `model_type: deepseek_v4`. Post-trained from DeepSeek-V4-Flash-Base. |
| Layers | 43 |
| Hidden size | 4096 |
| Attention | 64 heads, head size 512, **one** shared key/value vector per token (`wkv` is `[512, 4096]`). Low-rank query (`q_lora_rank` 1024). Grouped low-rank output (`o_groups` 8, `o_lora_rank` 1024). RoPE on 64 of the 512 dimensions. One attention sink value per head. |
| Attention types | 2 layers sliding window (window 128). 21 layers compressed sparse (ratio 4, indexer with 64 heads of size 128, top-k 512). 20 layers heavily compressed (ratio 128). |
| Experts | 256 routed experts and 1 shared expert per layer. Intermediate size 2048. SwiGLU (`w1`, `w2`, `w3`). |
| Experts per token | 6, plus the shared expert |
| Router | Layers 0 to 2: hash-routed. Layers 3 to 42: learned. See 3.2. |
| Hyper-connections | `hc_mult` 4, 20 Sinkhorn iterations, `hc_eps` 1e-6. The residual stream holds 4 copies of the hidden state (16384 values per token). |
| Tokenizer | BPE `tokenizer.json`. 128,000 base tokens and 1,283 added tokens. Vocabulary size 129,280. `bos` 0, `eos` 1, generation stops on `[1, 128016]`. |
| Tokenizer change from the base | The vocabulary is the same. 17 placeholder tokens (IDs 128000 to 128016) have new names, for example `<｜environment｜>`, `<｜tool｜>`, `<｜return｜>`. |
| Chat template | None. The model card tells users to use the Prime Intellect `renderers` library. |
| Weights | BF16 repository: 34,223 tensors, 568,754,620,764 bytes, 44 shards. MXFP8 repository: 67,548 tensors, 296,280,377,692 bytes. |
| MTP module | The config has `num_nextn_predict_layers: 1`, but the two INTELLECT-4 repositories have **no** `mtp.*` tensors. The base model has them. |

Parameter counts, computed from the measured shapes (estimated, because they
are arithmetic): 277.03 B in routed experts, 6.25 B in other matrices, 0.53 B
embedding, 0.53 B head, 284.3 B total. One routed expert has 25.17 M
parameters. One token uses about 13.3 B parameters (6.49 B expert, 6.25 B
dense, 0.53 B head).

### 3.2 Router: hash-routed or learned?

**Both (measured).**

- Layers 0, 1 and 2 have a table `ffn.gate.tid2eid` with shape `[129280, 6]`.
  The 6 expert IDs come from the token ID only. This is predictable before
  the model runs. The mixing weights still come from the gate scores.
- Layers 3 to 42 have `ffn.gate.weight` `[256, 4096]` and `ffn.gate.bias`
  `[256]`. Score = `sqrt(softplus(gate · x))`. The bias is added for the
  selection only. The model takes the top 6, divides the 6 scores by their
  sum, and multiplies by 1.5. These IDs are not predictable from token IDs.

Sources: the tensor list above; the `Gate` class in the DeepSeek reference
code (`self.hash = layer_id < args.n_hash_layers`, `indices = self.tid2eid[input_ids]`);
[`src/models/deepseek4.cpp`](https://github.com/ggml-org/llama.cpp/blob/7e99755453eb8bde3054c969bc737ae8c5433268/src/models/deepseek4.cpp)
and `build_moe_ffn` in
[`src/llama-graph.cpp`](https://github.com/ggml-org/llama.cpp/blob/7e99755453eb8bde3054c969bc737ae8c5433268/src/llama-graph.cpp).

Effect on the Pi: the engine can start the disk reads for 18 of the 258
expert loads per token (7%) as soon as it has the token ID. The other 240
loads depend on the layer input.

### 3.3 Does upstream llama.cpp support the architecture?

**Yes (measured).** Upstream at commit `7e99755` (2026-12-20) has
`general.architecture = deepseek4`:
[`src/models/deepseek4.cpp`](https://github.com/ggml-org/llama.cpp/blob/7e99755453eb8bde3054c969bc737ae8c5433268/src/models/deepseek4.cpp),
[`src/llama-kv-cache-dsv4.cpp`](https://github.com/ggml-org/llama.cpp/blob/7e99755453eb8bde3054c969bc737ae8c5433268/src/llama-kv-cache-dsv4.cpp),
[`conversion/deepseek.py`](https://github.com/ggml-org/llama.cpp/blob/7e99755453eb8bde3054c969bc737ae8c5433268/conversion/deepseek.py).

- [Discussion 22376](https://github.com/ggml-org/llama.cpp/discussions/22376)
  is an old work-in-progress thread (April 2026). It is not the merged code.
- [antirez/llama.cpp-deepseek-v4-flash](https://github.com/antirez/llama.cpp-deepseek-v4-flash)
  (last commit 2026-04-26) is an experiment for the preview model. Upstream
  replaces it. This plan does not use it.
- Upstream has no text about INTELLECT-4.

### 3.4 Can the converter read INTELLECT-4?

**Not without a patch (measured on a synthetic checkpoint). With a small
patch: yes (measured on the same synthetic checkpoint).**

Test: a script made a small random checkpoint with the tensor names, dtypes
and config keys of INTELLECT-4-BF16 (255 tensors, 5 layers, the three
attention types, hash layers, the real tokenizer files).

| Check | Result (measured) |
|---|---|
| Upstream converter, no change | Fails: `KeyError: 'Missing routed expert tensors for layers.0.ffn.experts.0.w1.weight'` at `conversion/deepseek.py:737`. The converter expects experts in packed FP4 with a `.scale` tensor. INTELLECT-4-BF16 has BF16 experts. |
| Config, tokenizer, hash tables | Read correctly before the failure. |
| Converter with one function replaced (stack the float experts, do not force the `MXFP4_MOE` file type) | Passes. Output: GGUF with 150 tensors. |
| Pinned `llama-server` on that GGUF | Loads and runs. The missing MTP tensors are not a problem. Two greedy runs of 12 tokens on a 41-token prompt gave the same token IDs. |
| `llama-quantize` to `IQ1_S` without an importance matrix | Fails: `this quantization requires an importance matrix`. |

Limits of this test: no real weights were converted. The MXFP8 repository
(`.weight_scale` tensors) is not supported by the converter (code reading, not
run). The plan uses the BF16 repository as the source.

Two constraints for the tiny test model, found in the same test (measured):

- The indexer head size must be a multiple of 64. The oracle always applies a
  Hadamard rotation of size 64 or more to indexer keys. With size 8 the graph
  build stops on an assertion.
- The attention head size must be different from the indexer head size. If
  they are equal, the oracle's cache constructor stops with an arithmetic
  exception.

### 3.5 Smallest usable quantization and its size

Facts about existing files (measured from the Hub file lists and from GGUF
headers read by HTTP range):

| File | Size | Notes |
|---|---|---|
| [persadian/DeepSeek-V4-Flash-IQ1_S-XL](https://huggingface.co/persadian/DeepSeek-V4-Flash-IQ1_S-XL) | 61,540,805,344 bytes (61.5 GB) | The file the brief names. `deepseek4`. Experts `IQ1_S` (some `Q2_K`), dense `Q8_0`. Made from the preview model. The header has `split.count = 2` in one file and `nextn_predict_layers = 1`. Loading with the pinned oracle is **not verified**. |
| [zephel01/...-IQ1_S-16G64G-GGUF](https://huggingface.co/zephel01/DeepSeek-V4-Flash-0731-IQ1_S-16G64G-GGUF) `L62` | 61.7 GB | Their card gives KL divergence 0.407 and 73.7% same top token against `Q8` (their measurement, not checked here). |
| [unsloth/DeepSeek-V4-Flash-0731-GGUF](https://huggingface.co/unsloth/DeepSeek-V4-Flash-0731-GGUF) `UD-IQ1_S` | 82.54 GB, 3 shards | `deepseek4`, 1328 tensors, all 43 layers seen in the header. Experts: `IQ1_S`, `IQ2_XXS`, `IQ3_XXS`, 2 layers `MXFP4`. |
| [zvnx/DeepSeek-V4-Flash-Base-GGUF](https://huggingface.co/zvnx/DeepSeek-V4-Flash-Base-GGUF) | `IQ3_XXS` about 114 GB | Base model. Also has `imatrix.gguf` (940 MB). |
| INTELLECT-4 | none | No GGUF of INTELLECT-4 is on the Hub. We must make it. |

`IQ1_S` (1.5625 bits per weight) is the smallest type in ggml. Sizes for
INTELLECT-4 by recipe (estimated, from the parameter counts in 3.1):

| Recipe | Experts | Dense | File | One expert | Dense + head in RAM |
|---|---|---|---|---|---|
| **A (chosen)** | `IQ1_S` | `Q8_0` | 61.9 GB | 4,915,200 bytes | 6.70 GiB |
| B | `IQ1_S` | `Q4_K` | 58.2 GB | 4,915,200 bytes | 3.55 GiB |
| C | `IQ2_XXS` | `Q8_0` | 79.2 GB | 6,488,064 bytes | 6.70 GiB |
| D | `Q2_K` | `Q8_0` | 98.7 GB | 8,257,536 bytes | 6.70 GiB |

## 4. Choices

### 4.1 Quantization: recipe A

- Routed experts (`ffn_gate_exps`, `ffn_up_exps`, `ffn_down_exps`): `IQ1_S`,
  all layers, no mixture.
- Other 2-D matrices, token embedding and output head: `Q8_0`.
- Router gate, norms, hyper-connection tensors, position tensors, biases:
  `F32`. Hash tables: `I32` (the converter writes them this way).

Reasons:

1. It is the smallest type, and the file (about 62 GB, estimated) is the same
   size as the 61.5 GB file that the brief names.
2. The engine needs only two integer kernels: `IQ1_S` × `Q8_K` and
   `Q8_0` × `Q8_0`. Each kernel must agree with the oracle, so fewer kernels
   means less risk.
3. One `IQ1_S` expert is exactly 1200 pages of 4 KiB (measured arithmetic:
   3 × 1,638,400 bytes). The three parts are 400 pages each. The store needs
   no padding for experts.
4. `Q8_0` keeps the router input and the attention accurate. The router
   decides which experts load, so errors there cost quality and disk reads.

Known weakness: `IQ1_S` on all experts loses much quality. The only public
number is the zephel01 card above. Token agreement in Gate 3 does not depend
on quality, because the oracle and the engine read the same bytes. Gate 4
(agent work) does depend on it. The store copies bytes and has a dtype field
per tensor, so recipe C needs one more kernel and no format change.

Fallback: recipe B, if the Gate 1 numbers show that 6.7 GiB of resident dense
weights leaves too little RAM for the expert cache.

### 4.2 Reference oracle

Upstream llama.cpp at `7e99755453eb8bde3054c969bc737ae8c5433268`, CPU only,
with the v1 build flags (`-DGGML_NATIVE=OFF -DGGML_CPU_ARM_ARCH=armv8.2-a+dotprod`,
static, no OpenMP). The same pin is used for Gate 1, for the conversion, and
for the CI oracle.

Converter patch (kept as a small wrapper script in this directory, not as a
fork):

1. If the expert tensors have no `.scale`, stack the 256 BF16 expert
   matrices of one layer and one projection lazily and write them as floats.
2. Do not force the `MXFP4_MOE` file type.

### 4.3 Importance matrix

`IQ1_S` needs one. Options:

| Option | Cost | Risk |
|---|---|---|
| **(a) Use `imatrix.gguf` from `zvnx/DeepSeek-V4-Flash-Base-GGUF`** | 940 MB download | It was computed on the base model. The tensor names and shapes are the same, but INTELLECT-4 has different weights. The statistics are an approximation. Compatibility with the pinned `llama-quantize` is not verified. |
| (b) Compute one with `llama-imatrix` on a `Q4_K_M` build of INTELLECT-4 | A machine with about 192 GB RAM (estimated) and some hours | Best quality. More work for the owner. |

Proposal: (a) for Gates 2 and 3. Do (b) before Gate 4 if the quality is poor.

### 4.4 Gate 1 baseline file

The brief asks for an existing DeepSeek-V4-Flash GGUF at the smallest
quantization. Proposal: `unsloth` `UD-IQ1_S` (82.54 GB, measured) as the
primary run, because its header shows a complete `deepseek4` model and its
source is known. `measure.py` takes the model path as an argument, so the
owner can also run the 61.5 GB file. If that file does not load, the JSON
records the error text.

Note: the pinned oracle turns off the full-file prefetch by itself only when
GPU layers are in use (code reading,
[`src/llama-model.cpp`](https://github.com/ggml-org/llama.cpp/blob/7e99755453eb8bde3054c969bc737ae8c5433268/src/llama-model.cpp)
lines 2045 to 2054). On the Pi (`-ngl 0`) it would ask the kernel to read the
full file. `baseline/build.sh` therefore applies a one-line patch to the
pinned source: an environment variable that sets `prefetch = false`. This is
the v1 method (`MINI_DEMAND_PAGE`), written again in the new directory. The
JSON records that the variable was set and the major page faults at the end
of the load.

## 5. Directory layout

```
08-intellect4-pi5/
  PLAN.md  README.md  REPORT.md  Makefile
  baseline/   build.sh  measure.py  RUNBOOK.md          (Gate 1)
  oracle/     pin, converter wrapper, quantize recipe, RUNBOOK.md   (Gate 2)
  store/      pack.py  verify.py  FORMAT.md             (Gate 2)
  tests/      make_tiny.py, test_store.py, test_kernels.py, test_parity.py, fixtures/
  ref/        NumPy reference forward pass (test tool only)
  engine/     *.S and *.inc (the ARM64 engine)          (Gate 3)
  pi/         experiment.py  RUNBOOK.md                 (Gate 3)
.github/workflows/intellect4-pi5.yml
```

No weights, GGUF files or large binaries go into Git. The root `.gitignore`
already ignores `*.gguf`, `*.safetensors`, `*.bin`, `build/`, `models/`.
Test fixtures are small JSON files (token IDs, logits of a few positions).

## 6. Expert store format (Gate 2)

One file. Little-endian. All region offsets are multiples of 4096.

| Region | Content |
|---|---|
| Header (4096 bytes) | Magic, version, model dimensions, offsets and lengths of the other regions, SHA-256 of the manifest, SHA-256 of the source GGUF tensor directory. |
| Binary index | Fixed-size records for the assembly loader: one per shared tensor (name hash, dtype, shape, offset, length) and one per layer for the expert extents (base offset, extent length, offset and length of the three parts, dtype). The engine does not parse JSON. |
| JSON manifest | For tools and people: each tensor and each expert part with offset, length, dtype, shape and SHA-256. Also the source file names and the quantization recipe. About 34,300 entries, about 7 MB (estimated). |
| Shared tensors | Each tensor that is not a routed expert, each at a 4 KiB boundary, bytes equal to the GGUF. |
| Expert extents | One contiguous extent for each (layer, expert): gate part, up part, down part. Each extent starts at a 4 KiB boundary and its length is a multiple of 4 KiB. 43 × 256 = 11,008 extents. |

Rules:

- `pack.py` copies bytes. It does not decode or re-quantize. Expert `e` of a
  stacked GGUF tensor is the byte range `[e × n / 256, (e + 1) × n / 256)`.
- `pack.py` streams in fixed chunks (8 MiB). Peak RAM does not depend on the
  model size.
- `verify.py` reads the GGUF again and compares the SHA-256 of each source
  range with the manifest and with the bytes in the store. It also checks
  that the binary index and the JSON manifest agree.
- CI: pack and verify a tiny model; change one byte and check that
  `verify.py` fails.

## 7. Engine design (Gate 3)

One static binary from `.S` files. No libc.

- **Interface:** token IDs in, token IDs out, as little-endian `u32` frames
  on stdin and stdout (pipes). Commands: feed tokens, generate N tokens
  greedy, save state, load state, reset, quit. Pipes work under
  `qemu-aarch64` and need no socket syscalls. Text rendering stays outside.
- **Store loader:** reads the header and the binary index. Maps the shared
  region. Reads one embedding row per token (not resident).
- **Expert cache:** fixed RAM budget given on the command line, extents in
  4 KiB-aligned buffers, LRU eviction, hit and miss counters.
- **I/O:** `io_uring` with `O_DIRECT` for expert extents; the 6 reads of a
  layer go in one submit. The 18 reads of the hash layers start as soon as
  the token ID is known. Fallback: `mmap` and `madvise(MADV_WILLNEED)`. The
  engine probes at start and logs which path it uses.
- **Kernels (NEON and dotprod):** `IQ1_S` × `Q8_K` and `Q8_0` × `Q8_0`
  matrix-vector products with the same integer arithmetic as ggml, activation
  quantizers (`Q8_K`, `Q8_0`), `F32` matrix-vector, RMS norm, SiLU, softplus,
  square root, exp for softmax, RoPE.
- **Model:** hyper-connection mix with Sinkhorn, attention (sliding window,
  ratio 4 with indexer top-k, ratio 128), KV cache, router (hash and learned),
  shared expert, head, greedy argmax.
- **KV state:** save and load to a file on NVMe. Test: save, start a new
  process, load, continue; the tokens must equal an uninterrupted run.
- **Routing observer:** one CSV line per position and layer with the 6
  selected expert IDs, in the v1 style.
- **Threads:** the first version is single-thread. Threads (`clone`, `futex`)
  come after token agreement, and only split matrix rows between workers, so
  results stay bit-identical.

RAM budget on the Pi for recipe A (estimated): dense and head 6.7 GiB, expert
cache 6 GiB (1311 experts, 11.9% of 11,008), KV cache and work buffers below
0.5 GiB, system 1 GiB. Total about 14.2 GiB of 16.

## 8. Test strategy

1. **Tiny model generator** (`tests/make_tiny.py`): random model with the
   INTELLECT-4 structure, written directly as a quantized GGUF (random valid
   `IQ1_S` and `Q8_0` blocks), so CI needs no quantizer and no importance
   matrix. Small vocabulary, 5 layers that cover the three attention types
   and the hash layers, a window and top-k small enough that a 40-token
   prompt uses compression and the indexer. Row lengths are multiples of 256.
   It obeys the two constraints in 3.4.
2. **Store tests:** pack, verify, tamper test (section 6).
3. **Kernel unit tests:** each assembly kernel runs under `qemu-aarch64 -cpu cortex-a76`
   against NumPy. Integer kernels: exact equality. Float kernels: relative
   error 1e-6, the repository convention.
4. **NumPy reference** (`ref/`): a plain forward pass written from the
   DeepSeek reference code. It must agree with the oracle on the tiny model
   before any assembly for the model is written. It finds errors in our
   reading of the architecture early.
5. **Oracle agreement on the tiny model:** fixed prompt set. Pass means
   identical greedy token IDs for each prompt and logits within the
   tolerance. Proposed tolerance: maximum absolute logit difference 1e-3.
   A prompt is only in the set if the oracle's margin between the first and
   second token is more than 10 times the tolerance at each step; the
   generator records each prompt that it rejects.
6. **CI jobs:** store tests; engine under qemu (GNU and clang builds);
   engine native on `ubuntu-24.04-arm` (also tries the `io_uring` path); a
   job that builds the pinned oracle (with a build cache) and checks that the
   committed fixtures are still what the oracle produces.
7. **On the Pi:** `pi/experiment.py` runs the oracle and the engine on the
   real model with the same token IDs, compares tokens and routes, writes one
   JSON file, and prints `PASS token agreement`.

## 9. Performance expectations

All values in this section are **estimated**. Gate 1 replaces them with
measured values.

- Weight bytes that one generated token reads: 1.27 GB of experts, 6.64 GB of
  dense matrices, 0.56 GB of head. The dense part is the larger cost and no
  expert cache removes it.
- A token with no cache hits reads 258 × 4.92 MB = 1.27 GB from NVMe: about
  1.6 s at 800 MB/s or 3.2 s at 400 MB/s.
- Engine speed: 2 to 8 seconds per token. Low confidence.
- KV state is small: the model keeps one 512-value vector per token in the
  window and compressed entries outside it.
- v1 reference point (measured in v1, different and much smaller model):
  217.48 s for 335 positions.

## 10. Open risks

1. **Attention and KV cache in assembly.** Three attention types, the indexer
   top-k and the compressed state are about 4,000 lines of C++ in the oracle.
   This is the largest part of Gate 3 and the most probable cause of delay.
   Mitigation: NumPy reference first, then one component at a time.
2. **Token agreement.** The oracle quantizes activations before each integer
   product, stores KV in 16-bit floats by default (`type_k = GGML_TYPE_F16`,
   code reading), and rotates indexer keys.
   The engine must copy the first two. Float sums can still differ in the
   last bits. A top-k selection or an argmax near a tie can then differ.
   Mitigation: same arithmetic order as ggml where practical, margin rule for
   test prompts, and a report of the first position that differs.
3. **Quality at `IQ1_S`.** Not measured for INTELLECT-4. It can be too low
   for agent work in Gate 4.
4. **Importance matrix from the base model.** An approximation; see 4.3.
5. **Converter patch on real weights.** Tested only on a synthetic
   checkpoint. The real run needs about 569 GB download, 569 GB for the
   intermediate GGUF and 124 GB for outputs (estimated).
6. **`io_uring`.** It is not available under `qemu-user`, and container
   security profiles can block it. CI under qemu tests the fallback path
   only. The native CI job and the Pi test the `io_uring` path. Gate 1
   records the Pi kernel version.
7. **Speed.** The dense part alone can make the result slow (section 9).
8. **No network on the Pi.** `build.sh` cannot download. The runbook has a
   step on a networked machine that makes a source archive with a checksum;
   the Pi builds from the archive.
9. **Repository policy.** `CONTRIBUTING.md` says one pull request is one
   feature. The brief asks for one branch and one draft pull request for all
   gates. This plan follows the brief, with one commit group per gate.
10. **`renderers` support.** The INTELLECT-4 model card says the public
    release of `renderers` with INTELLECT-4 support is still to come. This
    affects Gate 4, not Gates 1 to 3.

## 11. Order of work after approval

| Gate | Output | Acceptance |
|---|---|---|
| 1 | `baseline/build.sh`, `baseline/measure.py`, `baseline/RUNBOOK.md` | The owner runs one command and returns one JSON file. |
| 2 | `oracle/` scripts and runbook, `store/pack.py`, `store/verify.py`, `store/FORMAT.md`, tiny-model tests, CI workflow | Pack and verify pass on the tiny model in CI. |
| 3 | `ref/`, `engine/`, `tests/`, `pi/experiment.py`, `pi/RUNBOOK.md` | CI green on the tiny model. The on-Pi runbook is complete. |
| Final | `REPORT.md` | Complete, measured, estimated, failed, and the inputs for Gate 4. |
