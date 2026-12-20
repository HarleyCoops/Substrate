# Substrate Pi 5 v2 Plan: INTELLECT-4 ARM64 Assembly Inference Engine

## 1. Scope and Repository Rules

This plan covers **Step 0** and specifies the implementation of **Gates 1, 2, and 3** for running Prime Intellect's **INTELLECT-4** offline on a 16 GB Raspberry Pi 5 with a 1 TB external NVMe SSD using a handwritten ARM64 assembly inference engine.

All work adheres to the following constraints:

- **Branch and PR**: All commits land on branch `pi5-v2-intellect4` via a draft PR; nothing is pushed to `main`.
- **Frozen v1 baseline**: `00-engine/inkling2/pi5` and its recorded artifacts in `assets/` remain untouched.
- **Single directory**: All new work resides under `08-intellect4-pi5/`, following the repository's two-digit numbered top-level naming (`00-engine` through `07-spec-sass`).
- **No weights or large binaries in Git**: `08-intellect4-pi5/.gitignore` excludes `*.gguf`, `*.store`, `*.bin`, `*.ckpt`, and `build/`; Git LFS is not used; no Hugging Face uploads or model card edits are performed.
- **Offline on-Pi execution**: Every on-Pi step ships an executable script and a `RUNBOOK.md` producing a single JSON report for the owner to run and return.
- **Measurement discipline**: Every numerical figure in this plan and subsequent reports is explicitly labeled **(measured)** or **(estimated)**.
- **Out of scope for Gates 1-3**: Prime Agent and `renderers` integration on the Pi belong to Gate 4 (tracked only as interface requirements in `REPORT.md`).

```mermaid
flowchart LR
    HF["PrimeIntellect/INTELLECT-4-BF16<br/>(Large Host)"] --> CONV["Gate 2: Reference Converter<br/>+ llama-quantize"]
    CONV --> GGUF["Oracle GGUF<br/>(I4-IQ1S-Q8)"]
    GGUF --> PACK["store/pack.py + verify.py<br/>(Streaming Repack, Zero Requant)"]
    PACK --> STORE["4 KiB-Aligned Expert Store<br/>(NVMe SSD)"]
    GGUF --> ORACLE["Reference Oracle<br/>(Pinned llama.cpp CPU)"]
    STORE --> ENG["Gate 3: Handwritten ARM64 Engine<br/>(io_uring O_DIRECT + LRU + NEON/dotprod)"]
    ENG --> CMP["Token & Logit Parity Check<br/>(CI Tiny Model + Pi 5 Runbook)"]
    ORACLE --> CMP
```

---

## 2. Recorded Substrate Assembly and Testing Conventions

From [`README.md`](../README.md), [`UPSTREAM.md`](../UPSTREAM.md), [`Makefile`](../Makefile), [`CONTRIBUTING.md`](../CONTRIBUTING.md), [`00-engine/`](../00-engine/README.md), [`01-qwen3-inference/`](../01-qwen3-inference/README.md), [`01-qwen3-inference/arm64/`](../01-qwen3-inference/arm64/README.md), [`shared/arm64/`](../shared/arm64/Makefile), [`02-baremetal-os/arm64/`](../02-baremetal-os/arm64/Makefile), and the frozen Pi 5 v1 guide [`00-engine/inkling2/pi5/README.md`](../00-engine/inkling2/pi5/README.md):

| Aspect | Recorded Convention in Substrate | Plan for `08-intellect4-pi5` |
|---|---|---|
| **Assembler** | GNU `as` (`$(CROSS_COMPILE)as -march=armv8-a --fatal-warnings` in `01-qwen3-inference/arm64/Makefile`) and Clang integrated assembler (`clang --target=aarch64-linux-gnu -nostdlib -static -fuse-ld=lld -Wl,-z,noexecstack -x assembler` in `.github/workflows/ci.yml`). Pure GAS directives (`.include`, `.equ`, `.set`, `.macro`, `.irp`); `:lo12:` relocation modifiers on constant-table offsets so both GNU `as` and LLVM `clang` assemble cleanly (`shared/arm64/math.S`). | Assemble with `$(CROSS_COMPILE)as -march=armv8.2-a+dotprod --fatal-warnings` (Cortex-A76 supports ARMv8.2-A, NEON, FP16, and `sdot`/`udot`, with no SVE) and verify under Clang/LLD in CI. |
| **Linker & ELF** | `$(CROSS_COMPILE)ld -static -z noexecstack`. Verified via `readelf -d` reporting `There is no dynamic section in this file.` | Freestanding static AArch64 Linux ELF64 (`build/intellect4-pi5`) with `-static -z noexecstack` and automated `readelf -d` static-audit gate. |
| **`libc` / Runtime** | Zero `libc`, zero `libm`, zero C/C++ runtime inside core inference binaries (`_start` parses `argc`/`argv` directly from `sp`; math polynomials live in `shared/arm64/math.S`). | Strictly `0` `libc` and `0` dynamic libraries. Reuse shared routines in `../../shared/arm64` via `vpath` where signatures match (`fast_expf`, `fast_sincos_f64`, `rmsnorm`). |
| **Syscalls** | Direct Linux AArch64 `svc #0` with syscall number in `x8` (`01-qwen3-inference/arm64/syscalls.S` and `constants.inc`): `openat=56`, `close=57`, `read=63`, `write=64`, `fstat=80`, `exit=93`, `munmap=215`, `mmap=222`, retrying `EINTR` (`-4`). | Extend Linux AArch64 `svc #0` wrappers with `pread64=67`, `pwrite64=68`, `fsync=82`, `futex=98`, `socket=198`, `bind=200`, `listen=201`, `accept=202`, `clone=220`, `madvise=233`, `io_uring_setup=425`, `io_uring_enter=426`, and `io_uring_register=427`. |
| **ABI & Registers** | AAPCS64 (`x0-x7` arguments, `x19-x28` and `x29`/`x30` preserved, low 64 bits `d8-d15` of `v8-v15` preserved, 16-byte `sp` alignment). | Enforce AAPCS64 across all kernels; poison `d8-d15` with distinct canaries (`0x5a5a...`) and verify preservation after every kernel call (`checked_call` pattern from `shared/arm64/test_math.S`). |
| **Loader Safety** | `model_check` (`01-qwen3-inference/arm64/transformer.S`) validates magic, version, alignment, dimensions, and 64-bit `offset <= file_size` and `length <= file_size - offset` before dereferencing any pointer; invalid inputs exit with status `2` and `error:` on stderr. | Full 64-bit overflow-safe bounds check on store header, manifest index, shared tensors, expert extents, and KV state files before execution. |
| **Tests & CI** | 1) Pure-ASM kernel binary stdin/stdout harnesses checked against NumPy (`shared/arm64/test_math.S`, `test_edges.py`). 2) `--wrap=argmax_f32` link-time probe dumping prefill logits (`test_logits.S`). 3) Synthetic tiny-model parity and malformed-file rejection under `qemu-aarch64` (`test_parity.py`). 4) Pi 5 v1 CSV route logging (`SUBSTRATE_ROUTES`) and `PASS token ... agreement` (`00-engine/inkling2/pi5/experiment.py`). | Replicate all four test layers under `qemu-aarch64 -cpu cortex-a76` (and native ARM64 runners), comparing against both NumPy and pinned `llama.cpp`. |

---

## 3. Primary-Source Verification Findings

### 3.1 INTELLECT-4 Architecture

Verified from the primary Hugging Face repositories and reference implementation:

- **MXFP8 repository**: [PrimeIntellect/INTELLECT-4](https://huggingface.co/PrimeIntellect/INTELLECT-4) (commit `443d0b7be99c37a3fd7a7bbdce1fb29ccb8c3a57`), [`config.json`](https://huggingface.co/PrimeIntellect/INTELLECT-4/blob/443d0b7be99c37a3fd7a7bbdce1fb29ccb8c3a57/config.json), [`generation_config.json`](https://huggingface.co/PrimeIntellect/INTELLECT-4/blob/443d0b7be99c37a3fd7a7bbdce1fb29ccb8c3a57/generation_config.json), [`tokenizer_config.json`](https://huggingface.co/PrimeIntellect/INTELLECT-4/blob/443d0b7be99c37a3fd7a7bbdce1fb29ccb8c3a57/tokenizer_config.json), [`tokenizer.json`](https://huggingface.co/PrimeIntellect/INTELLECT-4/blob/443d0b7be99c37a3fd7a7bbdce1fb29ccb8c3a57/tokenizer.json), [`model.safetensors.index.json`](https://huggingface.co/PrimeIntellect/INTELLECT-4/blob/443d0b7be99c37a3fd7a7bbdce1fb29ccb8c3a57/model.safetensors.index.json).
- **BF16 repository**: [PrimeIntellect/INTELLECT-4-BF16](https://huggingface.co/PrimeIntellect/INTELLECT-4-BF16) (commit `8864ca58f881f4f9190f45b478aa86d79201d30d`), [`config.json`](https://huggingface.co/PrimeIntellect/INTELLECT-4-BF16/blob/8864ca58f881f4f9190f45b478aa86d79201d30d/config.json), [`model.safetensors.index.json`](https://huggingface.co/PrimeIntellect/INTELLECT-4-BF16/blob/8864ca58f881f4f9190f45b478aa86d79201d30d/model.safetensors.index.json).
- **Base model**: [deepseek-ai/DeepSeek-V4-Flash-Base](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-Base) (commit `8855555deef230a27a21a8d6f294b7b7497759b6`), [`config.json`](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-Base/blob/8855555deef230a27a21a8d6f294b7b7497759b6/config.json).
- **Reference C++ graph**: [`ggml-org/llama.cpp` `src/models/deepseek4.cpp`](https://github.com/ggml-org/llama.cpp/blob/165d8a2fefaffe02335ca2c98a225c6b1158b04a/src/models/deepseek4.cpp) and [`src/llama-kv-cache-dsv4.cpp`](https://github.com/ggml-org/llama.cpp/blob/165d8a2fefaffe02335ca2c98a225c6b1158b04a/src/llama-kv-cache-dsv4.cpp).

| Parameter | Verified Value | Status | Primary Source |
|---|---|---|---|
| `architectures` / `model_type` | `DeepseekV4ForCausalLM` / `deepseek_v4` (`LLM_ARCH_DEEPSEEK4`) | measured | `PrimeIntellect/INTELLECT-4-BF16/config.json` |
| Total / active parameters | `284,332,230,231` (`284.33B`) total (`7.307B` shared + `277.025B` routed); `13,799,622,231` (`13.80B`) active per token (`7.307B` shared + `6.493B` active top-6 routed) | measured | Exact tensor-shape sum from `INTELLECT-4-BF16` safetensors headers |
| Checkpoint sizes | BF16: `568,754,620,764` B (`568.75 GB`, `34,223` tensors, 44 shards); MXFP8: `296,280,377,692` B (`296.28 GB`, `67,548` tensors, 44 shards) | measured | `model.safetensors.index.json` (`metadata.total_size`) |
| Layers (`num_hidden_layers`) | `43` main decoder layers (`layers.0` .. `layers.42`). Although `num_nextn_predict_layers = 1` remains in `config.json`, `0` `mtp.*` tensors exist in either INTELLECT-4 checkpoint (`deepseek4.cpp:13-19` disables `n_layer_nextn` when `mtp` weights are absent). | measured | `config.json` and `model.safetensors.index.json` |
| Hidden & FFN dimensions | `hidden_size = 4096`, `moe_intermediate_size = 2048`, `mlp_bias = false`, `rms_norm_eps = 1e-6`, untied `embed.weight` and `head.weight` (`[129280, 4096]` each) | measured | `config.json` and Shard 1 safetensors header |
| Expert counts & activation | `n_routed_experts = 256` (`11,008` physical routed experts across 43 layers), `n_shared_experts = 1`, `num_experts_per_tok = 6`, `hidden_act = "silu"` with symmetric/upper SwiGLU clamping `swiglu_limit = 10.0` on routed and shared experts | measured | `config.json` and `deepseek4.cpp:29-32` |
| Router type | **Hybrid**: `num_hash_layers = 3` (`layers.0..2` select 6 experts via static `tid2eid` `[129280, 6]` token-ID lookup table, weighted by `sqrt(softplus(gate_inp @ x))`); `layers.3..42` (40 layers) use a learned router (`scoring_func = "sqrtsoftplus"`, `topk_method = "noaux_tc"`, `ffn.gate.bias` selection bias, `norm_topk_prob = true`, `routed_scaling_factor = 1.5`) | measured | `config.json`, `model.safetensors.index.json`, `deepseek4.cpp:1313-1331`, `llama-graph.cpp:2493-2508` |
| Attention geometry | `num_attention_heads = 64`, `num_key_value_heads = 1` (single shared `512`-dim vector serving as both `K` and `V`), `head_dim = 512`, `qk_rope_head_dim = 64` (`partial_rotary_factor = 0.125`, applied to offset `448..511`), inverse RoPE (`ggml_rope_ext_back`) on attention output before `wo_a`, per-head `attn_sink` `[64]`, Q-LoRA `wq_a [4096->1024]` + `q_norm [1024]` + `wq_b [1024->32768]` + parameterless head RMSNorm, KV `wkv [4096->512]` + `kv_norm [512]`, grouped O-LoRA `o_groups = 8`, `o_lora_rank = 1024` (`wo_a [8, 4096->1024]`, `wo_b [8192->4096]`) | measured | `config.json` and `deepseek4.cpp:106-117, 878, 914-960, 1227-1243` |
| Attention layer schedule | Layers `0, 1` (`2` layers): `sliding_attention` (`ratio = 0`, `sliding_window = 128`, `rope_theta = 10,000`). Even layers `2, 4, ..., 42` (`21` layers): `compressed_sparse_attention` (CSA, `ratio = 4`, 8-token overlap compressor + Lightning Indexer `index_n_heads = 64`, `index_head_dim = 128`, `index_topk = 512` with Walsh-Hadamard transform + YaRN RoPE `compress_rope_theta = 160,000`, `factor = 16`, `orig_ctx = 65,536`, `beta_fast = 32`, `beta_slow = 1`). Odd layers `3, 5, ..., 41` (`20` layers): `heavily_compressed_attention` (HCA, `ratio = 128`, 128-token block softmax compressor + YaRN RoPE `160,000`). | measured | `config.json` (`layer_types`, `compress_ratios`, `rope_parameters`) and `deepseek4.cpp:516-885` |
| Hyper-Connections (mHC) | `hc_mult = 4` streams (`16,384`-dim flattened state), `hc_sinkhorn_iters = 20`, `hc_eps = 1e-6`. Per sublayer (`hc_attn_*`, `hc_ffn_*`): parameterless RMSNorm over `16,384` -> linear `[16384 -> 24]` -> `pre [4]` (`sigmoid + 1e-6`), `post [4]` (`2 * sigmoid`), `comb [4, 4]` (row softmax `+ 1e-6`, col-norm, 19 row/col Sinkhorn steps). Final head (`hc_head_*`): RMSNorm `16,384` -> linear `[16384 -> 4]` -> `sigmoid + 1e-6` stream collapse before `norm.weight` and `head.weight`. | measured | `config.json` and `deepseek4.cpp:325-514` |
| Tokenizer & stop tokens | Byte-level BPE (`vocab_size = 129,280`: `128,000` base tokens, `127,741` merges, `1,283` added tokens; `tokenizer.ggml.pre = "joyai-llm"`). `bos_token_id = 0`, `eos_token_id = [1, 128016]` (`1` = `<\|end_of_sentence\|>`, `128016` = `<\|return\|>`), `pad_token_id = 1`. `70` added tokens (`128000..128016`, `128800..128852`) are specific to Prime Intellect's RLM format. No Jinja template; external rendering uses [`PrimeIntellect-ai/renderers`](https://github.com/PrimeIntellect-ai/renderers). | measured | `tokenizer.json`, `tokenizer_config.json`, `generation_config.json`, [`INTELLECT-4/README.md`](https://huggingface.co/PrimeIntellect/INTELLECT-4/blob/443d0b7be99c37a3fd7a7bbdce1fb29ccb8c3a57/README.md) |

### 3.2 Is the Router Predictable from Token IDs ("Hash-Routed"), or Learned?

**It is a 3-layer / 40-layer hybrid** (verified from [`config.json`](https://huggingface.co/PrimeIntellect/INTELLECT-4-BF16/blob/8864ca58f881f4f9190f45b478aa86d79201d30d/config.json), [`model.safetensors.index.json`](https://huggingface.co/PrimeIntellect/INTELLECT-4-BF16/blob/8864ca58f881f4f9190f45b478aa86d79201d30d/model.safetensors.index.json), and [`deepseek4.cpp#L149-L155`](https://github.com/ggml-org/llama.cpp/blob/165d8a2fefaffe02335ca2c98a225c6b1158b04a/src/models/deepseek4.cpp#L149-L155) / [`#L1313-L1331`](https://github.com/ggml-org/llama.cpp/blob/165d8a2fefaffe02335ca2c98a225c6b1158b04a/src/models/deepseek4.cpp#L1313-L1331)):

1. **Layers `0, 1, 2` (`num_hash_layers = 3`, 6.98% of layers — measured) are token-ID lookup-routed for expert selection**:
   - Each of layers `0..2` stores `layers.{0,1,2}.ffn.gate.tid2eid` (`I32` shape `[6, 129280]` in GGUF `blk.{0,1,2}.ffn_gate_tid2eid.weight`, `3,102,720` B per layer — measured).
   - For any text token ID `t`, the 6 selected expert IDs in layers `0, 1, 2` are `tid2eid[t, 0..5]`, known **before** embedding lookup begins. Our engine can issue `io_uring` `O_DIRECT` prefetches for all `3 * 6 = 18` layer `0..2` experts at step start with 100% selection accuracy.
   - Note that layers `0..2` still compute `probs = sqrt(softplus(ffn_gate_inp @ ffn_norm))` to weight those 6 pre-selected experts (normalized to sum to 1, then multiplied by `routed_scaling_factor = 1.5`).
2. **Layers `3..42` (`40` layers, 93.02% of layers — measured) are learned and hidden-state dependent**:
   - They have no `tid2eid` table. Instead, `logits = ffn_gate_inp @ ffn_norm` (`[256]`), `probs = sqrt(ln(1 + exp(logits)))` (`sqrtsoftplus`), top-6 indices are chosen over `probs + exp_probs_b.bias` (`noaux_tc`, flat across all 256 experts since `n_group` is unset), and the selected experts' **unbiased** `probs` are normalized and scaled by `1.5`.
   - Consequently, layers `3..42` cannot be deterministically pre-computed from token IDs alone; they require the fixed-budget LRU cache (and optional empirical residency hints from observed routing traces, continuing the v1 Substrate hypothesis).

### 3.3 Does Upstream `llama.cpp` Support DeepSeek-V4-Flash Now?

**Yes.** Upstream [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp) natively implements `LLM_ARCH_DEEPSEEK4` (`"deepseek4"`), verified at commit [`165d8a2fefaffe02335ca2c98a225c6b1158b04a`](https://github.com/ggml-org/llama.cpp/commit/165d8a2fefaffe02335ca2c98a225c6b1158b04a) (2026-12-20):

- Architecture & tensor definitions: [`src/llama-arch.h`](https://github.com/ggml-org/llama.cpp/blob/165d8a2fefaffe02335ca2c98a225c6b1158b04a/src/llama-arch.h), [`src/llama-arch.cpp#L94`](https://github.com/ggml-org/llama.cpp/blob/165d8a2fefaffe02335ca2c98a225c6b1158b04a/src/llama-arch.cpp#L94)
- Full 43-layer graph (mHC Sinkhorn, SWA/CSA/HCA, Lightning Indexer, `tid2eid` + `sqrtsoftplus` MoE, SwiGLU clamp): [`src/models/deepseek4.cpp`](https://github.com/ggml-org/llama.cpp/blob/165d8a2fefaffe02335ca2c98a225c6b1158b04a/src/models/deepseek4.cpp)
- Compressed KV & Lightning Indexer cache: [`src/llama-kv-cache-dsv4.cpp`](https://github.com/ggml-org/llama.cpp/blob/165d8a2fefaffe02335ca2c98a225c6b1158b04a/src/llama-kv-cache-dsv4.cpp)
- Converter: [`conversion/deepseek.py#L532`](https://github.com/ggml-org/llama.cpp/blob/165d8a2fefaffe02335ca2c98a225c6b1158b04a/conversion/deepseek.py#L532) (`DeepseekV4Model`)

We pin upstream `ggml-org/llama.cpp` at `165d8a2fefaffe02335ca2c98a225c6b1158b04a` as the CPU reference oracle (built with `-DGGML_CPU_ARM_ARCH=armv8.2-a+dotprod`, CUDA/Vulkan/KleidiAI/OpenMP off, matching v1 [`00-engine/inkling2/pi5/build.sh`](../00-engine/inkling2/pi5/build.sh)). Neither [`antirez/llama.cpp-deepseek-v4-flash`](https://github.com/antirez/llama.cpp-deepseek-v4-flash) (last pushed 2026-04-27) nor the WIP branch in [Discussion #22376](https://github.com/ggml-org/llama.cpp/discussions/22376) is required for runtime execution.

### 3.4 Can That Converter Read `INTELLECT-4` Unmodified?

**No — two small, verified incompatibilities block unmodified conversion of both `PrimeIntellect/INTELLECT-4-BF16` and `PrimeIntellect/INTELLECT-4`**, while tensor naming and BPE pre-tokenization already match:

1. **Hardcoded `MXFP4` `.scale` assumption on routed experts**:
   - Upstream [`conversion/deepseek.py#L728-L753`](https://github.com/ggml-org/llama.cpp/blob/165d8a2fefaffe02335ca2c98a225c6b1158b04a/conversion/deepseek.py#L728-L753) (`_write_mxfp4_expert_tensor`) and `antirez`'s [`convert_hf_to_gguf.py#L9561-L9564`](https://github.com/antirez/llama.cpp-deepseek-v4-flash/blob/2f2d44052b7d/convert_hf_to_gguf.py#L9561-L9564) unconditionally require `layers.{bid}.ffn.experts.{eid}.w{1,2,3}.scale` (packed FP4 + E8M0 from `DeepSeek-V4-Flash-Base`).
   - [`PrimeIntellect/INTELLECT-4-BF16`](https://huggingface.co/PrimeIntellect/INTELLECT-4-BF16/blob/8864ca58f881f4f9190f45b478aa86d79201d30d/model.safetensors.index.json) stores pure `BF16` `.weight` tensors with **no `.scale` tensors**, raising `KeyError`.
   - [`PrimeIntellect/INTELLECT-4`](https://huggingface.co/PrimeIntellect/INTELLECT-4/blob/443d0b7be99c37a3fd7a7bbdce1fb29ccb8c3a57/model.safetensors.index.json) uses ModelOpt `MXFP8` with `.weight_scale` tensors (FP8 E4M3, not packed FP4), also raising `KeyError`.
2. **Nested `transformers` 5.20.2 `rope_parameters` (`main` / `compress`)**:
   - `DeepSeek-V4-Flash-Base` (`transformers` 4.57.1) provided top-level `"rope_scaling"`. Both `INTELLECT-4` configs (`transformers` 5.20.2) omit `"rope_scaling"` and nest YaRN settings under `"rope_parameters": {"compress": {...}, "main": {...}}`.
   - Upstream [`conversion/deepseek.py#L551-L555`](https://github.com/ggml-org/llama.cpp/blob/165d8a2fefaffe02335ca2c98a225c6b1158b04a/conversion/deepseek.py#L551-L555) and [`conversion/base.py#L2040-L2075`](https://github.com/ggml-org/llama.cpp/blob/165d8a2fefaffe02335ca2c98a225c6b1158b04a/conversion/base.py#L2040-L2075) check `self.rope_parameters.get("full_attention", self.rope_parameters)` and `raw_hparams.get("rope_scaling")`, finding neither and **silently omitting all `deepseek4.rope.scaling.*` YaRN keys** from the output GGUF.
3. **Verified compatible without changes**:
   - All `34,223` tensor names in `INTELLECT-4-BF16` match `DeepseekV4Model._map_dsv4_tensor_name` (`embed.weight`, `head.weight`, `norm.weight`, `hc_head_*`, `layers.{0..42}.*`).
   - `INTELLECT-4`'s `tokenizer.json` produces pre-tokenizer SHA-256 `b4b8ca1f9769494fbd956ebc4c249de6131fb277a4a3345a7a92c7dd7a55808d` (measured), which resolves directly to `"joyai-llm"` in [`conversion/base.py#L2533-L2535`](https://github.com/ggml-org/llama.cpp/blob/165d8a2fefaffe02335ca2c98a225c6b1158b04a/conversion/base.py#L2533-L2535) while preserving all `129,280` tokens including the `70` RLM control tokens.

**Gate 2 conversion solution**: `08-intellect4-pi5/store/convert_intellect4.py` subclasses/patches `DeepseekV4Model` from pinned upstream `llama.cpp` to (a) stream-stack `BF16` (from `PrimeIntellect/INTELLECT-4-BF16`, preferred lossless source) or dequantized `MXFP8` (`.weight_scale` from `PrimeIntellect/INTELLECT-4`) routed experts `[256, out, in]` one `(layer, proj)` at a time into `BF16`/`F16` GGUF tensors, and (b) hoist `rope_parameters["compress"]` YaRN keys (`factor=16.0`, `original_max_position_embeddings=65536`, `beta_fast=32.0`, `beta_slow=1.0`, `attention_factor=1.0`) while keeping `rope_theta = 10000.0` and `compress_rope_theta = 160000.0`. Pinned `llama-quantize` then produces the final quantized oracle GGUF.

### 3.5 Smallest Usable Quantization and File Sizes

Primary-source GGUF header and blob audits across Hugging Face (`deepseek4` architecture):

| Build / Repository | Quantization Class | Total Size (Bytes) | Size (GB / GiB) | Status | Usability Finding |
|---|---|---:|---:|---|---|
| [`persadian/DeepSeek-V4-Flash-IQ1_S-XL`](https://huggingface.co/persadian/DeepSeek-V4-Flash-IQ1_S-XL) | `IQ1_S` / `Q2_K` / `Q8_0` | `61,540,805,344` | `61.54 GB` / `57.31 GiB` | **measured** | **UNUSABLE (Incomplete shard)**: GGUF header (`bytes 0..5,316,980`) has `split.no=0`, `split.count=2`, `split.tensors.count=1328`, `n_tensors=1066`. Blocks `35..42` (`262` tensors) are missing because shard 2 of 2 was never uploaded. |
| [`AtomicChat/DeepSeek-V4-Flash-0731-GGUF` (`AD-IQ1_M`)](https://huggingface.co/AtomicChat/DeepSeek-V4-Flash-0731-GGUF/tree/main/AD-IQ1_M) | `IQ1_S` + `IQ1_M` + `IQ2_XXS` + `Q6_K`/`Q8_0` | `70,243,645,152` | `70.24 GB` / `65.42 GiB` | **measured** | **Smallest complete existing GGUF** (`4` shards, `1,328` tensors, all `43` blocks; candidate #1 for Gate 1 Pi baseline). |
| [`AtomicChat/DeepSeek-V4-Flash-0731-GGUF` (`AD-IQ2_XXS`)](https://huggingface.co/AtomicChat/DeepSeek-V4-Flash-0731-GGUF/tree/main/AD-IQ2_XXS) | `IQ2_XXS` + `Q6_K`/`Q8_0` | `78,531,589,856` | `78.53 GB` / `73.14 GiB` | **measured** | Complete (`4` shards, `1,328` tensors). |
| [`unsloth/DeepSeek-V4-Flash-0731-GGUF` (`UD-IQ1_S`)](https://huggingface.co/unsloth/DeepSeek-V4-Flash-0731-GGUF/tree/main/UD-IQ1_S) | `IQ1_S` + `IQ2_XXS` + `IQ3_XXS` + `Q4_K`/`Q5_K`/`Q6_K`/`Q8_0` | `82,539,237,792` | `82.54 GB` / `76.87 GiB` | **measured** | Complete (`3` shards, `1,328` tensors, all `43` blocks; candidate #2 for Gate 1 Pi baseline). |
| [`antirez/deepseek-v4-gguf` (`IQ2XXS-w2Q2K...imatrix`)](https://huggingface.co/antirez/deepseek-v4-gguf) | `IQ2_XXS` (`w1,w3`) + `Q2_K` (`w2`) + `Q8_0`/`F16` | `86,720,111,488` | `86.72 GB` / `80.76 GiB` | **measured** | Complete single-file GGUF (`1,328` tensors, all `43` blocks, base-model derived; candidate #3 for Gate 1 Pi baseline). |
| **Chosen Gate 2/3 INTELLECT-4 Profile (`I4-IQ1S-Q8`)** | `IQ1_S` (`w1,w3`) + `IQ2_XXS` (`w2`) + `Q8_0` shared 2D + `F32` 1D/HC/router + `I32` `tid2eid` | `~67,760,000,000` | `~67.76 GB` / `63.11 GiB` | **estimated** | **Complete 43-layer single-file oracle GGUF and expert store** using strictly 5 GGML dtypes supported identically by `llama-quantize` (`--imatrix`) and our ARM64 NEON+dotprod assembly engine. |

---

## 4. Chosen Quantization and 16 GB Pi 5 Memory Budget

### 4.1 Quantization Profile (`I4-IQ1S-Q8`)

Community dynamic builds (`UD-IQ1_S`, `AD-IQ1_M`) mix 9 to 11 distinct GGML quantization formats across layers. Implementing 11 separate block dequantizers in handwritten assembly increases audit surface without reducing NVMe I/O. Instead, Gate 2 runs pinned `llama-quantize --imatrix` with explicit `--tensor-type`, `--token-embedding-type`, and `--output-tensor-type` rules so the oracle GGUF and the repacked expert store share **exact byte-for-byte weights** across a minimal **5-type palette**:

| Tensor Group | Shapes (Full Model) | GGML Type | Block Geometry | Bytes (Full Model, Estimated) | Rationale |
|---|---|---|---|---:|---|
| Routed `ffn_gate_exps` (`w1`) & `ffn_up_exps` (`w3`) | `43 * 256 * 2 * [4096, 2048]` | `IQ1_S` (`19`) | `256` weights -> `50` B (`1.5625` bpw) | `36,071,014,400` (`36.07 GB` / `33.59 GiB`) | Minimum viable bitrate for `179.3B` gate/up parameters; NEON 8-weight grid lookup + `sdot` vs `Q8_1`. |
| Routed `ffn_down_exps` (`w2`) | `43 * 256 * [2048, 4096]` | `IQ2_XXS` (`16`) | `256` weights -> `66` B (`2.0625` bpw) | `23,806,869,504` (`23.81 GB` / `22.17 GiB`) | Preserves upstream `llama-quantize` `MOSTLY_IQ1_S` `ffn_down -> IQ2_XXS` floor (`llama-quant.cpp:659`), preventing 1-bit down-projection collapse for only `+5.77 GB` on a 1 TB SSD. |
| Shared 2D projections (`token_embd`, `output`, `attn_*`, `compressor_*`, `indexer_*`, `ffn_*_shexp`) | `7,269,752,832` weights | `Q8_0` (`8`) *(or optional `Q4_0`)* | `32` weights -> `34` B (`8.5` bpw) | `7,724,112,384` (`7.72 GB` / `7.19 GiB`) | Always active on every token; executes directly on Cortex-A76 `sdot` INT8 dotprod with near-FP16 fidelity. *(Optional `Q4_0` variant cuts this to `4.09 GB` / `3.81 GiB` if a larger expert cache is preferred.)* |
| Norms, HC (`hc_*`), router (`ffn_gate_inp`, `exp_probs_b`), `attn_sinks`, `*_ape`, `indexer.proj` | `37,086,807` weights | `F32` (`0`) | `4` B/elem | `148,347,228` (`148.35 MB` / `141.48 MiB`) | High-sensitivity routing, Sinkhorn doubly-stochastic mixing, and compressor positional embeddings kept exact in FP32. |
| Hash routing tables (`blk.{0,1,2}.ffn_gate_tid2eid.weight`) | `3 * [6, 129280]` | `I32` (`26`) | `4` B/elem | `9,308,160` (`9.31 MB` / `8.88 MiB`) | Exact integer lookup tables for layers `0..2`. |

**Per-expert contiguous extent check (estimated)**:
- `w1` (`IQ1_S`, `8,388,608` weights) = `1,638,400` B (`400` x 4 KiB pages)
- `w3` (`IQ1_S`, `8,388,608` weights) = `1,638,400` B (`400` x 4 KiB pages)
- `w2` (`IQ2_XXS`, `8,388,608` weights) = `2,162,688` B (`528` x 4 KiB pages)
- **Total per `(layer, expert)` extent**: `5,439,488` B (`5.1875 MiB` = **`1,328` exact 4 KiB pages**, `0` bytes padding wasted, naturally aligned for `O_DIRECT` DMA).

### 4.2 16 GB Raspberry Pi 5 RAM Allocation (Estimated at 4,096 Context)

Because DeepSeek-V4-Flash uses a single shared `512`-dim KV vector (`K == V`), a `128`-token sliding window for raw tokens, `4:1` CSA compression on 21 layers, and `128:1` HCA compression on 20 layers, its runtime KV + compressor + indexer state is remarkably compact (`< 256 MiB` even at `8,192` tokens in FP32/FP16 — estimated):

| RAM Component | Footprint (`Q8_0` Shared, Estimated) | Footprint (`Q4_0` Shared Option, Estimated) | Notes |
|---|---:|---:|---|
| Linux kernel, page tables, `io_uring` rings | `1.50 GiB` | `1.50 GiB` | No GUI, no network services, `swappiness=0` recommended in runbook |
| Resident shared trunk (`attn`, `shexp`, `HC`, `output`, active `embed` pages) | `6.85 GiB` | `3.70 GiB` | `token_embd` (`536 MiB` `Q8_0`) is demand-paged (1 row = `4,352` B/tok); rest locked/advised resident |
| KV + CSA + HCA + LID state + 4-stream HC scratch (`ctx = 4096`) | `0.25 GiB` | `0.25 GiB` | Raw SWA `43 * 128 * 512 * 4` B = `11 MiB`; CSA `21 * 1024 * 512 * 4` B = `42 MiB`; LID `21 * 1024 * 128 * 4` B = `10.5 MiB`; HCA + overlap state + scratch `< 180 MiB` |
| **Fixed-budget LRU Expert Cache** (`mmap` `MAP_ANONYMOUS`, 4 KiB-aligned slots) | **`6.50 GiB`** (`1,282` experts, `11.6%` of `11,008`) | **`9.50 GiB`** (`1,873` experts, `17.0%` of `11,008`) | Configurable via `--cache-mib` CLI flag; zero OS page-cache pollution when `O_DIRECT` is active |
| Free safety headroom (preventing OOM / swap) | `0.90 GiB` | `1.05 GiB` | Verified via `/proc/meminfo` and peak RSS |
| **Total Pi 5 Physical RAM** | **`16.00 GiB`** | **`16.00 GiB`** | Fits within 16 GB RAM budget |

---

## 5. Expert Store File Format (`08-intellect4-pi5/store/FORMAT.md` Design)

`store/pack.py` transforms the quantized oracle GGUF into a single streaming-friendly file (`intellect4.store`) without modifying a single quantized weight bit.

```mermaid
flowchart TD
    H["0x0000 .. 0x0FFF: Fixed 4 KiB Binary Header<br/>Magic 'SUBI4ST\\0', version=1, offsets, lengths, manifest SHA-256"] --> M["4 KiB-Aligned JSON Manifest + Compact Binary Index<br/>(hparams, stop tokens, per-tensor offset/length/dtype/shape/sha256)"]
    M --> S["4 KiB-Aligned Shared-Tensor Region<br/>(embed, norms, hc_*, attn_*, comp_*, indexer_*, router, tid2eid, shexp, output)"]
    S --> E["4 KiB-Aligned Contiguous Expert Extents<br/>Extent[l * E + e] = [gate (w1) | up (w3) | down (w2)], 4 KiB-aligned"]
```

1. **Fixed Binary Header (`4,096` bytes at offset `0`)**:
   - `magic[8] = "SUBI4ST\0"`, `version = 1` (`u32`), `endian = 1` (`u32`, little-endian), `page_size = 4096` (`u32`), `flags` (`u32`).
   - Model architecture scalars (`u32` / `f32`) mirrored directly in the header and compact binary directory so the freestanding ARM64 assembly engine never needs a JSON parser in assembly (`n_layers`, `hidden_size`, `moe_inter`, `n_routed_experts`, `n_shared_experts`, `top_k`, `n_hash_layers`, `hc_mult`, `hc_sinkhorn_iters`, `hc_eps`, `n_heads`, `head_dim`, `rope_dim`, `q_lora_rank`, `o_groups`, `o_lora_rank`, `sliding_window`, `idx_heads`, `idx_dim`, `idx_topk`, `vocab_size`, `eos_id_0`, `eos_id_1`, `rms_eps`, `rope_theta`, `compress_rope_theta`, `swiglu_limit`, `routed_scale`).
   - 64-bit offsets and byte lengths for: (a) JSON Manifest region, (b) Compact Binary Tensor & Expert Descriptor Table (fixed-size `64`-byte records for direct assembly indexing), (c) Shared-Tensor Region, and (d) Routed-Expert Region, plus `total_file_size` (`u64`) and the `32`-byte `manifest_sha256`.
2. **JSON Manifest Region (`4 KiB`-aligned, padded with `0x00` to `4 KiB`)**:
   - Human- and Python-auditable UTF-8 JSON holding source GGUF filename/SHA-256, architecture hyperparameters, and an entry for every shared tensor and every `(layer, expert)` extent (`offset`, `length`, `dtype`, `shape`, `sha256`, plus sub-offsets and `sha256` for `w1`, `w3`, `w2` and source GGUF tensor coordinates).
3. **Compact Binary Descriptor Table (`4 KiB`-aligned)**:
   - Generated deterministically by `store/pack.py` alongside the JSON manifest so `store.S` in ARM64 assembly resolves every shared tensor pointer and `(layer, expert) -> (nvme_offset, byte_length, w1_rel, w3_rel, w2_rel, dtypes)` in `O(1)` via direct struct loads, validated against `total_file_size`.
4. **Shared-Tensor Region (`4 KiB`-aligned start, `64`-byte minimum internal tensor alignment)**:
   - Contains all non-routed-expert tensors byte-copied from the GGUF. Mapped read-only (`PROT_READ, MAP_PRIVATE`) at engine startup.
5. **Routed-Expert Region (`4 KiB`-aligned extents)**:
   - For each `layer in 0..n_layers-1` and `expert in 0..n_routed_experts-1`: one contiguous `4 KiB`-aligned extent packing `[w1_bytes | w3_bytes | w2_bytes]` (each sub-tensor 64-byte aligned; for `I4-IQ1S-Q8`, `1,638,400 + 1,638,400 + 2,162,688 = 5,439,488` B, already `4 KiB`-aligned).
   - **Streaming guarantee**: `store/pack.py` parses only the GGUF header directory, then streams each tensor slice using bounded `pread`/seek chunks (`<= 64 MiB` peak buffer RAM — estimated), computing incremental `hashlib.sha256()` on the fly. `store/verify.py` independently parses both the source GGUF and `intellect4.store`, verifying every tensor's byte length and SHA-256 against the corresponding slice in the source GGUF.

---

## 6. Directory Layout and Gate-by-Gate Implementation Plan

All new files live inside `08-intellect4-pi5/`:

| Path under `08-intellect4-pi5/` | Gate | Purpose |
|---|---|---|
| `PLAN.md` | Step 0 | Architecture verification, quantization choice, format overview, test plan, risks |
| `.gitignore` | Step 0 | Blocks weights, GGUFs, stores, build outputs, logs, and session traces from Git |
| `Makefile` | Gates 2-3 | Top-level build and CI entry (`all`, `test`, `test-store`, `test-kernels`, `test-parity`, `clean`) |
| `baseline/build.sh` | Gate 1 | Builds pinned upstream `llama.cpp` (`165d8a2fefaffe02335ca2c98a225c6b1158b04a`) CPU-only on Pi 5 (`armv8.2-a+dotprod`) with demand-paging toggle |
| `baseline/measure.py` | Gate 1 | Runs fixed greedy prompt with `mmap` and no prefetch; outputs one JSON with token IDs, prompt/decode s/tok, major faults, `/proc/diskstats` NVMe read bytes, peak RSS, swap delta, and PCIe link speed/width |
| `baseline/RUNBOOK.md` | Gate 1 | Exact single-command Pi 5 instructions, preflight checks, expected runtime, and safe abort procedure |
| `store/FORMAT.md` | Gate 2 | Normative byte-level specification of `SUBI4ST` v1 header, JSON manifest, binary index, and 4 KiB expert extents |
| `store/convert_intellect4.py` | Gate 2 | Streaming reference converter shim on pinned `llama.cpp` for `PrimeIntellect/INTELLECT-4-BF16` (and MXFP8) + `llama-quantize` driver |
| `store/pack.py` | Gate 2 | Streaming byte-for-byte GGUF -> expert store packer (`<= 64 MiB` RAM) |
| `store/verify.py` | Gate 2 | Streaming SHA-256 verifier checking every shared tensor and `(layer, expert)` slice against the source GGUF |
| `engine/constants.inc` | Gate 3 | Linux AArch64 syscall numbers, `io_uring` struct offsets, `SUBI4ST` header fields, and engine context struct |
| `engine/syscalls.S` | Gate 3 | Direct `svc #0` wrappers (`openat` with `O_DIRECT`, `mmap`, `madvise`, `pread64`, `pwrite64`, `socket`/`bind`/`listen`/`accept`, `io_uring_*`) |
| `engine/store.S` | Gate 3 | Store header & binary descriptor validator (`store_check`), shared-region `mmap`, bounds verification |
| `engine/uring.S` | Gate 3 | `io_uring` SQ/CQ ring setup and batched `IORING_OP_READ` submission (`O_DIRECT`), with automatic fallback to `mmap` + `madvise(MADV_WILLNEED)` / `pread64` |
| `engine/cache.S` | Gate 3 | Fixed-RAM-budget 4 KiB-aligned slab allocator, open-addressed `(layer, expert)` hash lookup, intrusive doubly-linked LRU eviction, and layer `0..2` `tid2eid` prefetch |
| `engine/kernels_q8.S` | Gate 3 | ARMv8.2-A NEON + `sdot` kernels: `quantize_x_q8_1`, `gemv_q8_0_q8_1`, `gemv_f32`, clamped SwiGLU (`swiglu_limit = 10.0`), optional `gemv_q4_0_q8_1` |
| `engine/kernels_iq.S` | Gate 3 | ARMv8.2-A NEON + `sdot` kernels: `gemv_iq1_s_q8_1` (`iq1s_grid` table) and `gemv_iq2_xxs_q8_1` (`iq2xxs_grid` + 7-bit signs), matching `ggml` accumulation order |
| `engine/hc.S` | Gate 3 | 4-stream Hyper-Connections: parameterless 16,384-wide RMSNorm, `hc_pre`, 20-iteration Sinkhorn `hc_comb`, `hc_post`, and `hc_head` |
| `engine/router.S` | Gate 3 | Layer `0..2` `tid2eid` lookup, layer `3..42` `sqrtsoftplus` + `exp_probs_b` top-k selection, unbiased probability normalization & `1.5x` scaling, and v1-compatible CSV route observer |
| `engine/attention.S` | Gate 3 | Q-LoRA, grouped O-LoRA (`8` groups), partial RoPE (`64` of `512` dims, default + YaRN) and inverse de-RoPE, Walsh-Hadamard transform, attention sinks, SWA (`ratio=0`), CSA (`ratio=4` overlap + Lightning Indexer top-512), and HCA (`ratio=128`) |
| `engine/kv_state.S` | Gate 3 | Deterministic NVMe snapshot save and load of raw SWA, CSA, HCA, and LID caches + compressor rolling states + sequence position |
| `engine/sampler.S` | Gate 3 | NaN-safe greedy `argmax_f32` and dual-EOS stop check (`[1, 128016]`) |
| `engine/main.S` | Gate 3 | Freestanding `_start`, CLI parser, Unix domain socket / pipe token-ID request loop (`PROMPT` / `GEN` / `SAVE_KV` / `LOAD_KV`) |
| `tests/make_tiny_intellect4.py` | Gate 3 | Generates deterministic tiny `deepseek4` model (`4` layers covering `SWA+hash`, `CSA+LID+hash`, `HCA+learned`; `dim=256`, `moe_inter=256`, `16` experts, top-`4`, `hc_mult=4`) as both GGUF and `.store` |
| `tests/test_store.py` | Gate 2 | CI tests for `pack.py`, `verify.py`, corruption detection, and streaming buffer bounds |
| `tests/test_kernels.S` & `test_kernels.py` | Gate 3 | Binary stdin/stdout unit tests with `d8-d15` canary checks for every assembly kernel (`Q8_0`, `IQ1_S`, `IQ2_XXS`, clamped SwiGLU, mHC Sinkhorn, `sqrtsoftplus` router, YaRN RoPE/de-RoPE, Walsh-Hadamard, SWA/CSA/HCA) against NumPy |
| `tests/test_parity.py` | Gate 3 | End-to-end comparison under `qemu-aarch64 -cpu cortex-a76` (or native ARM64) between `build/intellect4-pi5` (socket/pipe, LRU cache forced-eviction small budget, KV save/load round-trip) and pinned `llama.cpp` on the tiny model |
| `pi/experiment.py` & `pi/RUNBOOK.md` | Gate 3 | On-Pi harness and runbook comparing `build/intellect4-pi5` on the real `INTELLECT-4` store against the Gate 1/2 `llama.cpp` oracle, logging routing CSV and printing `PASS token agreement` |
| `REPORT.md` | Final | Consolidated summary of completed components, measured vs estimated metrics, failures/divergences, and Gate 4 offline Prime Agent inputs |

---

## 7. Test Strategy and Numerical Tolerances

1. **Static Binary & ISA Gate (`make -C 08-intellect4-pi5 check`)**:
   - Confirm `readelf -d build/intellect4-pi5` reports `There is no dynamic section in this file.` (zero `libc`) and `objdump -d` contains no SVE/ARMv8.3+ instructions incompatible with Cortex-A76 (`armv8.2-a+dotprod`).
2. **Gate 2 Store Integrity (`make -C 08-intellect4-pi5 test-store`)**:
   - Generate a synthetic `deepseek4` GGUF (`IQ1_S` + `IQ2_XXS` + `Q8_0` + `F32` + `I32`), stream-pack into `.store`, verify `0` hash mismatches via `store/verify.py`, assert all expert extents are `4,096`-byte aligned, and test negative cases (flipped weight bit, truncated extent, bad magic, overflowed offset -> non-zero exit).
3. **Gate 3 Kernel Unit Tests vs NumPy (`make -C 08-intellect4-pi5 test-kernels`)**:
   - Driven under `qemu-aarch64 -cpu cortex-a76` (on x86-64 CI) or natively on `ubuntu-24.04-arm`, checking `d8-d15` AAPCS64 preservation after every call:
     - `gemv_q8_0_q8_1`, `gemv_iq1_s_q8_1`, `gemv_iq2_xxs_q8_1`: max absolute error `< 1e-4` (target) against exact `ggml`-ordered integer-dot + FP32 scale NumPy reference (`< 1e-5` per 256-weight super-block — estimated).
     - `hc_sinkhorn` (20 iterations), `rmsnorm`, `swiglu_clamp`, `sqrtsoftplus`, `rope_yarn` / `derope_yarn`, `walsh_hadamard`: max absolute error `< 1e-5` (target) against FP32 NumPy reference.
     - `tid2eid` and learned top-k router: exact expert ID set and order on non-tied logits.
4. **Gate 3 End-to-End Oracle Parity (`make -C 08-intellect4-pi5 test-parity`)**:
   - Build synthetic tiny `deepseek4` GGUF + repacked `.store` covering all 3 attention types (`sliding_attention` ratio 0, `CSA` ratio 4 + Lightning Indexer across `> 8` and `> 128` positions so compressed blocks and SWA eviction actually fire, `HCA` ratio 128 across `> 128` positions) and both routing modes (hash layers + learned layers).
   - Compare `build/intellect4-pi5` against pinned `llama.cpp` CPU oracle across a fixed multi-length prompt suite (`1`, `17`, `135`, and `260` tokens):
     - **Greedy token IDs**: **100% identical** token ID sequence across the fixed prompt suite.
     - **Prefill / decode logits**: Max absolute difference `<= 5e-3` and cosine similarity `>= 0.9999` (estimated target, accounting only for FP16/FP32 FMA reduction order between NEON and `ggml` CPU).
     - **Forced LRU eviction & `io_uring` / fallback parity**: Run the same prompt suite with `--cache-mib` sized to hold only `4` of `64` tiny-model experts (forcing continual LRU eviction and disk reloads) and verify **bit-identical** logits and routing CSV to an unbounded-cache run.
     - **KV state save/load parity**: Split a 260-token run at token 140 (`SAVE_KV`), restart the process, `LOAD_KV`, continue decoding, and verify **bit-identical** logits and token IDs to an uninterrupted run.

---

## 8. Open Risks and Mitigations

| Risk | Severity | Details & Quantitative Estimate | Mitigation |
|---|---|---|---|
| **1. Pi 5 PCIe NVMe bandwidth ceiling during cold routing** | High | On Pi 5's single-lane PCIe link, Gen 2 x1 delivers `~400 MB/s` and Gen 3 x1 delivers `~800 MB/s` practical `O_DIRECT` throughput (estimated). An uncached token reading all `43 * 6 = 258` experts (`258 * 5.1875 MiB = 1.31 GiB` — estimated) requires `~1.68 s/tok` I/O at Gen 3 x1 (`~3.35 s/tok` at Gen 2 x1) before CPU compute, plus `~0.8-1.5 s/tok` Cortex-A76 compute on `13.8B` active weights (estimated `~2.5-3.5 s/tok` warm/cached, `~2.5-4.8 s/tok` cold). | 1) Gate 1 `baseline/measure.py` records actual PCIe link speed (`2.5`/`5.0`/`8.0 GT/s`) and `/proc/diskstats` read bytes. 2) `baseline/RUNBOOK.md` documents checking `dtparam=pciex1_gen=3`. 3) Batch 6 `IORING_OP_READ` requests per layer into `io_uring` queue depth 32 and prefetch layers `0..2` via `tid2eid` at token arrival. |
| **2. Incomplete 61.5 GB `persadian` GGUF on Hugging Face** | Resolved in Step 0 | `persadian/DeepSeek-V4-Flash-IQ1_S-XL` (`61.54 GB` — measured) is missing blocks `35..42` (`1,066 / 1,328` tensors — measured) and will fail `llama.cpp` model load. | Use a verified 1,328-tensor 43-block GGUF for Gate 1 (`AtomicChat` `AD-IQ1_M` at `70.24 GB`, `unsloth` `UD-IQ1_S` at `82.54 GB`, or `antirez` single-file `IQ2_XXS` at `86.72 GB` — all measured). |
| **3. Ultra-low-bit (`IQ1_S`) router boundary flips between NEON and `ggml`** | Medium | Even `1e-5` rounding differences in 4-stream Sinkhorn mHC or `sqrtsoftplus` across 43 layers can flip a borderline 6th-place expert choice, altering downstream tokens. | Match `ggml`'s exact `Q8_1` activation quantization (`d`, `s` sum), `iq1s_grid`/`iq2xxs_grid` integer dot-product accumulation order, and FP32 Sinkhorn epsilon (`1e-6`) in assembly; verify per-layer intermediate tensors against `llama.cpp` callbacks on the synthetic tiny model before Pi deployment. |
| **4. `io_uring` + `O_DIRECT` constraints under QEMU / tmpfs / kernels** | Medium | `qemu-aarch64` user-mode emulation and `tmpfs` in CI do not support `O_DIRECT` or all `io_uring` opcodes, while older container seccomp profiles can block `io_uring_setup` (`ENOSYS` / `EPERM`). | Implement clean runtime fallback in `uring.S`: probe `io_uring_setup` + `O_DIRECT` at startup; on `ENOSYS`/`EPERM`/`EINVAL`, transparently switch to `pread64` / `mmap` + `madvise` into the same LRU cache slots (and add `--io-mode uring\|pread\|mmap` so CI tests deterministic LRU cache logic even without `O_DIRECT`). |
| **5. Converter host resource requirements (Gate 2)** | Low | `PrimeIntellect/INTELLECT-4-BF16` is `568.75 GB` (measured) across 44 safetensors shards, and `llama-quantize` with `--imatrix` needs a large disk (`>= 1.5 TB` scratch — estimated), though streaming keeps RAM modest. | Gate 2 runs on a large x86-64/ARM64 workstation or cloud VM (explicitly non-Pi per brief). `convert_intellect4.py` and `store/pack.py` both stream shard-by-shard / slice-by-slice without full-model RAM residency. |
| **6. GitHub Actions CI workflow file location** | Low | Strict interpretation of "Put all new work in one new top-level directory" precludes adding `.github/workflows/pi5-v2-intellect4.yml` unless explicitly approved, meaning GitHub's automatic PR check runner would only run existing workflows unless triggered or configured. | Ask for explicit confirmation below on whether to keep 100% of files inside `08-intellect4-pi5/` (running CI locally/in container via `make -C 08-intellect4-pi5 test`) or also add one minimal `.github/workflows/pi5-v2-intellect4.yml` workflow invoking `make -C 08-intellect4-pi5 test`. |

---

## 9. Decisions Requested for Approval Before Gate 1

1. **Gate 1 existing baseline GGUF**: Since `persadian/DeepSeek-V4-Flash-IQ1_S-XL` (`61.54 GB` — measured) is missing layers `35..42`, approve targeting [`AtomicChat/DeepSeek-V4-Flash-0731-GGUF` (`AD-IQ1_M`, `70.24 GB` — measured)](https://huggingface.co/AtomicChat/DeepSeek-V4-Flash-0731-GGUF/tree/main/AD-IQ1_M) as the default smallest complete GGUF in `baseline/RUNBOOK.md` (with single-file [`antirez/deepseek-v4-gguf` (`86.72 GB` — measured)](https://huggingface.co/antirez/deepseek-v4-gguf) and [`unsloth` `UD-IQ1_S` (`82.54 GB` — measured)](https://huggingface.co/unsloth/DeepSeek-V4-Flash-0731-GGUF/tree/main/UD-IQ1_S) documented as drop-in `--model` alternatives if already downloaded).
2. **Gate 2/3 quantization profile (`I4-IQ1S-Q8`)**: Approve converting [`PrimeIntellect/INTELLECT-4-BF16`](https://huggingface.co/PrimeIntellect/INTELLECT-4-BF16) via the pinned upstream `llama.cpp` converter shim + `llama-quantize --imatrix` to `I4-IQ1S-Q8` (`IQ1_S` routed gate/up, `IQ2_XXS` routed down, `Q8_0` shared 2D, `F32` norms/HC/router, `I32` `tid2eid`; `~67.76 GB` / `63.11 GiB` total, `6.50 GiB` LRU expert cache on the 16 GB Pi 5 — estimated), or indicate if you prefer `Q4_0` on shared 2D projections (`~64.1 GB` total, `9.50 GiB` LRU expert cache — estimated).
3. **CI workflow file**: Confirm whether **strictly zero files outside `08-intellect4-pi5/`** applies to `.github/workflows/` as well, or whether we should add `.github/workflows/pi5-v2-intellect4.yml` in Gate 2/3 so GitHub Actions executes the synthetic tiny-model pack/verify and `qemu-aarch64` assembly parity suite automatically on this draft PR.
