# `SUBI4ST` v1 Expert Store Specification

Christian H. Cooper developed SUBI4ST in December 2026 as part of Substrate. This open binary weight format supports demand-driven mixture-of-experts inference on memory-constrained ARM64 hardware. The [INTELLECT-4 284B release](https://huggingface.co/HarleyCooper/INTELLECT-4-Substrate-Store) and [Raspberry Pi 5 kit](../../kit/) provide the weights and tools for independent verification and experimentation.

`SUBI4ST` v1 is a little-endian, streaming, demand-paged binary container for `INTELLECT-4` (`LLM_ARCH_DEEPSEEK4`). It repacks quantized tensors byte-for-byte from a reference oracle GGUF without re-quantizing, placing shared trunk weights in a resident shared region and grouping every `(layer, expert)` routed FFN triplet (`w1`, `w3`, `w2`) into a single `4096`-byte-aligned contiguous NVMe extent for `O_DIRECT` `io_uring` transfers into the fixed-budget LRU expert cache.

---

## 1. High-Level File Layout

Every top-level section starts on a `4096`-byte page/sector boundary, and the total file size is an integer multiple of `4096` bytes.

```mermaid
flowchart LR
    H["Section 0: Header (4096 B @ 0x0000)"] --> M["Section 1: UTF-8 JSON Manifest (4 KiB aligned)"]
    M --> B["Section 2: Binary Descriptor Table (4 KiB aligned)"]
    B --> S["Section 3: Shared-Tensor Region (64 B tensor alignment, 4 KiB padded)"]
    S --> E["Section 4: Routed-Expert Extents (n_layers * n_routed_experts, each 4 KiB aligned)"]
```

---

## 2. Section 0: Binary Header (`4096` Bytes at Offset `0`)

All integer fields are unsigned little-endian (`u16`, `u32`, `u64`); floating-point fields are IEEE-754 binary32 (`f32`). Unused bytes in `[0x0000 .. 0x0FFF]` must be zero (`0x00`).

| Offset | Size (B) | Type | Field | Description |
|---|---|---|---|---|
| `0x000` | `8` | `char[8]` | `magic` | `"SUBI4ST\0"` (`53 55 42 49 34 53 54 00`) |
| `0x008` | `4` | `u32` | `version` | Format version (`1`) |
| `0x00C` | `4` | `u32` | `endian_tag` | `0x01020304` (little-endian sanity tag) |
| `0x010` | `8` | `u64` | `file_size` | Total store size in bytes (multiple of `4096`) |
| `0x018` | `8` | `u64` | `manifest_offset` | Byte offset of JSON manifest (`4096`) |
| `0x020` | `8` | `u64` | `manifest_length` | Exact UTF-8 JSON length in bytes (excludes trailing NUL padding) |
| `0x028` | `8` | `u64` | `bindex_offset` | `4096`-aligned offset of Binary Descriptor Table |
| `0x030` | `8` | `u64` | `bindex_length` | Exact byte length of Binary Descriptor Table |
| `0x038` | `8` | `u64` | `shared_offset` | `4096`-aligned start of Shared-Tensor Region |
| `0x040` | `8` | `u64` | `shared_length` | `4096`-padded length of Shared-Tensor Region |
| `0x048` | `8` | `u64` | `experts_offset` | `4096`-aligned start of Routed-Expert Region |
| `0x050` | `8` | `u64` | `experts_length` | `4096`-padded length of Routed-Expert Region |
| `0x058` | `4` | `u32` | `n_layers` | Trunk layer count (`43` on INTELLECT-4) |
| `0x05C` | `4` | `u32` | `n_embd` | Hidden size (`4096` on INTELLECT-4) |
| `0x060` | `4` | `u32` | `vocab_size` | Vocabulary size (`129280` on INTELLECT-4) |
| `0x064` | `4` | `u32` | `n_heads` | Query attention head count (`32` on INTELLECT-4) |
| `0x068` | `4` | `u32` | `head_dim` | Attention Q/KV head dimension (`512` on INTELLECT-4) |
| `0x06C` | `4` | `u32` | `rope_dim` | Partial rotary dimension (`64` on INTELLECT-4) |
| `0x070` | `4` | `u32` | `q_lora_rank` | Query LoRA rank (`1536` on INTELLECT-4) |
| `0x074` | `4` | `u32` | `o_group_count` | Output LoRA head-group count (`8` on INTELLECT-4) |
| `0x078` | `4` | `u32` | `o_lora_rank` | Output LoRA rank per group (`512` on INTELLECT-4) |
| `0x07C` | `4` | `u32` | `sliding_window` | Raw SWA window (`512` on INTELLECT-4) |
| `0x080` | `4` | `u32` | `indexer_n_heads` | Lightning Indexer head count (`64` on INTELLECT-4) |
| `0x084` | `4` | `u32` | `indexer_head_dim` | Lightning Indexer head dimension (`128` on INTELLECT-4) |
| `0x088` | `4` | `u32` | `indexer_top_k` | Selected CSA compressed blocks per query (`512` on INTELLECT-4) |
| `0x08C` | `4` | `u32` | `moe_inter_dim` | Per-expert FFN intermediate size (`2048` on INTELLECT-4) |
| `0x090` | `4` | `u32` | `n_shared_experts` | Always-on shared expert count (`1`) |
| `0x094` | `4` | `u32` | `n_routed_experts` | Routed expert count per layer (`256` on INTELLECT-4) |
| `0x098` | `4` | `u32` | `n_expert_used` | Active routed experts per token (`top_k = 6` on INTELLECT-4) |
| `0x09C` | `4` | `u32` | `n_hash_layers` | Leading token-ID `tid2eid` routed layers (`3` on INTELLECT-4) |
| `0x0A0` | `4` | `u32` | `hc_mult` | Hyper-connection residual stream count (`4`) |
| `0x0A4` | `4` | `u32` | `hc_sinkhorn_iters` | Sinkhorn-Knopp normalization iterations (`20`) |
| `0x0A8` | `4` | `u32` | `n_ctx_orig` | Pre-YaRN original context length (`4096` on INTELLECT-4) |
| `0x0AC` | `4` | `u32` | `bos_token_id` | BOS token ID (`0`) |
| `0x0B0` | `4` | `u32` | `eos_token_id_0` | Primary EOS token ID (`1`) |
| `0x0B4` | `4` | `u32` | `eos_token_id_1` | Secondary EOS token ID (`128016` for `<\|im_end\|>`, or `eos_token_id_0`) |
| `0x0B8` | `4` | `f32` | `rms_norm_eps` | RMSNorm epsilon (`1e-6`) |
| `0x0BC` | `4` | `f32` | `hc_eps` | Hyper-connection epsilon (`1e-6`) |
| `0x0C0` | `4` | `f32` | `routed_scaling_factor` | Post-normalization MoE weight scale (`1.5`) |
| `0x0C4` | `4` | `f32` | `swiglu_limit` | SwiGLU gate/up clamp limit (`10.0`) |
| `0x0C8` | `4` | `f32` | `rope_freq_base` | Uncompressed SWA RoPE theta (`10000.0`) |
| `0x0CC` | `4` | `f32` | `compress_rope_freq_base` | Compressed CSA/HCA/LID RoPE theta (`160000.0`) |
| `0x0D0` | `4` | `f32` | `rope_freq_scale` | YaRN frequency scale (`1 / factor`, `0.0625`) |
| `0x0D4` | `4` | `f32` | `yarn_beta_fast` | YaRN `beta_fast` (`32.0`) |
| `0x0D8` | `4` | `f32` | `yarn_beta_slow` | YaRN `beta_slow` (`1.0`) |
| `0x0DC` | `4` | `f32` | `yarn_ext_factor` | YaRN `ext_factor` (`1.0` when YaRN enabled, `0.0` otherwise) |
| `0x0E0` | `4` | `u32` | `n_shared_tensors` | Total tensors stored in Shared-Tensor Region |
| `0x0E4` | `4` | `u32` | `max_expert_extent_bytes` | Largest `4096`-aligned single-expert extent size |
| `0x0E8` | `24` | `u8[24]` | `reserved_0` | Zero-filled (`0`) |
| `0x100` | `32` | `u8[32]` | `manifest_sha256` | Raw 32-byte SHA-256 digest of the JSON manifest bytes |
| `0x120` | `256` | `u16[128]` | `compress_ratios` | Per-layer attention compression ratio (`0`, `4`, or `128`) for layers `0..127` |
| `0x220` | `3552` | `u8[3552]` | `reserved_1` | Zero-filled (`0`) up to `0x1000` |

---

## 3. Section 1: UTF-8 JSON Manifest (`manifest_offset = 4096`)

Starts at byte `4096`, occupies `manifest_length` UTF-8 bytes, and is NUL-padded (`0x00`) to `bindex_offset` (a `4096`-byte boundary). Its SHA-256 must match `header.manifest_sha256`.

Required top-level JSON keys:
- `format`: `"SUBI4ST"`
- `version`: `1`
- `source_gguf_files`: array of `{ "name": "<filename>", "size_bytes": <int> }`
- `hparams`: dictionary mirroring Section 0 architecture scalars and `compress_ratios`
- `tensors`: array of tensor descriptors covering **every** shared tensor and **every** routed-expert projection slice (`w1`, `w3`, `w2`), each with:
  - `name`: string (`"token_embd.weight"`, `"blk.0.attn_q_a.weight"`, `"blk.0.ffn_gate_exps.0.weight"`, etc.)
  - `region`: `"shared"` or `"expert"`
  - `layer`: integer (`-1` for global tensors, `0 .. n_layers - 1` for layer tensors)
  - `expert`: integer (`-1` for shared tensors, `0 .. n_routed_experts - 1` for routed expert slices)
  - `slot`: integer role index (Section 4 below)
  - `offset`: exact byte offset from byte `0` of the `.store` file
  - `length`: exact byte length of the raw quantized/unquantized payload
  - `dtype`: GGML dtype string (`"F32"`, `"F16"`, `"Q4_0"`, `"Q8_0"`, `"IQ2_XXS"`, `"IQ1_S"`, `"I32"`, etc.)
  - `dtype_id`: integer `ggml_type` enum value (`0=F32`, `1=F16`, `2=Q4_0`, `8=Q8_0`, `16=IQ2_XXS`, `19=IQ1_S`, `26=I32`)
  - `shape`: array of dimensions in GGML `ne` order (`ne[0]` is contiguous along memory)
  - `sha256`: 64-character lowercase hex SHA-256 of the payload bytes `[offset .. offset + length)`
  - `source_gguf_tensor`: original GGUF tensor name (`"blk.0.ffn_gate_exps.weight"` for expert slices)
  - `source_expert_index`: `-1` for 1D/2D GGUF tensors, or `0 .. n_routed_experts - 1` for sliced 3D expert tensors
- `expert_extents`: array of `n_layers * n_routed_experts` objects recording `layer`, `expert`, `extent_offset`, `extent_aligned_length`, and relative `(offset, length, dtype_id)` for `w1`, `w3`, and `w2`.

---

## 4. Section 2: Binary Descriptor Table (`bindex_offset`)

Provides `O(1)` lookup without JSON parsing in freestanding ARM64 assembly. Consists of three contiguous fixed-stride arrays followed by NUL padding to `shared_offset`:

### 4.1 Global Shared Tensor Table (`8` entries x `64` B = `512` B at `bindex_offset + 0`)

Each `bindex_tensor_t` (`64` bytes):
- `0x00` (`u64`): `offset` (`0` if absent)
- `0x08` (`u64`): `length` (`0` if absent)
- `0x10` (`u32`): `dtype_id` (`ggml_type`)
- `0x14` (`u32`): `n_dims` (`0..4`)
- `0x18` (`u64[4]`): `ne[0..3]` (unused dimensions set to `1`, or `0` if absent)
- `0x38` (`u64`): `reserved` (`0`)

Global slot assignments (`0..7`):
- `0`: `token_embd.weight` (`[n_embd, vocab_size]`)
- `1`: `output_hc_fn.weight` (`[hc_mult * n_embd, hc_mult]`)
- `2`: `output_hc_base.weight` (`[hc_mult]`)
- `3`: `output_hc_scale.weight` (`[1]`)
- `4`: `output_norm.weight` (`[n_embd]`)
- `5`: `output.weight` (`[n_embd, vocab_size]`)
- `6..7`: reserved (`0`)

### 4.2 Per-Layer Shared Tensor Table (`n_layers * 32` entries x `64` B = `2048 * n_layers` B at `bindex_offset + 512`)

Entry `(layer, slot)` resides at `bindex_offset + 512 + (layer * 32 + slot) * 64` using the same `64`-byte `bindex_tensor_t` layout:

| Slot | GGUF Tensor Name | Shape (`ne[0], ne[1], ...`) | Presence |
|---|---|---|---|
| `0` | `blk.{l}.hc_attn_fn.weight` | `[4*n_embd, 24]` | All layers |
| `1` | `blk.{l}.hc_attn_base.weight` | `[24]` (or `[4, 6]` flattened) | All layers |
| `2` | `blk.{l}.hc_attn_scale.weight` | `[3]` | All layers |
| `3` | `blk.{l}.attn_norm.weight` | `[n_embd]` | All layers |
| `4` | `blk.{l}.attn_q_a.weight` | `[n_embd, q_lora_rank]` | All layers |
| `5` | `blk.{l}.attn_q_a_norm.weight` | `[q_lora_rank]` | All layers |
| `6` | `blk.{l}.attn_q_b.weight` | `[q_lora_rank, n_heads * head_dim]` | All layers |
| `7` | `blk.{l}.attn_kv.weight` | `[n_embd, head_dim]` | All layers |
| `8` | `blk.{l}.attn_kv_a_norm.weight` | `[head_dim]` | All layers |
| `9` | `blk.{l}.attn_sinks.weight` | `[n_heads]` | All layers |
| `10` | `blk.{l}.attn_output_a.weight` | `[n_heads/o_groups * head_dim, o_lora_rank * o_groups]` | All layers |
| `11` | `blk.{l}.attn_output_b.weight` | `[o_lora_rank * o_groups, n_embd]` | All layers |
| `12` | `blk.{l}.attn_compressor_kv.weight` | `[n_embd, coff * head_dim]` (`coff=2` if `ratio=4` else `1`) | `ratio in {4, 128}` |
| `13` | `blk.{l}.attn_compressor_gate.weight` | `[n_embd, coff * head_dim]` | `ratio in {4, 128}` |
| `14` | `blk.{l}.attn_compressor_ape.weight` | `[coff * head_dim, ratio]` | `ratio in {4, 128}` |
| `15` | `blk.{l}.attn_compressor_norm.weight` | `[head_dim]` | `ratio in {4, 128}` |
| `16` | `blk.{l}.indexer.attn_q_b.weight` | `[q_lora_rank, idx_heads * idx_dim]` | `ratio == 4` |
| `17` | `blk.{l}.indexer.proj.weight` | `[n_embd, idx_heads]` | `ratio == 4` |
| `18` | `blk.{l}.indexer_compressor_kv.weight` | `[n_embd, 2 * idx_dim]` | `ratio == 4` |
| `19` | `blk.{l}.indexer_compressor_gate.weight` | `[n_embd, 2 * idx_dim]` | `ratio == 4` |
| `20` | `blk.{l}.indexer_compressor_ape.weight` | `[2 * idx_dim, 4]` | `ratio == 4` |
| `21` | `blk.{l}.indexer_compressor_norm.weight` | `[idx_dim]` | `ratio == 4` |
| `22` | `blk.{l}.hc_ffn_fn.weight` | `[4*n_embd, 24]` | All layers |
| `23` | `blk.{l}.hc_ffn_base.weight` | `[24]` | All layers |
| `24` | `blk.{l}.hc_ffn_scale.weight` | `[3]` | All layers |
| `25` | `blk.{l}.ffn_norm.weight` | `[n_embd]` | All layers |
| `26` | `blk.{l}.ffn_gate_inp.weight` | `[n_embd, n_routed_experts]` | All layers |
| `27` | `blk.{l}.ffn_gate_tid2eid.weight` | `[n_expert_used, vocab_size]` (`I32`) | `l < n_hash_layers` |
| `28` | `blk.{l}.exp_probs_b.bias` | `[n_routed_experts]` (`F32`) | `l >= n_hash_layers` |
| `29` | `blk.{l}.ffn_gate_shexp.weight` | `[n_embd, moe_inter_dim * n_shared_experts]` | All layers |
| `30` | `blk.{l}.ffn_up_shexp.weight` | `[n_embd, moe_inter_dim * n_shared_experts]` | All layers |
| `31` | `blk.{l}.ffn_down_shexp.weight` | `[moe_inter_dim * n_shared_experts, n_embd]` | All layers |

### 4.3 Routed-Expert Extent Table (`n_layers * n_routed_experts` entries x `64` B at `bindex_offset + 512 + 2048 * n_layers`)

Entry `(layer, expert)` resides at `expert_table_base + (layer * n_routed_experts + expert) * 64`:
- `0x00` (`u64`): `extent_offset` (absolute byte offset in `.store`, multiple of `4096`)
- `0x08` (`u32`): `extent_aligned_len` (`4096`-padded total extent byte size)
- `0x0C` (`u32`): `w1_rel_off` (`0`, relative offset of `ffn_gate_exps[expert]` inside extent)
- `0x10` (`u32`): `w1_len` (exact byte length of `w1`)
- `0x14` (`u32`): `w1_dtype` (`ggml_type` of `w1`)
- `0x18` (`u32`): `w3_rel_off` (`64`-byte-aligned relative offset of `ffn_up_exps[expert]`)
- `0x1C` (`u32`): `w3_len` (exact byte length of `w3`)
- `0x20` (`u32`): `w3_dtype` (`ggml_type` of `w3`)
- `0x24` (`u32`): `w2_rel_off` (`64`-byte-aligned relative offset of `ffn_down_exps[expert]`)
- `0x28` (`u32`): `w2_len` (exact byte length of `w2`)
- `0x2C` (`u32`): `w2_dtype` (`ggml_type` of `w2`)
- `0x30` (`u8[16]`): `reserved` (`0`)

---

## 5. Section 3 and Section 4: Payload Regions

1. **Section 3 (Shared-Tensor Region, `shared_offset .. shared_offset + shared_length`)**:
   - Every shared tensor payload begins on a `64`-byte cache-line boundary (`offset % 64 == 0`) with zero padding between tensors, and the end of Section 3 is zero-padded to a `4096`-byte boundary (`experts_offset`).
   - All shared trunk tensors (plus any optional vision/MTP GGUF tensors present in the source file, preserved verbatim for 100% source GGUF auditability) reside here and remain mapped resident in RAM during inference.
2. **Section 4 (Routed-Expert Extents, `experts_offset .. experts_offset + experts_length`)**:
   - Ordered row-major by `(layer = 0 .. n_layers - 1, expert = 0 .. n_routed_experts - 1)`.
   - Each extent starts on a `4096`-byte boundary (`extent_offset % 4096 == 0`), stores `w1` (`ffn_gate_exps[..., expert]`), `w3` (`ffn_up_exps[..., expert]`), and `w2` (`ffn_down_exps[..., expert]`) each aligned to `64` bytes internally, and pads its tail with zeros to `4096` bytes (`extent_aligned_len % 4096 == 0`).
   - Under `I4-IQ1S-Q8` (`n_embd = 4096, moe_inter_dim = 2048`), `w1` is `1,638,400` B (`IQ1_S`), `w3` is `1,638,400` B (`IQ1_S`), `w2` is `2,162,688` B (`IQ2_XXS`), and `extent_aligned_len` is `5,439,488` B (`1,328` x `4 KiB` pages, exact `4096`-byte multiple with zero tail waste).
