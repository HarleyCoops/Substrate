# `SUBWSP1` v1 Sparse Looped-Transformer Store Specification

`SUBWSP1` v1 is a little-endian, 4 KiB-aligned, zero-JSON-parsing binary container for Looped Weight-Space Programming transformers (`arXiv:2612.41432`, `mbzuai-oryx/LoopedWSP`). It follows the same Substrate container architecture as [`SUBI4ST`](../../08-intellect4-pi5/store/FORMAT.md), adapted for exact IEEE-754 binary64 (`f64`) sparse weight-space programs (95% to 99.97% zeros across the 29 released networks).

Every top-level section begins on a `4096`-byte page boundary, and total file size is an exact multiple of `4096` bytes. Every payload array inside Section 3 begins on a `64`-byte cache-line boundary.

```mermaid
flowchart LR
    H["Section 0: Binary Header (4096 B @ 0x0000)"] --> M["Section 1: UTF-8 JSON Manifest (4 KiB aligned)"]
    M --> B["Section 2: O(1) Binary Descriptor Table (4 KiB aligned)"]
    B --> P["Section 3: 64 B-Aligned Sparse CSR/CSC & Dense FP64 Payload (4 KiB padded)"]
```

---

## 1. Section 0: Binary Header (`4096` Bytes at Offset `0`)

All integer fields are little-endian (`u32`, `i32`, `u64`); unused tail bytes in `[0x128 .. 0xFFF]` are zero (`0x00`).

| Offset | Size (B) | Type | Field | Description |
|---|---:|---|---|---|
| `0x000` | `8` | `char[8]` | `magic` | `"SUBWSP1\0"` (`53 55 42 57 53 50 31 00`, LE `u64`: `0x0031505357425553`) |
| `0x008` | `4` | `u32` | `version` | Format version (`1`) |
| `0x00C` | `4` | `u32` | `endian_tag` | `0x01020304` (little-endian sanity tag) |
| `0x010` | `8` | `u64` | `file_size` | Total `.wsp` file size in bytes (exact multiple of `4096`) |
| `0x018` | `8` | `u64` | `manifest_offset` | Byte offset of Section 1 (`4096`) |
| `0x020` | `8` | `u64` | `manifest_length` | Exact UTF-8 JSON byte length (excludes NUL padding) |
| `0x028` | `8` | `u64` | `bindex_offset` | `4096`-aligned offset of Section 2 |
| `0x030` | `8` | `u64` | `bindex_length` | Exact byte length of Section 2 binary tables |
| `0x038` | `8` | `u64` | `payload_offset` | `4096`-aligned offset of Section 3 |
| `0x040` | `8` | `u64` | `payload_length` | `4096`-padded byte length of Section 3 (`payload_offset + payload_length == file_size`) |
| `0x048` | `4` | `u32` | `d_model` | Hidden state width per token (`>= 1`) |
| `0x04C` | `4` | `u32` | `n_layers` | Number of layers in the shared looped block (`>= 1`) |
| `0x050` | `4` | `u32` | `n_fields` | Total number of embedding tables (`>= 1`, includes `position_field` if present) |
| `0x054` | `4` | `u32` | `position_field` | `1` if the last embedding table is indexed by sequential position `p0 + i`, else `0` |
| `0x058` | `4` | `u32` | `vocab_out` | Number of readout classes (`out.W` columns / `out.b` length, `>= 1`) |
| `0x05C` | `4` | `u32` | `readout_mode` | `0` = all tokens (`"all"` / `"emit"`), `1` = last token only (`"last"`) |
| `0x060` | `4` | `u32` | `mask_mode` | `0` = non-cached (`"none"` / per-head masks), `1` = `"causal"` (KV-cached when `max_new != 1`), `2` = `"prefix"` (bidirectional prefill + KV-cached decode) |
| `0x064` | `4` | `u32` | `max_tokens` | Context window limit (`0` = unbounded) |
| `0x068` | `4` | `u32` | `max_new` | Max generated tokens (`0` = unbounded/until `end_id` or `max_tokens`, `1` = single-shot) |
| `0x06C` | `4` | `i32` | `end_id` | Stop token ID (`-1` if none) |
| `0x070` | `4` | `u32` | `out_tok_n_fields` | Number of non-position fields in autoregressive `out_token` template (`<= 24`, `0` if non-autoregressive) |
| `0x074` | `4` | `u32` | `out_tok_slot` | Field slot in `0 .. out_tok_n_fields - 1` overwritten with predicted token ID |
| `0x078` | `4` | `i32` | `loop_const` | Signed constant term in loop rule `R = const + lin * ceil(n / div) + log2 * ceil(log2(max(n, 2)))` |
| `0x07C` | `4` | `u32` | `loop_lin` | Linear numerator coefficient in loop rule |
| `0x080` | `4` | `u32` | `loop_div` | Linear divisor in loop rule (`>= 1`) |
| `0x084` | `4` | `u32` | `loop_log2` | Log2 coefficient in loop rule |
| `0x088` | `4` | `u32` | `loop_n_mode` | `0` = `n_input` (prompt length), `1` = `n_call` (current sequence length) |
| `0x08C` | `4` | `u32` | `total_heads` | Total attention heads summed over all `n_layers` |
| `0x090` | `4` | `u32` | `max_d_ff` | Maximum MLP hidden width across all layers |
| `0x094` | `4` | `u32` | `max_sk` | Maximum `sum(dk)` across all layers |
| `0x098` | `4` | `u32` | `max_sv` | Maximum `sum(dv)` across all layers |
| `0x09C` | `4` | `u32` | `flags` | Bit `0`: `1` if model supports exact 5x5 local-grid attention shortcut (`maze`) |
| `0x0A0` | `4` | `u32` | `n_in_fields` | Number of input fields supplied per token (`n_fields - position_field`) |
| `0x0A4` | `4` | `u32` | `reserved_0` | `0` |
| `0x0A8` | `96` | `u32[24]` | `out_tok_template` | Template field IDs for autoregressive token synthesis |
| `0x108` | `32` | `u8[32]` | `manifest_sha256` | Raw 32-byte SHA-256 digest of Section 1 JSON manifest bytes |
| `0x128` | `3800` | `u8[3800]` | `reserved_1` | Zero-filled (`0x00`) up to `0x1000` |

---

## 2. Section 1: UTF-8 JSON Manifest (`manifest_offset = 4096`)

UTF-8 JSON metadata padded with NUL bytes to `bindex_offset`, audited by `manifest_sha256`. Stores model name, source family (`networks` or `more_networks`), source SHA-256 digests, full `io` / `alphabet` / `fields` metadata for Python wrappers and demos, surgical edit log (if patched), and per-tensor SHA-256 checksums.

---

## 3. Section 2: Binary Descriptor Table (`bindex_offset`)

Fixed-stride little-endian structs enabling `O(1)` lookup in freestanding ARM64 assembly:

```
bindex_length = n_fields * 48 + 96 + n_layers * 416 + total_heads * 32
```

### 3.1 Universal Matrix/Vector Descriptor (`wsp_mat_t`, `48` Bytes)

| Offset | Size (B) | Type | Field | Description |
|---|---:|---|---|---|
| `0x00` | `8` | `u64` | `ptr_off` | `64`-byte-aligned file offset of `u32[n_groups + 1]` (`0` for dense or zero-group matrices) |
| `0x08` | `8` | `u64` | `idx_off` | `64`-byte-aligned file offset of `u32[nnz]` (`0` if `nnz == 0` or dense) |
| `0x10` | `8` | `u64` | `val_off` | `64`-byte-aligned file offset of `f64[nnz]` (sparse) or `f64[n_cols]` (dense); `0` if empty |
| `0x18` | `4` | `u32` | `n_rows` | Row count (`1` for dense bias vectors) |
| `0x1C` | `4` | `u32` | `n_cols` | Column count |
| `0x20` | `4` | `u32` | `nnz` | Number of non-zero entries (for dense bias, exact non-zero count for fast zero-skip) |
| `0x24` | `4` | `u32` | `storage` | `0` = CSR (grouped by row `0..n_rows-1`, `idx` = col), `1` = CSC (grouped by col `0..n_cols-1`, `idx` = row), `2` = dense `f64[n_cols]` |
| `0x28` | `8` | `u64` | `reserved` | `0` |

### 3.2 Subtable Layout

1. **Subtable 2A (`n_fields * 48` B at `bindex_offset`)**: Embedding tables `emb[0 .. n_fields - 1]`, stored as **CSR** (`storage = 0`, `n_cols = d_model`).
2. **Subtable 2B (`96` B)**: Readout weights `W_out` (**CSC**, `[d_model, vocab_out]`) followed by `b_out` (**dense**, `[1, vocab_out]`).
3. **Subtable 2C (`n_layers * 416` B)**: Per-layer descriptors `wsp_layer_t` (`416` B each):
   - `0x000`: `n_heads` (`u32`), `0x004`: `head_start` (`u32`), `0x008`: `sk` (`u32`), `0x00C`: `sv` (`u32`), `0x010`: `d_ff` (`u32`), `0x014`: `reserved` (`u32`)
   - `0x018`: `Wq` (CSC `[d_model, sk]`), `0x048`: `Wk` (CSC `[d_model, sk]`), `0x078`: `Wv` (CSC `[d_model, sv]`), `0x0A8`: `Wo` (CSC `[sv, d_model]`)
   - `0x0D8`: `W1` (CSC `[d_model, d_ff]`), `0x108`: `b1` (dense `[1, d_ff]`), `0x138`: `W2` (CSR `[d_ff, d_model]`), `0x168`: `b2` (dense `[1, d_model]`)
   - `0x198`: `reserved` (`8` B) -> `416` B total.
4. **Subtable 2D (`total_heads * 32` B)**: Attention head descriptors `wsp_head_t` (`32` B each):
   - `0x00`: `dk` (`u32`), `0x04`: `dv` (`u32`), `0x08`: `q_off` (`u32`), `0x0C`: `v_off` (`u32`), `0x10`: `is_causal` (`u32`), `0x14`: `reserved` (`u32`), `0x18`: `inv_sqrt_dk` (`f64`).

---

## 4. Section 3: Payload Region (`payload_offset .. file_size`)

Every `ptr`, `idx`, and `val` array starts on a `64`-byte boundary (`offset % 64 == 0`), padded with zeros between arrays and padded to a `4096`-byte boundary at EOF. Within each CSR row or CSC column, indices are strictly sorted in ascending order, matching IEEE-754 FP64 accumulation order of the reference Python/NumPy runners.
