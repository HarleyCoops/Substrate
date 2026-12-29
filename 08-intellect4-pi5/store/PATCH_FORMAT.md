# `SUBPATCH1` v1 Weight-Patch Overlay Specification (`.subp`)

`SUBPATCH1` v1 is a little-endian, 64-byte-aligned binary overlay format for FP32 projection updates and router bias deltas. Both the ARM64 engine and the CUDA implementation apply the overlay during inference. The base `SUBI4ST` file stays read-only.

The file stores each factor as a row. For multiple low-rank edits targeting the same projection, $U_m$ has shape $r_m \times d_{\mathrm{out}}$ and $V_m$ has shape $r_m \times d_{\mathrm{in}}$. The effective matrix is

```math
W_{\mathrm{effective}} = W_{\mathrm{base}} + \sum_{m=1}^{M} \alpha_m U_m^T V_m
```

The [December 29 adapters](../pi/results/2026-12-29-alphaedit-pi5/README.md) range from 24.7 to 1,009.7 KiB for active edits. The format also supports empty and zero-scale controls. Test preservation and rollback on the intended prompts.

---

## 1. File Layout

Every section and tensor payload starts on a `64`-byte cache-line boundary, and `file_size` is an integer multiple of `64` bytes.

```mermaid
flowchart LR
    H["Header (128 B @ 0x00)"] --> R["Record Table (n_records * 64 B @ 0x80)"]
    R --> P["FP32 Factor Payloads (V and U, 64 B aligned)"]
    P --> J["Optional UTF-8 JSON Provenance Metadata (64 B padded)"]
```

---

## 2. Binary Header (`128` Bytes at Offset `0x00`)

| Offset | Size (B) | Type | Field | Description |
|---|---:|---|---|---|
| `0x00` | `8` | `char[8]` | `magic` | `"SUBP1\0\0\0"` (`53 55 42 50 31 00 00 00`) |
| `0x08` | `4` | `u32` | `version` | Format version (`1`) |
| `0x0C` | `4` | `u32` | `endian_tag` | `0x01020304` |
| `0x10` | `8` | `u64` | `file_size` | Exact file byte size (multiple of `64`) |
| `0x18` | `4` | `u32` | `n_records` | Number of `64`-byte patch descriptors (`0 .. 1024`) |
| `0x1C` | `4` | `u32` | `flags` | Bit `0` (`1`): verify `store_manifest_sha256` against loaded `.store` header `0x100` |
| `0x20` | `4` | `u32` | `n_layers` | Expected `n_layers` (`43` on `INTELLECT-4`, or `0` for wildcard) |
| `0x24` | `4` | `u32` | `n_embd` | Expected `n_embd` (`4096` on `INTELLECT-4`, or `0` for wildcard) |
| `0x28` | `4` | `u32` | `moe_inter` | Expected `moe_inter_dim` (`2048` on `INTELLECT-4`, or `0` for wildcard) |
| `0x2C` | `4` | `u32` | `n_routed_experts` | Expected `n_routed_experts` (`256` on `INTELLECT-4`, or `0` for wildcard) |
| `0x30` | `32` | `u8[32]` | `store_manifest_sha256` | Raw 32-byte SHA-256 copied from `SUBI4ST` Section 0 offset `0x100` (zeros if unbound) |
| `0x50` | `8` | `u64` | `records_offset` | Byte offset of record table (`128`) |
| `0x58` | `8` | `u64` | `payload_offset` | `64`-byte-aligned start of FP32 tensor payloads |
| `0x60` | `8` | `u64` | `meta_json_offset` | Byte offset of optional UTF-8 JSON provenance (`0` if omitted) |
| `0x68` | `8` | `u64` | `meta_json_length` | Exact UTF-8 byte length of JSON provenance (`0` if omitted) |
| `0x70` | `16` | `u8[16]` | `reserved` | Zero-filled (`0`) |

---

## 3. Patch Record Descriptor (`64` Bytes Each at `0x80`)

| Offset | Size (B) | Type | Field | Description |
|---|---:|---|---|---|
| `0x00` | `4` | `u32` | `site_type` | `1` = `SITE_SHARED_DOWN`, `2` = `SITE_ROUTED_DOWN`, `3` = `SITE_ROUTER_BIAS` |
| `0x04` | `4` | `u32` | `layer` | Trunk layer index (`0 .. n_layers - 1`) |
| `0x08` | `4` | `i32` | `expert` | `-1` for sites `1` and `3`; `0 .. n_routed_experts - 1` for site `2` |
| `0x0C` | `4` | `u32` | `rank` | Low-rank dimension $r \ge 1$ (`1` for site `3`) |
| `0x10` | `4` | `u32` | `d_in` | Input width (`moe_inter * n_shared_experts` for site `1`, `moe_inter` for site `2`, `n_routed_experts` for site `3`) |
| `0x14` | `4` | `u32` | `d_out` | Output width (`n_embd` for sites `1` and `2`, `0` for site `3`) |
| `0x18` | `4` | `f32` | `alpha` | IEEE-754 `f32` scalar multiplier (e.g. `1.0` active, `0.0` muted) |
| `0x1C` | `4` | `u32` | `record_flags` | Reserved (`0`) |
| `0x20` | `8` | `u64` | `v_offset` | `64`-byte-aligned offset of `float V[rank, d_in]` (or `delta_bias[n_routed_experts]` for site `3`) |
| `0x28` | `8` | `u64` | `v_bytes` | Exact byte length (`rank * d_in * 4`) |
| `0x30` | `8` | `u64` | `u_offset` | `64`-byte-aligned offset of `float U[rank, d_out]` (`0` for site `3`) |
| `0x38` | `8` | `u64` | `u_bytes` | Exact byte length (`rank * d_out * 4`, or `0` for site `3`) |

---

## 4. Site Semantics in `router.S` and `llama.cpp`

1. **`SITE_SHARED_DOWN` (`site_type = 1`, `blk.{layer}.ffn_down_shexp`):**
   - Input `h` is the clamped SwiGLU activation `swiglu_buf[0 .. sh_inter - 1]`.
   - Output `y` is `exp_out_buf[0 .. n_embd - 1]` prior to accumulating into `CTX_SUB_OUT_PTR`:
     $$y \leftarrow y + \alpha \sum_{k=0}^{r-1} \langle V_{k,:}, h \rangle \, U_{k,:}$$
2. **`SITE_ROUTED_DOWN` (`site_type = 2`, `blk.{layer}.ffn_down_exps[expert]`):**
   - Evaluated only when `expert` is selected among the `top-k` routed experts at `layer`.
   - Input `h` is that expert's `swiglu_buf[0 .. moe_inter - 1]`; output `y` is `exp_out_buf[0 .. n_embd - 1]` **before** multiplication by the normalized router weight $g_j$, matching an exact weight edit $W_{2,e} \leftarrow W_{2,e} + \alpha U^T V$.
3. **`SITE_ROUTER_BIAS` (`site_type = 3`, `blk.{layer}.exp_probs_b`, learned layers `layer >= n_hash_layers`):**
   - Adds $\alpha \, \delta b_i$ (`V[0, i]`) to selection scores `scores[i]` prior to `top-k` selection while leaving the unbiased mixture weights `probs[i]` unchanged.
