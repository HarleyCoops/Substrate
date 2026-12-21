// 3-Tier INTELLECT-4 (LLM_ARCH_DEEPSEEK4) Attention in ARMv8.2-A Assembly:
// - Tier 0 (ratio = 0):   Raw Sliding-Window Attention (SWA) with attention sinks
// - Tier 1 (ratio = 4):   Overlap-8 Compressed Sparse Attention (CSA) + Hadamard Lightning Indexer (LID) + SWA
// - Tier 2 (ratio = 128): Non-overlap-128 Hierarchical Compressed Attention (HCA) + SWA
// - Q-LoRA + per-head RMSNorm + partial RoPE / YaRN + inverse de-RoPE + grouped Output-LoRA (wo_a, wo_b)

.include "constants.inc"

    .text

// ============================================================================
// void kv_store_vec(void *base x0, uint64_t slot_idx x1, const float *src x2,
//                   uint32_t dim w3, uint32_t is_f16 w4)
// ============================================================================
    .global kv_store_vec
kv_store_vec:
    cbz     w3, .Lkvs_ret
    uxtw    x5, w3
    mul     x6, x1, x5              // elem_offset = slot_idx * dim
    cbz     w4, .Lkvs_f32
    add     x0, x0, x6, lsl #1      // fp16 dst
.Lkvs_16_4:
    cmp     w3, #4
    b.lo    .Lkvs_16_1
    ldr     q0, [x2], #16
    fcvtn   v0.4h, v0.4s
    str     d0, [x0], #8
    sub     w3, w3, #4
    b       .Lkvs_16_4
.Lkvs_16_1:
    cbz     w3, .Lkvs_ret
    ldr     s0, [x2], #4
    fcvt    h0, s0
    str     h0, [x0], #2
    sub     w3, w3, #1
    b       .Lkvs_16_1
.Lkvs_f32:
    add     x0, x0, x6, lsl #2
    mov     x1, x2
    lsl     x2, x5, #2
    b       mem_copy
.Lkvs_ret:
    ret

// ============================================================================
// void kv_load_vec(float *dst x0, const void *base x1, uint64_t slot_idx x2,
//                  uint32_t dim w3, uint32_t is_f16 w4)
// ============================================================================
    .global kv_load_vec
kv_load_vec:
    cbz     w3, .Lkvl_ret
    uxtw    x5, w3
    mul     x6, x2, x5
    cbz     w4, .Lkvl_f32
    add     x1, x1, x6, lsl #1
.Lkvl_16_4:
    cmp     w3, #4
    b.lo    .Lkvl_16_1
    ldr     d0, [x1], #8
    fcvtl   v0.4s, v0.4h
    str     q0, [x0], #16
    sub     w3, w3, #4
    b       .Lkvl_16_4
.Lkvl_16_1:
    cbz     w3, .Lkvl_ret
    ldr     h0, [x1], #2
    fcvt    s0, h0
    str     s0, [x0], #4
    sub     w3, w3, #1
    b       .Lkvl_16_1
.Lkvl_f32:
    add     x1, x1, x6, lsl #2
    lsl     x2, x5, #2
    b       mem_copy
.Lkvl_ret:
    ret

// ============================================================================
// void attn_sink_mha_f32(
//     float *out x0,           // [n_heads * head_dim]
//     const float *q x1,       // [n_heads * head_dim]
//     const float *keys x2,    // [n_keys * head_dim] (K == V shared single KV head)
//     const float *sinks x3,   // [n_heads]
//     uint32_t n_heads w4,
//     uint32_t head_dim w5,
//     uint32_t n_keys w6,
//     float *scores_scratch x7 // [n_keys]
// )
// ============================================================================
    .global attn_sink_mha_f32
attn_sink_mha_f32:
    mov     w8, w6                  // Public kernel has one contiguous key range.
.Lamha_segments:
    cbz     w4, .Lamha_ret
    stp     x19, x20, [sp, #-128]!
    str     w8, [sp, #112]          // raw slots before padded compressed region
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    stp     x25, x26, [sp, #48]
    stp     x27, x30, [sp, #64]
    stp     d8, d9,   [sp, #80]
    stp     d10, d11, [sp, #96]

    mov     x19, x0                 // out
    mov     x20, x1                 // q
    mov     x21, x2                 // keys
    mov     x22, x3                 // sinks
    mov     w23, w4                 // n_heads
    mov     w24, w5                 // head_dim
    mov     w25, w6                 // n_keys
    mov     x26, x7                 // scores_scratch

    // s8 = 1.0f / sqrtf((float)head_dim)
    ucvtf   s8, w24
    fsqrt   s8, s8
    fmov    s9, #1.0
    fdiv    s8, s9, s8

    mov     w27, #0                 // h = 0..n_heads-1
.Lamha_head:
    cmp     w27, w23
    b.hs    .Lamha_done

    umull   x9, w27, w24
    add     x10, x20, x9, lsl #2    // q_h = &q[h * head_dim]
    ldr     s9, [x22, w27, uxtw #2] // max_val = sinks[h]

    // 1. Dot products score[t] = dot(q_h, keys[t]) * scale, tracking max_val
    mov     w11, #0                 // t = 0..n_keys-1
.Lamha_dot_t:
    cmp     w11, w25
    b.hs    .Lamha_softmax
    umull   x12, w11, w24
    add     x12, x21, x12, lsl #2   // k_t
    mov     x13, x10                // q_h
    mov     w14, w24
    movi    v0.4s, #0
    movi    v3.4s, #0
    movi    v4.4s, #0
    movi    v5.4s, #0
.Lamha_dot16:
    cmp     w14, #16
    b.lo    .Lamha_reduce
    ldp     q1, q2, [x13], #32
    ldp     q6, q7, [x12], #32
    fmla    v0.4s, v1.4s, v6.4s
    fmla    v3.4s, v2.4s, v7.4s
    ldp     q1, q2, [x13], #32
    ldp     q6, q7, [x12], #32
    fmla    v4.4s, v1.4s, v6.4s
    fmla    v5.4s, v2.4s, v7.4s
    sub     w14, w14, #16
    b       .Lamha_dot16
.Lamha_reduce:
    fadd    v0.4s, v0.4s, v4.4s
    fadd    v3.4s, v3.4s, v5.4s
    fadd    v0.4s, v0.4s, v3.4s
.Lamha_dot_rem:
    faddp   v0.4s, v0.4s, v0.4s
    faddp   s0, v0.2s
.Lamha_dot1:
    cbz     w14, .Lamha_dot_save
    ldr     s1, [x13], #4
    ldr     s2, [x12], #4
    fmadd   s0, s1, s2, s0
    sub     w14, w14, #1
    b       .Lamha_dot1
.Lamha_dot_save:
    fmul    s0, s0, s8
    str     s0, [x26, w11, uxtw #2]
    fmax    s9, s9, s0
    add     w11, w11, #1
    b       .Lamha_dot_t

 .Lamha_softmax:
    // The oracle pads masked scores. Use a zero contribution for absent keys.
    // Reduce each group of four in FP32, accumulate those totals in FP64.
    sub     sp, sp, #32
    fmov    d10, xzr
    mov     w11, #0
.Lamha_exp4:
    cmp     w11, w25
    b.hs    .Lamha_denom
    // The raw cache is padded to a multiple of 16 in the oracle.
    // End the 4-way exp reduction at this boundary without padding reads.
    ldr     w12, [sp, #144]          // local exp scratch adds 32 bytes
    cmp     w11, w12
    csel    w12, w12, w25, lo
    sub     w12, w12, w11
    add     x13, x26, w11, uxtw #2
    cmp     w12, #4
    b.lo    .Lamha_tail
    ldr     q0, [x13]
    dup     v1.4s, v9.s[0]
    fsub    v0.4s, v0.4s, v1.4s
    bl      i4_exp4_neon
    str     q0, [x13]
    add     w11, w11, #4
    b       .Lamha_partial_sum
.Lamha_tail:
    // Replicate the final valid input for the vector exponential, then
    // drop the padding before summation. Do not access beyond scores[].
    ld1r    {v0.4s}, [x13]
    cmp     w12, #2
    b.lo    .Lamha_tail_exp
    ldr     d0, [x13]
    dup     v1.4s, v0.s[0]
    mov     v0.d[1], v1.d[0]
    b.eq    .Lamha_tail_exp
    ldr     w14, [x13, #8]
    mov     v0.s[2], w14
.Lamha_tail_exp:
    dup     v1.4s, v9.s[0]
    fsub    v0.4s, v0.4s, v1.4s
    bl      i4_exp4_neon
    mov     v0.s[3], wzr
    cmp     w12, #3
    b.ne    .Lamha_tail2
    str     q0, [sp]
    ldr     w14, [sp, #8]
    str     w14, [x13, #8]
    str     d0, [x13]
    b       .Lamha_tail_end
.Lamha_tail2:
    mov     v0.s[2], wzr
    cmp     w12, #2
    b.ne    .Lamha_tail1
    str     d0, [x13]
    b       .Lamha_tail_end
.Lamha_tail1:
    mov     v0.s[1], wzr
    str     s0, [x13]
.Lamha_tail_end:
    add     w11, w11, w12
.Lamha_partial_sum:
    faddp   v0.4s, v0.4s, v0.4s
    faddp   s0, v0.2s
    fcvt    d0, s0
    fadd    d10, d10, d0
    b       .Lamha_exp4
.Lamha_denom:
    add     sp, sp, #32
    ldr     s0, [x22, w27, uxtw #2]
    fsub    s0, s0, s9
    bl      i4_expf
    fcvt    d0, s0
    fadd    d10, d10, d0
    fmov    d11, #1.0
    fdiv    d11, d11, d10
    fcvt    s11, d11
    mov     w11, #0
.Lamha_normalize:
    cmp     w11, w25
    b.hs    .Lamha_weighted
    ldr     s0, [x26, w11, uxtw #2]
    fmul    s0, s0, s11
    str     s0, [x26, w11, uxtw #2]
    add     w11, w11, #1
    b       .Lamha_normalize
.Lamha_weighted:
    // For each group of four output coordinates, accumulate over keys
    // in 16 lanes as in the transposed ggml_vec_dot_f32 reduction.
    umull   x9, w27, w24
    add     x10, x19, x9, lsl #2
    lsl     x15, x24, #2
    mov     w11, #0
.Lamha_features:
    cmp     w11, w24
    b.hs    .Lamha_next_head
    add     x12, x21, w11, uxtw #2
    mov     x13, x26
    mov     w14, w25
    sub     w16, w24, w11
    movi    v16.4s, #0
    movi    v17.4s, #0
    movi    v18.4s, #0
    movi    v19.4s, #0
    movi    v20.4s, #0
    movi    v21.4s, #0
    movi    v22.4s, #0
    movi    v23.4s, #0
    movi    v24.4s, #0
    movi    v25.4s, #0
    movi    v26.4s, #0
    movi    v27.4s, #0
    movi    v28.4s, #0
    movi    v29.4s, #0
    movi    v30.4s, #0
    movi    v31.4s, #0
    cmp     w16, #4
    b.lo    .Lamha_scalar
    ldr     w14, [sp, #112]
    sub     w16, w25, w14
.Lamha_group:
    cbz     w14, .Lamha_tree
    ldr     q1, [x12]
    ldr     s0, [x13], #4
    add     x12, x12, x15
    fmla    v16.4s, v1.4s, v0.s[0]
    sub     w14, w14, #1
    cbz     w14, .Lamha_tree
    ldr     q1, [x12]
    ldr     s0, [x13], #4
    add     x12, x12, x15
    fmla    v17.4s, v1.4s, v0.s[0]
    sub     w14, w14, #1
    cbz     w14, .Lamha_tree
    ldr     q1, [x12]
    ldr     s0, [x13], #4
    add     x12, x12, x15
    fmla    v18.4s, v1.4s, v0.s[0]
    sub     w14, w14, #1
    cbz     w14, .Lamha_tree
    ldr     q1, [x12]
    ldr     s0, [x13], #4
    add     x12, x12, x15
    fmla    v19.4s, v1.4s, v0.s[0]
    sub     w14, w14, #1
    cbz     w14, .Lamha_tree
    ldr     q1, [x12]
    ldr     s0, [x13], #4
    add     x12, x12, x15
    fmla    v20.4s, v1.4s, v0.s[0]
    sub     w14, w14, #1
    cbz     w14, .Lamha_tree
    ldr     q1, [x12]
    ldr     s0, [x13], #4
    add     x12, x12, x15
    fmla    v21.4s, v1.4s, v0.s[0]
    sub     w14, w14, #1
    cbz     w14, .Lamha_tree
    ldr     q1, [x12]
    ldr     s0, [x13], #4
    add     x12, x12, x15
    fmla    v22.4s, v1.4s, v0.s[0]
    sub     w14, w14, #1
    cbz     w14, .Lamha_tree
    ldr     q1, [x12]
    ldr     s0, [x13], #4
    add     x12, x12, x15
    fmla    v23.4s, v1.4s, v0.s[0]
    sub     w14, w14, #1
    cbz     w14, .Lamha_tree
    ldr     q1, [x12]
    ldr     s0, [x13], #4
    add     x12, x12, x15
    fmla    v24.4s, v1.4s, v0.s[0]
    sub     w14, w14, #1
    cbz     w14, .Lamha_tree
    ldr     q1, [x12]
    ldr     s0, [x13], #4
    add     x12, x12, x15
    fmla    v25.4s, v1.4s, v0.s[0]
    sub     w14, w14, #1
    cbz     w14, .Lamha_tree
    ldr     q1, [x12]
    ldr     s0, [x13], #4
    add     x12, x12, x15
    fmla    v26.4s, v1.4s, v0.s[0]
    sub     w14, w14, #1
    cbz     w14, .Lamha_tree
    ldr     q1, [x12]
    ldr     s0, [x13], #4
    add     x12, x12, x15
    fmla    v27.4s, v1.4s, v0.s[0]
    sub     w14, w14, #1
    cbz     w14, .Lamha_tree
    ldr     q1, [x12]
    ldr     s0, [x13], #4
    add     x12, x12, x15
    fmla    v28.4s, v1.4s, v0.s[0]
    sub     w14, w14, #1
    cbz     w14, .Lamha_tree
    ldr     q1, [x12]
    ldr     s0, [x13], #4
    add     x12, x12, x15
    fmla    v29.4s, v1.4s, v0.s[0]
    sub     w14, w14, #1
    cbz     w14, .Lamha_tree
    ldr     q1, [x12]
    ldr     s0, [x13], #4
    add     x12, x12, x15
    fmla    v30.4s, v1.4s, v0.s[0]
    sub     w14, w14, #1
    cbz     w14, .Lamha_tree
    ldr     q1, [x12]
    ldr     s0, [x13], #4
    add     x12, x12, x15
    fmla    v31.4s, v1.4s, v0.s[0]
    sub     w14, w14, #1
    b       .Lamha_group
.Lamha_tree:
    // Start compressed values at lane zero, carrying all previous sums.
    // This is equivalent to inserting the oracle's masked zero products.
    cbz     w16, .Lamha_reduce_v
    mov     w14, w16
    mov     w16, #0
    b       .Lamha_group
.Lamha_reduce_v:
    fadd    v16.4s, v16.4s, v24.4s
    fadd    v17.4s, v17.4s, v25.4s
    fadd    v18.4s, v18.4s, v26.4s
    fadd    v19.4s, v19.4s, v27.4s
    fadd    v20.4s, v20.4s, v28.4s
    fadd    v21.4s, v21.4s, v29.4s
    fadd    v22.4s, v22.4s, v30.4s
    fadd    v23.4s, v23.4s, v31.4s
    fadd    v16.4s, v16.4s, v20.4s
    fadd    v17.4s, v17.4s, v21.4s
    fadd    v18.4s, v18.4s, v22.4s
    fadd    v19.4s, v19.4s, v23.4s
    fadd    v16.4s, v16.4s, v17.4s
    fadd    v18.4s, v18.4s, v19.4s
    fadd    v16.4s, v16.4s, v18.4s
    str     q16, [x10], #16
    add     w11, w11, #4
    b       .Lamha_features
.Lamha_scalar:
    cbz     w14, .Lamha_scalar_store
    ldr     s1, [x12]
    ldr     s0, [x13], #4
    add     x12, x12, x15
    fmadd   s16, s1, s0, s16
    sub     w14, w14, #1
    b       .Lamha_scalar
.Lamha_scalar_store:
    str     s16, [x10], #4
    add     w11, w11, #1
    b       .Lamha_features

.Lamha_next_head:
    add     w27, w27, #1
    b       .Lamha_head

.Lamha_done:
    ldp     d10, d11, [sp, #96]
    ldp     d8, d9,   [sp, #80]
    ldp     x27, x30, [sp, #64]
    ldp     x25, x26, [sp, #48]
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #128
.Lamha_ret:
    ret

// ============================================================================
// void compress_overlap4_block_f32(
//     float *out_vec x0,           // [dim]
//     const float *st_kv x1,       // [8, 2*dim] circular staging buffer (slot = p % 8)
//     const float *st_sc x2,       // [8, 2*dim] circular staging buffer
//     uint32_t block_idx w3,       // b = pos / 4 (comp_pos = b * 4)
//     uint32_t dim w4,             // head_dim (CSA) or idx_dim (LID)
//     const float *norm_w x5,      // [dim]
//     const float *inv_freq_comp x6,
//     uint32_t rope_dim w7,
//     // stack args: [sp, #0] = float rms_eps (in s0!), [sp, #0] = uint32_t do_hadamard
//     uint32_t do_hadamard on stack [sp, #0], float rms_eps in s0
// )
// ============================================================================
    .global compress_overlap4_block_f32
compress_overlap4_block_f32:
    // The public kernel takes a table of inverse frequencies.
    adrp    x9, apply_rope_norm_f32
    add     x9, x9, :lo12:apply_rope_norm_f32
    b       .Lcompress_overlap4_block_f32_body
.Lcompress_overlap4_block_f32_params:
    // The engine passes the recurrence parameters in the same register.
    adrp    x9, apply_rope_params_f32
    add     x9, x9, :lo12:apply_rope_params_f32
.Lcompress_overlap4_block_f32_body:
    stp     x19, x20, [sp, #-144]!
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    stp     x25, x26, [sp, #48]
    stp     x27, x28, [sp, #64]
    stp     x30, x9, [sp, #80]
    stp     d8, d9,   [sp, #96]
    // [sp, #112..143] = float slot_vals[8] or local scratch

    mov     x19, x0                 // out_vec
    mov     x20, x1                 // st_kv
    mov     x21, x2                 // st_sc
    mov     w22, w3                 // block_idx
    mov     w23, w4                 // dim
    mov     x24, x5                 // norm_w
    mov     x25, x6                 // inv_freq_comp
    mov     w26, w7                 // rope_dim
    fmov    s8, s0                  // rms_eps

    lsl     w27, w23, #1            // row_floats = 2 * dim
    mov     w28, #0                 // channel c = 0..dim-1

.Lco4_chan:
    cmp     w28, w23
    b.hs    .Lco4_post

    // Gather up to 8 (kv, score) pairs for channel c:
    // If block_idx == 0, only cur 4 tokens (slots t = 0..3 at channel dim + c) are active!
    // If block_idx > 0, prev 4 tokens (p = 4*b - 4 + j, slot = p & 7, channel c)
    // and cur 4 tokens (p = 4*b + j, slot = p & 7, channel dim + c) are active!
    sub     sp, sp, #64             // [sp+0..31] = kv[8], [sp+32..63] = sc[8]
    adrp    x9, .Lattn_consts
    add     x9, x9, :lo12:.Lattn_consts
    ldr     s9, [x9, #0]            // max_sc = -INFINITY

    lsl     w9, w22, #2             // cur_start = 4 * block_idx
    mov     w10, #0                 // n_active = 0

    cbz     w22, .Lco4_cur_half
    sub     w11, w9, #4             // prev_start = 4*b - 4
    mov     w12, #0                 // j = 0..3
.Lco4_prev_lp:
    cmp     w12, #4
    b.hs    .Lco4_cur_half
    add     w13, w11, w12
    and     w13, w13, #7            // ring_slot = (prev_start + j) % 8
    umull   x14, w13, w27
    add     x14, x14, w28, uxtw     // offset = ring_slot * (2*dim) + c
    ldr     s0, [x20, x14, lsl #2]
    ldr     s1, [x21, x14, lsl #2]
    str     s0, [sp, w10, uxtw #2]
    add     x15, sp, #32
    str     s1, [x15, w10, uxtw #2]
    fmax    s9, s9, s1
    add     w10, w10, #1
    add     w12, w12, #1
    b       .Lco4_prev_lp

.Lco4_cur_half:
    mov     w12, #0
.Lco4_cur_lp:
    cmp     w12, #4
    b.hs    .Lco4_sm
    add     w13, w9, w12
    and     w13, w13, #7            // ring_slot = (cur_start + j) % 8
    umull   x14, w13, w27
    add     w15, w23, w28           // dim + c
    add     x14, x14, w15, uxtw
    ldr     s0, [x20, x14, lsl #2]
    ldr     s1, [x21, x14, lsl #2]
    str     s0, [sp, w10, uxtw #2]
    add     x15, sp, #32
    str     s1, [x15, w10, uxtw #2]
    fmax    s9, s9, s1
    add     w10, w10, #1
    add     w12, w12, #1
    b       .Lco4_cur_lp

.Lco4_sm:
    // Match the CPU softmax over one or two groups of four active slots.
    // The first block has no previous rows and uses only the first group.
    str     w10, [sp, #(64 + 112)]
    ldr     q0, [sp, #32]
    dup     v1.4s, v9.s[0]
    fsub    v0.4s, v0.4s, v1.4s
    bl      i4_exp4_neon
    str     q0, [sp, #32]
    faddp   v0.4s, v0.4s, v0.4s
    faddp   s0, v0.2s
    fcvt    d0, s0
    ldr     w10, [sp, #(64 + 112)]
    cmp     w10, #4
    b.eq    .Lco4_norm
    str     d0, [sp, #(64 + 120)]
    ldr     q0, [sp, #48]
    dup     v1.4s, v9.s[0]
    fsub    v0.4s, v0.4s, v1.4s
    bl      i4_exp4_neon
    str     q0, [sp, #48]
    faddp   v0.4s, v0.4s, v0.4s
    faddp   s0, v0.2s
    fcvt    d0, s0
    ldr     d1, [sp, #(64 + 120)]
    fadd    d0, d0, d1
.Lco4_norm:
    fmov    d1, #1.0
    fdiv    d1, d1, d0
    fcvt    s1, d1
    // ggml_mul rounds the weighted samples before ggml_sum_rows sums in FP64.
    fmov    d3, xzr
    ldr     w10, [sp, #(64 + 112)]
    mov     w12, #0
    add     x15, sp, #32
.Lco4_reduce:
    ldr     s0, [x15, w12, uxtw #2]
    ldr     s2, [sp, w12, uxtw #2]
    fmul    s0, s0, s1
    fmul    s0, s0, s2
    fcvt    d0, s0
    fadd    d3, d3, d0
    add     w12, w12, #1
    cmp     w12, w10
    b.lo    .Lco4_reduce
    fcvt    s3, d3
    str     s3, [x19, w28, uxtw #2]
    add     sp, sp, #64

    add     w28, w28, #1
    b       .Lco4_chan

.Lco4_post:
    // RMSNorm(out_vec, out_vec, norm_w, dim, rms_eps)
    mov     x0, x19
    mov     x1, x19
    mov     x2, x24
    uxtw    x3, w23
    fmov    s0, s8
    bl      rmsnorm_f32

    // YaRN RoPE at comp_pos = block_idx * 4
    mov     x0, x19
    mov     w1, #1                  // n_heads = 1
    mov     w2, w23                 // head_dim = dim
    mov     w3, w26                 // rope_dim
    lsl     w4, w22, #2             // comp_pos = block_idx * 4
    mov     x5, x25                 // inv_freq_comp
    fmov    s0, #1.0
    ldr     x9, [sp, #88]
    blr     x9

    // Optional Hadamard rotation (LID compressed keys)
    ldr     w9, [sp, #144]
    cbz     w9, .Lco4_done
    mov     x0, x19
    uxtw    x1, w23
    bl      hadamard_f32

.Lco4_done:
    ldp     d8, d9,   [sp, #96]
    ldr     x30,      [sp, #80]
    ldp     x27, x28, [sp, #64]
    ldp     x25, x26, [sp, #48]
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #144
    ret

// ============================================================================
// void compress_hca128_block_f32(
//     float *out_vec x0,           // [head_dim]
//     const float *st_kv x1,       // [128, head_dim]
//     const float *st_sc x2,       // [128, head_dim]
//     uint32_t block_idx w3,       // b = pos / 128 (comp_pos = b * 128)
//     uint32_t head_dim w4,
//     const float *norm_w x5,
//     const float *inv_freq_comp x6,
//     uint32_t rope_dim w7,
//     float rms_eps s0
// )
// ============================================================================
    .global compress_hca128_block_f32
compress_hca128_block_f32:
    // The public kernel takes a table of inverse frequencies.
    adrp    x9, apply_rope_norm_f32
    add     x9, x9, :lo12:apply_rope_norm_f32
    b       .Lcompress_hca128_block_f32_body
.Lcompress_hca128_block_f32_params:
    // The engine passes the recurrence parameters in the same register.
    adrp    x9, apply_rope_params_f32
    add     x9, x9, :lo12:apply_rope_params_f32
.Lcompress_hca128_block_f32_body:
    stp     x19, x20, [sp, #-128]!
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    stp     x25, x26, [sp, #48]
    stp     x27, x28, [sp, #64]
    stp     x30, x9, [sp, #80]
    stp     d8, d9,   [sp, #96]
    stp     d10, d11, [sp, #112]

    mov     x19, x0                 // out_vec
    mov     x20, x1                 // st_kv
    mov     x21, x2                 // st_sc
    mov     w22, w3                 // block_idx
    mov     w23, w4                 // head_dim
    mov     x24, x5                 // norm_w
    mov     x25, x6                 // inv_freq_comp
    mov     w26, w7                 // rope_dim
    fmov    s8, s0                  // rms_eps

    mov     w27, #0                 // channel c = 0..head_dim-1
.Lchca_chan:
    cmp     w27, w23
    b.hs    .Lchca_post

    // Pass 1: find max score across 128 slots for channel c
    adrp    x9, .Lattn_consts
    add     x9, x9, :lo12:.Lattn_consts
    ldr     s9, [x9, #0]            // -INFINITY
    mov     w28, #0
.Lchca_max:
    cmp     w28, #128
    b.hs    .Lchca_acc_init
    umull   x10, w28, w23
    add     x10, x10, w27, uxtw
    ldr     s0, [x21, x10, lsl #2]
    fmax    s9, s9, s0
    add     w28, w28, #1
    b       .Lchca_max

.Lchca_acc_init:
    fmov    s10, wzr                // sum_exp = 0
    fmov    s11, wzr                // wsum_kv = 0
    mov     w28, #0
.Lchca_acc:
    cmp     w28, #128
    b.hs    .Lchca_div
    umull   x10, w28, w23
    add     x10, x10, w27, uxtw
    ldr     s0, [x21, x10, lsl #2]
    fsub    s0, s0, s9
    bl      i4_expf
    umull   x10, w28, w23
    add     x10, x10, w27, uxtw
    ldr     s1, [x20, x10, lsl #2]
    fadd    s10, s10, s0
    fmadd   s11, s0, s1, s11
    add     w28, w28, #1
    b       .Lchca_acc

.Lchca_div:
    fdiv    s11, s11, s10
    str     s11, [x19, w27, uxtw #2]
    add     w27, w27, #1
    b       .Lchca_chan

.Lchca_post:
    mov     x0, x19
    mov     x1, x19
    mov     x2, x24
    uxtw    x3, w23
    fmov    s0, s8
    bl      rmsnorm_f32

    mov     x0, x19
    mov     w1, #1
    mov     w2, w23
    mov     w3, w26
    lsl     w4, w22, #7             // comp_pos = block_idx * 128
    mov     x5, x25
    fmov    s0, #1.0
    ldr     x9, [sp, #88]
    blr     x9

    ldp     d10, d11, [sp, #112]
    ldp     d8, d9,   [sp, #96]
    ldr     x30,      [sp, #80]
    ldp     x27, x28, [sp, #64]
    ldp     x25, x26, [sp, #48]
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #128
    ret

// ============================================================================
// uint32_t lid_select_topk_f32(
//     int32_t *top_idxs_out x0,    // [min(n_visible, top_k)]
//     const float *lid_q x1,       // [idx_heads * idx_dim] (post-RoPE, post-Hadamard)
//     const float *lid_w x2,       // [idx_heads] (already scaled by 1/sqrt(idx_heads*idx_dim))
//     const void *lid_cache_base x3, // [n_visible, idx_dim] (FP16 or FP32)
//     uint32_t n_visible w4,
//     uint32_t idx_heads w5,
//     uint32_t idx_dim w6,
//     uint32_t top_k w7,
//     // stack args: [sp, #0] = uint64_t kv_is_f16, [sp, #8] = float *scratch ([n_visible + idx_dim])
// ) -> returns k_sel = min(n_visible, top_k) in w0
// ============================================================================
    .global lid_select_topk_f32
lid_select_topk_f32:
    cbz     w4, .Llid_zero
    stp     x19, x20, [sp, #-96]!
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    stp     x25, x26, [sp, #48]
    stp     x27, x28, [sp, #64]
    str     x30,      [sp, #80]

    mov     x19, x0                 // top_idxs_out
    mov     x20, x1                 // lid_q
    mov     x21, x2                 // lid_w
    mov     x22, x3                 // lid_cache_base
    mov     w23, w4                 // n_visible
    mov     w24, w5                 // idx_heads
    mov     w25, w6                 // idx_dim
    cmp     w4, w7
    csel    w26, w4, w7, lo         // k_sel = min(n_visible, top_k)

    ldr     x27, [sp, #96]          // kv_is_f16
    ldr     x28, [sp, #104]         // scores_buf = scratch[0..n_visible-1]; k_vec = scratch + n_visible

    // 1. Score each compressed block b = 0 .. n_visible - 1
    mov     w9, #0                  // b = 0
.Llid_blk:
    cmp     w9, w23
    b.hs    .Llid_topk

    sub     sp, sp, #16
    str     w9, [sp]
    add     x0, x28, w23, uxtw #2   // k_vec_f32
    mov     x1, x22
    uxtw    x2, w9
    mov     w3, w25
    mov     w4, w27
    bl      kv_load_vec
    ldr     w9, [sp], #16

    add     x10, x28, w23, uxtw #2  // k_vec_f32
    fmov    s0, wzr                 // total_score = 0.0f
    mov     w11, #0                 // h = 0..idx_heads-1
.Llid_h:
    cmp     w11, w24
    b.hs    .Llid_save_sc
    umull   x12, w11, w25
    add     x12, x20, x12, lsl #2   // &lid_q[h * idx_dim]
    mov     x13, x10                // k_vec_f32
    mov     w14, w25
    movi    v1.4s, #0
.Llid_dot4:
    cmp     w14, #4
    b.lo    .Llid_dot_rem
    ldr     q2, [x12], #16
    ldr     q3, [x13], #16
    fmla    v1.4s, v2.4s, v3.4s
    sub     w14, w14, #4
    b       .Llid_dot4
.Llid_dot_rem:
    faddp   v1.4s, v1.4s, v1.4s
    faddp   s1, v1.2s
    fmov    s2, wzr
    fmax    s1, s1, s2              // relu(dot(lid_q_h, lid_k_b))
    ldr     s3, [x21, w11, uxtw #2] // lid_w[h]
    fmadd   s0, s1, s3, s0
    add     w11, w11, #1
    b       .Llid_h

.Llid_save_sc:
    str     s0, [x28, w9, uxtw #2]
    add     w9, w9, #1
    b       .Llid_blk

.Llid_topk:
    adrp    x9, .Lattn_consts
    add     x9, x9, :lo12:.Lattn_consts
    ldr     s2, [x9, #0]            // -INFINITY
    mov     w10, #0                 // j = 0..k_sel-1
.Llid_tk_outer:
    cmp     w10, w26
    b.hs    .Llid_done
    fmov    s3, s2
    mov     w11, #0                 // best_idx
    mov     w12, #0                 // b = 0..n_visible-1
.Llid_tk_inner:
    cmp     w12, w23
    b.hs    .Llid_tk_pick
    ldr     s4, [x28, w12, uxtw #2]
    fcmp    s4, s3
    b.ls    .Llid_tk_next
    fmov    s3, s4
    mov     w11, w12
.Llid_tk_next:
    add     w12, w12, #1
    b       .Llid_tk_inner
.Llid_tk_pick:
    str     w11, [x19, w10, uxtw #2]
    str     s2,  [x28, w11, uxtw #2]
    add     w10, w10, #1
    b       .Llid_tk_outer

.Llid_done:
    mov     w0, w26
    ldr     x30,      [sp, #80]
    ldp     x27, x28, [sp, #64]
    ldp     x25, x26, [sp, #48]
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #96
    ret
.Llid_zero:
    mov     w0, #0
    ret

// ============================================================================
// int64_t attention_layer_forward(void *ctx x0, uint32_t layer w1, uint32_t pos w2)
// Input:  CTX_CUR_PTR     [n_embd] (collapsed HC pre-attn activation)
// Output: CTX_SUB_OUT_PTR [n_embd]
// ============================================================================
    .global attention_layer_forward
attention_layer_forward:
    stp     x19, x20, [sp, #-112]!
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    stp     x25, x26, [sp, #48]
    stp     x27, x28, [sp, #64]
    str     x30,      [sp, #80]
    stp     d8, d9,   [sp, #96]

    mov     x19, x0                 // ctx
    mov     w20, w1                 // layer
    mov     w21, w2                 // pos

    mov     x0, x19
    mov     w1, w20
    bl      store_get_layer_ratio
    mov     w22, w0                 // ratio (0, 4, or 128)

    // Choose RoPE inverse-frequency table for this layer:
    // ratio == 0 -> CTX_ROPE_MAIN_PTR, ratio != 0 -> CTX_ROPE_COMP_PTR
    ldr     x23, [x19, #CTX_ROPE_MAIN_PTR]
    ldr     x9,  [x19, #CTX_ROPE_COMP_PTR]
    cmp     w22, #0
    csel    x23, x9, x23, ne        // x23 = layer inv_freq

    // 1. attn_norm: CTX_NORM_PTR[0..n_embd-1] = rmsnorm(CTX_CUR_PTR, attn_norm.weight)
    mov     x0, x19
    mov     w1, w20
    mov     w2, #LSLOT_ATTN_NORM
    bl      store_get_layer_ptr
    mov     x2, x0
    ldr     x0, [x19, #CTX_NORM_PTR]
    ldr     x1, [x19, #CTX_CUR_PTR]
    ldr     w3, [x19, #CTX_N_EMBD]
    ldr     s0, [x19, #CTX_RMS_EPS]
    bl      rmsnorm_f32

    // Partition CTX_ATTN_SCRATCH_PTR:
    // x24 = qr_buf        [q_lora_rank]
    // x25 = q_buf         [n_heads * head_dim]
    // x26 = kv_buf        [2 * head_dim] (holds raw kv [head_dim] and compressor scratch)
    // x27 = attn_out_buf  [n_heads * head_dim]
    // x28 = dyn_scratch   [remaining large scratch for gathered keys, scores, LID]
    ldr     x24, [x19, #CTX_ATTN_SCRATCH_PTR]
    ldr     w9,  [x19, #CTX_Q_LORA_RANK]
    add     x25, x24, x9, lsl #2
    ldr     w9,  [x19, #CTX_N_HEADS]
    ldr     w10, [x19, #CTX_HEAD_DIM]
    mul     w11, w9, w10
    add     x26, x25, w11, uxtw #2
    lsl     w12, w10, #1
    add     x27, x26, w12, uxtw #2
    add     x28, x27, w11, uxtw #2

    // 2. qr = rmsnorm(wq_a @ attn_norm, q_a_norm)
    mov     x0, x19
    mov     w1, w20
    mov     w2, #LSLOT_ATTN_Q_A
    bl      store_get_layer_ptr
    mov     w2, w1
    mov     x1, x0
    mov     x0, x24                 // qr_buf
    ldr     x3, [x19, #CTX_NORM_PTR]
    ldr     x4, [x19, #CTX_Q8_0_SCRATCH_PTR]
    ldr     x5, [x19, #CTX_Q8_K_SCRATCH_PTR]
    ldr     w6, [x19, #CTX_N_EMBD]
    ldr     w7, [x19, #CTX_Q_LORA_RANK]
    bl      gemv_dispatch

    mov     x0, x19
    mov     w1, w20
    mov     w2, #LSLOT_ATTN_Q_A_NORM
    bl      store_get_layer_ptr
    mov     x2, x0
    mov     x0, x24
    mov     x1, x24
    ldr     w3, [x19, #CTX_Q_LORA_RANK]
    ldr     s0, [x19, #CTX_RMS_EPS]
    bl      rmsnorm_f32

    // 3. q = wq_b @ qr -> per-head parameterless RMSNorm -> partial RoPE at pos
    mov     x0, x19
    mov     w1, w20
    mov     w2, #LSLOT_ATTN_Q_B
    bl      store_get_layer_ptr
    mov     w2, w1
    mov     x1, x0
    mov     x0, x25                 // q_buf
    mov     x3, x24                 // qr_buf
    ldr     x4, [x19, #CTX_Q8_0_SCRATCH_PTR]
    ldr     x5, [x19, #CTX_Q8_K_SCRATCH_PTR]
    ldr     w6, [x19, #CTX_Q_LORA_RANK]
    ldr     w9, [x19, #CTX_N_HEADS]
    ldr     w10, [x19, #CTX_HEAD_DIM]
    umull   x7, w9, w10
    bl      gemv_dispatch

    // Per-head parameterless RMSNorm on q_buf
    sub     sp, sp, #16
    str     wzr, [sp]               // h = 0
.Lalf_qnorm_lp:
    ldr     w9, [sp]
    ldr     w10, [x19, #CTX_N_HEADS]
    cmp     w9, w10
    b.hs    .Lalf_qnorm_done
    ldr     w11, [x19, #CTX_HEAD_DIM]
    umull   x12, w9, w11
    add     x0, x25, x12, lsl #2
    mov     x1, x0
    mov     x2, #0                  // parameterless
    uxtw    x3, w11
    ldr     s0, [x19, #CTX_RMS_EPS]
    bl      rmsnorm_f32
    ldr     w9, [sp]
    add     w9, w9, #1
    str     w9, [sp]
    b       .Lalf_qnorm_lp
.Lalf_qnorm_done:
    add     sp, sp, #16

    mov     x0, x25
    ldr     w1, [x19, #CTX_N_HEADS]
    ldr     w2, [x19, #CTX_HEAD_DIM]
    ldr     w3, [x19, #CTX_ROPE_DIM]
    mov     w4, w21                 // pos
    mov     x5, x23                 // layer inv_freq
    fmov    s0, #1.0
    bl      apply_rope_params_f32

    // 4. kv = rmsnorm(wkv @ attn_norm, kv_a_norm) -> partial RoPE at pos -> store in raw SWA ring
    mov     x0, x19
    mov     w1, w20
    mov     w2, #LSLOT_ATTN_KV
    bl      store_get_layer_ptr
    mov     w2, w1
    mov     x1, x0
    mov     x0, x26                 // kv_buf
    ldr     x3, [x19, #CTX_NORM_PTR]
    ldr     x4, [x19, #CTX_Q8_0_SCRATCH_PTR]
    ldr     x5, [x19, #CTX_Q8_K_SCRATCH_PTR]
    ldr     w6, [x19, #CTX_N_EMBD]
    ldr     w7, [x19, #CTX_HEAD_DIM]
    bl      gemv_dispatch

    mov     x0, x19
    mov     w1, w20
    mov     w2, #LSLOT_ATTN_KV_NORM
    bl      store_get_layer_ptr
    mov     x2, x0
    mov     x0, x26
    mov     x1, x26
    ldr     w3, [x19, #CTX_HEAD_DIM]
    ldr     s0, [x19, #CTX_RMS_EPS]
    bl      rmsnorm_f32

    mov     x0, x26
    mov     w1, #1
    ldr     w2, [x19, #CTX_HEAD_DIM]
    ldr     w3, [x19, #CTX_ROPE_DIM]
    mov     w4, w21
    mov     x5, x23
    fmov    s0, #1.0
    bl      apply_rope_params_f32

    // Store raw kv into circular SWA slot: layer * sliding_window + (pos % sliding_window)
    ldr     w9, [x19, #CTX_SLIDING_WIN]
    udiv    w10, w21, w9
    msub    w10, w10, w9, w21       // pos % sliding_window
    umull   x11, w20, w9
    add     x1, x11, w10, uxtw      // global raw slot_idx
    ldr     x0, [x19, #CTX_KV_BLOB_PTR]
    ldr     x12, [x19, #CTX_KV_RAW_OFF]
    add     x0, x0, x12
    mov     x2, x26
    ldr     w3, [x19, #CTX_HEAD_DIM]
    ldr     w4, [x19, #CTX_KV_IS_F16]
    bl      kv_store_vec

    // 5. Update compressor staging & compressed caches when ratio != 0
    cbz     w22, .Lalf_gather_keys
    cmp     w22, #4
    b.eq    .Lalf_comp_csa
    b       .Lalf_comp_hca

// ---- Tier 1: CSA + LID (ratio == 4, overlap 8) ----
.Lalf_comp_csa:
    ldr     w9, [x19, #CTX_HEAD_DIM]
    lsl     w10, w9, #1             // csa_w = 2 * head_dim
    and     w11, w21, #7            // ring_slot = pos % 8
    lsl     w12, w20, #3            // layer * 8
    add     w12, w12, w11           // global 8-slot row index
    umull   x12, w12, w10           // float offset into st_csa_{kv,sc}

    // st_csa_kv[row] = attn_comp_wkv @ attn_norm
    ldr     x13, [x19, #CTX_KV_BLOB_PTR]
    ldr     x14, [x19, #CTX_ST_CSA_KV_OFF]
    add     x13, x13, x14
    add     x0, x13, x12, lsl #2
    sub     sp, sp, #16
    str     x12, [sp]               // save float offset
    sub     sp, sp, #16
    str     x0, [sp]                // save dst
    mov     x0, x19
    mov     w1, w20
    mov     w2, #LSLOT_COMP_KV
    bl      store_get_layer_ptr
    mov     w2, w1
    mov     x1, x0
    ldr     x0, [sp], #16
    ldr     x3, [x19, #CTX_NORM_PTR]
    ldr     x4, [x19, #CTX_Q8_0_SCRATCH_PTR]
    ldr     x5, [x19, #CTX_Q8_K_SCRATCH_PTR]
    ldr     w6, [x19, #CTX_N_EMBD]
    ldr     w7, [x19, #CTX_HEAD_DIM]
    lsl     x7, x7, #1
    bl      gemv_dispatch

    // st_csa_sc[row] = attn_comp_wgate @ attn_norm + attn_comp_ape[:, pos % 4]
    ldr     x12, [sp]               // float offset
    ldr     x13, [x19, #CTX_KV_BLOB_PTR]
    ldr     x14, [x19, #CTX_ST_CSA_SC_OFF]
    add     x13, x13, x14
    add     x15, x13, x12, lsl #2   // st_sc_row ptr
    sub     sp, sp, #16
    str     x15, [sp]
    mov     x0, x19
    mov     w1, w20
    mov     w2, #LSLOT_COMP_GATE
    bl      store_get_layer_ptr
    mov     w2, w1
    mov     x1, x0
    ldr     x0, [sp]
    ldr     x3, [x19, #CTX_NORM_PTR]
    ldr     x4, [x19, #CTX_Q8_0_SCRATCH_PTR]
    ldr     x5, [x19, #CTX_Q8_K_SCRATCH_PTR]
    ldr     w6, [x19, #CTX_N_EMBD]
    ldr     w7, [x19, #CTX_HEAD_DIM]
    lsl     x7, x7, #1
    bl      gemv_dispatch

    mov     x0, x19
    mov     w1, w20
    mov     w2, #LSLOT_COMP_APE
    bl      store_get_layer_ptr     // x0 = ape [2*head_dim, 4]
    ldr     x15, [sp], #16          // st_sc_row
    add     sp, sp, #16             // pop x12
    and     w9, w21, #3             // pos % 4
    ldr     w10, [x19, #CTX_HEAD_DIM]
    lsl     w10, w10, #1            // 2 * head_dim
    umull   x11, w9, w10
    add     x0, x0, x11, lsl #2     // &ape[0, pos % 4]
.Lalf_csa_ape:
    cbz     w10, .Lalf_lid_stage
    ldr     s0, [x15]
    ldr     s1, [x0], #4
    fadd    s0, s0, s1
    str     s0, [x15], #4
    sub     w10, w10, #1
    b       .Lalf_csa_ape

.Lalf_lid_stage:
    // Stage LID compressor: [2 * idx_dim] at slot (pos % 8)
    ldr     w9, [x19, #CTX_IDX_HEAD_DIM]
    lsl     w10, w9, #1             // 2 * idx_dim
    and     w11, w21, #7
    lsl     w12, w20, #3
    add     w12, w12, w11
    umull   x12, w12, w10

    ldr     x13, [x19, #CTX_KV_BLOB_PTR]
    ldr     x14, [x19, #CTX_ST_LID_KV_OFF]
    add     x13, x13, x14
    add     x15, x13, x12, lsl #2
    sub     sp, sp, #32
    str     x12, [sp, #0]
    str     x15, [sp, #8]
    mov     x0, x19
    mov     w1, w20
    mov     w2, #LSLOT_IDX_COMP_KV
    bl      store_get_layer_ptr
    mov     w2, w1
    mov     x1, x0
    ldr     x0, [sp, #8]
    ldr     x3, [x19, #CTX_NORM_PTR]
    ldr     x4, [x19, #CTX_Q8_0_SCRATCH_PTR]
    ldr     x5, [x19, #CTX_Q8_K_SCRATCH_PTR]
    ldr     w6, [x19, #CTX_N_EMBD]
    ldr     w7, [x19, #CTX_IDX_HEAD_DIM]
    lsl     x7, x7, #1
    bl      gemv_dispatch

    ldr     x12, [sp, #0]
    ldr     x13, [x19, #CTX_KV_BLOB_PTR]
    ldr     x14, [x19, #CTX_ST_LID_SC_OFF]
    add     x13, x13, x14
    add     x15, x13, x12, lsl #2
    str     x15, [sp, #8]
    mov     x0, x19
    mov     w1, w20
    mov     w2, #LSLOT_IDX_COMP_GATE
    bl      store_get_layer_ptr
    mov     w2, w1
    mov     x1, x0
    ldr     x0, [sp, #8]
    ldr     x3, [x19, #CTX_NORM_PTR]
    ldr     x4, [x19, #CTX_Q8_0_SCRATCH_PTR]
    ldr     x5, [x19, #CTX_Q8_K_SCRATCH_PTR]
    ldr     w6, [x19, #CTX_N_EMBD]
    ldr     w7, [x19, #CTX_IDX_HEAD_DIM]
    lsl     x7, x7, #1
    bl      gemv_dispatch

    mov     x0, x19
    mov     w1, w20
    mov     w2, #LSLOT_IDX_COMP_APE
    bl      store_get_layer_ptr
    ldr     x15, [sp, #8]
    add     sp, sp, #32
    and     w9, w21, #3
    ldr     w10, [x19, #CTX_IDX_HEAD_DIM]
    lsl     w10, w10, #1
    umull   x11, w9, w10
    add     x0, x0, x11, lsl #2
.Lalf_lid_ape:
    cbz     w10, .Lalf_csa_check_complete
    ldr     s0, [x15]
    ldr     s1, [x0], #4
    fadd    s0, s0, s1
    str     s0, [x15], #4
    sub     w10, w10, #1
    b       .Lalf_lid_ape

.Lalf_csa_check_complete:
    // Complete CSA & LID block b = pos / 4 iff ((pos + 1) & 3) == 0
    add     w9, w21, #1
    tst     w9, #3
    b.ne    .Lalf_gather_keys

    // Compress CSA block b = pos >> 2 into x26 (kv_buf), then store to kv_csa[layer, b]
    mov     x0, x19
    mov     w1, w20
    mov     w2, #LSLOT_COMP_NORM
    bl      store_get_layer_ptr
    mov     x5, x0                  // norm_w

    ldr     w4, [x19, #CTX_HEAD_DIM]
    lsl     w9, w4, #4              // 8 * (2 * head_dim) floats per layer
    umull   x9, w20, w9
    ldr     x10, [x19, #CTX_KV_BLOB_PTR]
    ldr     x11, [x19, #CTX_ST_CSA_KV_OFF]
    add     x1, x10, x11
    add     x1, x1, x9, lsl #2      // layer st_csa_kv
    ldr     x11, [x19, #CTX_ST_CSA_SC_OFF]
    add     x2, x10, x11
    add     x2, x2, x9, lsl #2      // layer st_csa_sc

    sub     sp, sp, #16
    str     xzr, [sp]               // do_hadamard = 0
    mov     x0, x26                 // out_vec
    lsr     w3, w21, #2             // block_idx = pos / 4
    ldr     x6, [x19, #CTX_ROPE_COMP_PTR]
    ldr     w7, [x19, #CTX_ROPE_DIM]
    ldr     s0, [x19, #CTX_RMS_EPS]
    bl      .Lcompress_overlap4_block_f32_params
    add     sp, sp, #16

    // Store compressed CSA block at slot: layer * (max_seq / 4) + (pos / 4)
    ldr     w9, [x19, #CTX_MAX_SEQ]
    lsr     w9, w9, #2              // max_csa_blocks
    lsr     w10, w21, #2            // b
    umull   x1, w20, w9
    add     x1, x1, w10, uxtw
    ldr     x0, [x19, #CTX_KV_BLOB_PTR]
    ldr     x11, [x19, #CTX_KV_CSA_OFF]
    add     x0, x0, x11
    mov     x2, x26
    ldr     w3, [x19, #CTX_HEAD_DIM]
    ldr     w4, [x19, #CTX_KV_IS_F16]
    bl      kv_store_vec

    // Compress LID block b = pos >> 2 (with Hadamard = 1) and store to kv_lid[layer, b]
    mov     x0, x19
    mov     w1, w20
    mov     w2, #LSLOT_IDX_COMP_NORM
    bl      store_get_layer_ptr
    mov     x5, x0

    ldr     w4, [x19, #CTX_IDX_HEAD_DIM]
    lsl     w9, w4, #4              // 8 * (2 * idx_dim)
    umull   x9, w20, w9
    ldr     x10, [x19, #CTX_KV_BLOB_PTR]
    ldr     x11, [x19, #CTX_ST_LID_KV_OFF]
    add     x1, x10, x11
    add     x1, x1, x9, lsl #2
    ldr     x11, [x19, #CTX_ST_LID_SC_OFF]
    add     x2, x10, x11
    add     x2, x2, x9, lsl #2

    sub     sp, sp, #16
    mov     x12, #1
    str     x12, [sp]               // do_hadamard = 1
    mov     x0, x26
    lsr     w3, w21, #2
    ldr     x6, [x19, #CTX_ROPE_COMP_PTR]
    ldr     w7, [x19, #CTX_ROPE_DIM]
    ldr     s0, [x19, #CTX_RMS_EPS]
    bl      .Lcompress_overlap4_block_f32_params
    add     sp, sp, #16

    ldr     w9, [x19, #CTX_MAX_SEQ]
    lsr     w9, w9, #2
    lsr     w10, w21, #2
    umull   x1, w20, w9
    add     x1, x1, w10, uxtw
    ldr     x0, [x19, #CTX_KV_BLOB_PTR]
    ldr     x11, [x19, #CTX_KV_LID_OFF]
    add     x0, x0, x11
    mov     x2, x26
    ldr     w3, [x19, #CTX_IDX_HEAD_DIM]
    ldr     w4, [x19, #CTX_KV_IS_F16]
    bl      kv_store_vec
    b       .Lalf_gather_keys

// ---- Tier 2: HCA (ratio == 128, non-overlap 128) ----
.Lalf_comp_hca:
    ldr     w9, [x19, #CTX_HEAD_DIM]
    and     w11, w21, #127          // slot = pos % 128
    lsl     w12, w20, #7            // layer * 128
    add     w12, w12, w11
    umull   x12, w12, w9

    ldr     x13, [x19, #CTX_KV_BLOB_PTR]
    ldr     x14, [x19, #CTX_ST_HCA_KV_OFF]
    add     x13, x13, x14
    add     x15, x13, x12, lsl #2
    sub     sp, sp, #32
    str     x12, [sp, #0]
    str     x15, [sp, #8]
    mov     x0, x19
    mov     w1, w20
    mov     w2, #LSLOT_COMP_KV
    bl      store_get_layer_ptr
    mov     w2, w1
    mov     x1, x0
    ldr     x0, [sp, #8]
    ldr     x3, [x19, #CTX_NORM_PTR]
    ldr     x4, [x19, #CTX_Q8_0_SCRATCH_PTR]
    ldr     x5, [x19, #CTX_Q8_K_SCRATCH_PTR]
    ldr     w6, [x19, #CTX_N_EMBD]
    ldr     w7, [x19, #CTX_HEAD_DIM]
    bl      gemv_dispatch

    ldr     x12, [sp, #0]
    ldr     x13, [x19, #CTX_KV_BLOB_PTR]
    ldr     x14, [x19, #CTX_ST_HCA_SC_OFF]
    add     x13, x13, x14
    add     x15, x13, x12, lsl #2
    str     x15, [sp, #8]
    mov     x0, x19
    mov     w1, w20
    mov     w2, #LSLOT_COMP_GATE
    bl      store_get_layer_ptr
    mov     w2, w1
    mov     x1, x0
    ldr     x0, [sp, #8]
    ldr     x3, [x19, #CTX_NORM_PTR]
    ldr     x4, [x19, #CTX_Q8_0_SCRATCH_PTR]
    ldr     x5, [x19, #CTX_Q8_K_SCRATCH_PTR]
    ldr     w6, [x19, #CTX_N_EMBD]
    ldr     w7, [x19, #CTX_HEAD_DIM]
    bl      gemv_dispatch

    mov     x0, x19
    mov     w1, w20
    mov     w2, #LSLOT_COMP_APE
    bl      store_get_layer_ptr
    ldr     x15, [sp, #8]
    add     sp, sp, #32
    and     w9, w21, #127
    ldr     w10, [x19, #CTX_HEAD_DIM]
    umull   x11, w9, w10
    add     x0, x0, x11, lsl #2
.Lalf_hca_ape:
    cbz     w10, .Lalf_hca_check_complete
    ldr     s0, [x15]
    ldr     s1, [x0], #4
    fadd    s0, s0, s1
    str     s0, [x15], #4
    sub     w10, w10, #1
    b       .Lalf_hca_ape

.Lalf_hca_check_complete:
    add     w9, w21, #1
    tst     w9, #127
    b.ne    .Lalf_gather_keys

    mov     x0, x19
    mov     w1, w20
    mov     w2, #LSLOT_COMP_NORM
    bl      store_get_layer_ptr
    mov     x5, x0

    ldr     w4, [x19, #CTX_HEAD_DIM]
    lsl     w9, w4, #7              // 128 * head_dim
    umull   x9, w20, w9
    ldr     x10, [x19, #CTX_KV_BLOB_PTR]
    ldr     x11, [x19, #CTX_ST_HCA_KV_OFF]
    add     x1, x10, x11
    add     x1, x1, x9, lsl #2
    ldr     x11, [x19, #CTX_ST_HCA_SC_OFF]
    add     x2, x10, x11
    add     x2, x2, x9, lsl #2

    mov     x0, x26
    lsr     w3, w21, #7             // block_idx = pos / 128
    ldr     x6, [x19, #CTX_ROPE_COMP_PTR]
    ldr     w7, [x19, #CTX_ROPE_DIM]
    ldr     s0, [x19, #CTX_RMS_EPS]
    bl      .Lcompress_hca128_block_f32_params

    ldr     w9, [x19, #CTX_MAX_SEQ]
    lsr     w9, w9, #7              // max_hca_blocks (>= 1)
    cmp     w9, #1
    csel    w9, w9, wzr, hi
    cbnz    w9, .Lalf_hca_have_max
    mov     w9, #1
.Lalf_hca_have_max:
    lsr     w10, w21, #7
    umull   x1, w20, w9
    add     x1, x1, w10, uxtw
    ldr     x0, [x19, #CTX_KV_BLOB_PTR]
    ldr     x11, [x19, #CTX_KV_HCA_OFF]
    add     x0, x0, x11
    mov     x2, x26
    ldr     w3, [x19, #CTX_HEAD_DIM]
    ldr     w4, [x19, #CTX_KV_IS_F16]
    bl      kv_store_vec

// ============================================================================
// 6. Gather visible keys [raw SWA window] + [selected CSA or visible HCA blocks] into x28
// ============================================================================
.Lalf_gather_keys:
    // Start of raw SWA window: p_start = (pos + 1 > sliding_win) ? (pos + 1 - sliding_win) : 0
    ldr     w9, [x19, #CTX_SLIDING_WIN]
    add     w10, w21, #1
    subs    w11, w10, w9
    csel    w11, w11, wzr, hi       // p_start

    sub     sp, sp, #32
    str     w11, [sp, #0]           // cur p
    str     wzr, [sp, #4]           // n_keys = 0

.Lalf_raw_gather:
    ldr     w11, [sp, #0]
    cmp     w11, w21
    b.hi    .Lalf_comp_gather
    ldr     w12, [sp, #4]
    ldr     w13, [x19, #CTX_HEAD_DIM]
    umull   x14, w12, w13
    add     x0, x28, x14, lsl #2    // &keys_buf[n_keys * head_dim]

    ldr     w9, [x19, #CTX_SLIDING_WIN]
    udiv    w15, w11, w9
    msub    w15, w15, w9, w11       // p % sliding_win
    umull   x2, w20, w9
    add     x2, x2, w15, uxtw       // raw slot_idx

    ldr     x1, [x19, #CTX_KV_BLOB_PTR]
    ldr     x16, [x19, #CTX_KV_RAW_OFF]
    add     x1, x1, x16
    mov     w3, w13
    ldr     w4, [x19, #CTX_KV_IS_F16]
    bl      kv_load_vec

    ldr     w11, [sp, #0]
    ldr     w12, [sp, #4]
    add     w11, w11, #1
    add     w12, w12, #1
    str     w11, [sp, #0]
    str     w12, [sp, #4]
    b       .Lalf_raw_gather

.Lalf_comp_gather:
    cbz     w22, .Lalf_run_mha
    cmp     w22, #4
    b.eq    .Lalf_csa_gather
    b       .Lalf_hca_gather

.Lalf_csa_gather:
    add     w9, w21, #1
    lsr     w9, w9, #2              // n_visible = (pos + 1) / 4
    cbz     w9, .Lalf_run_mha
    str     w9, [sp, #8]            // save n_visible

    // Partition tail of x28 past maximum gathered keys:
    // max_keys_here = sliding_win + min(n_visible, idx_topk)
    ldr     w10, [x19, #CTX_SLIDING_WIN]
    ldr     w11, [x19, #CTX_IDX_TOP_K]
    // The arena is sized by max_seq, which can be smaller than idx_topk.
    // Reserve only the slots lid_select_topk_f32 can return this step.
    cmp     w9, w11
    csel    w11, w9, w11, lo       // min(n_visible, idx_topk)
    add     w10, w10, w11
    ldr     w12, [x19, #CTX_HEAD_DIM]
    umull   x10, w10, w12
    add     x23, x28, x10, lsl #2   // lid_scratch base!
    // Inside lid_scratch (x23):
    // lid_q      [idx_heads * idx_dim]
    // lid_w      [idx_heads]
    // top_idxs   [min(n_visible, idx_topk)] (int32)
    // lid_scores [n_visible + idx_dim]

    // lid_q = indexer.attn_q_b @ qr -> YaRN RoPE at pos -> per-head Hadamard(idx_dim)
    mov     x0, x19
    mov     w1, w20
    mov     w2, #LSLOT_IDX_Q_B
    bl      store_get_layer_ptr
    mov     w2, w1
    mov     x1, x0
    mov     x0, x23                 // lid_q
    mov     x3, x24                 // qr_buf
    ldr     x4, [x19, #CTX_Q8_0_SCRATCH_PTR]
    ldr     x5, [x19, #CTX_Q8_K_SCRATCH_PTR]
    ldr     w6, [x19, #CTX_Q_LORA_RANK]
    ldr     w9, [x19, #CTX_IDX_N_HEADS]
    ldr     w10, [x19, #CTX_IDX_HEAD_DIM]
    umull   x7, w9, w10
    bl      gemv_dispatch

    mov     x0, x23
    ldr     w1, [x19, #CTX_IDX_N_HEADS]
    ldr     w2, [x19, #CTX_IDX_HEAD_DIM]
    ldr     w3, [x19, #CTX_ROPE_DIM]
    mov     w4, w21                 // pos
    ldr     x5, [x19, #CTX_ROPE_COMP_PTR]
    fmov    s0, #1.0
    bl      apply_rope_params_f32

    str     wzr, [sp, #12]          // h = 0
.Lalf_lidq_had:
    ldr     w9, [sp, #12]
    ldr     w10, [x19, #CTX_IDX_N_HEADS]
    cmp     w9, w10
    b.hs    .Lalf_lid_weights
    ldr     w11, [x19, #CTX_IDX_HEAD_DIM]
    umull   x12, w9, w11
    add     x0, x23, x12, lsl #2
    uxtw    x1, w11
    bl      hadamard_f32
    ldr     w9, [sp, #12]
    add     w9, w9, #1
    str     w9, [sp, #12]
    b       .Lalf_lidq_had

.Lalf_lid_weights:
    // lid_w = (indexer.proj @ attn_norm) / sqrtf(idx_heads * idx_dim)
    ldr     w9, [x19, #CTX_IDX_N_HEADS]
    ldr     w10, [x19, #CTX_IDX_HEAD_DIM]
    umull   x11, w9, w10
    add     x12, x23, x11, lsl #2   // lid_w ptr
    str     x12, [sp, #16]

    mov     x0, x19
    mov     w1, w20
    mov     w2, #LSLOT_IDX_PROJ
    bl      store_get_layer_ptr
    mov     w2, w1
    mov     x1, x0
    ldr     x0, [sp, #16]           // lid_w
    ldr     x3, [x19, #CTX_NORM_PTR]
    ldr     x4, [x19, #CTX_Q8_0_SCRATCH_PTR]
    ldr     x5, [x19, #CTX_Q8_K_SCRATCH_PTR]
    ldr     w6, [x19, #CTX_N_EMBD]
    ldr     w7, [x19, #CTX_IDX_N_HEADS]
    bl      gemv_dispatch

    ldr     w9, [x19, #CTX_IDX_N_HEADS]
    ldr     w10, [x19, #CTX_IDX_HEAD_DIM]
    mul     w11, w9, w10
    ucvtf   s0, w11
    fsqrt   s0, s0
    fmov    s1, #1.0
    fdiv    s0, s1, s0
    ldr     x12, [sp, #16]
    mov     w13, #0
.Lalf_lidw_sc:
    cmp     w13, w9
    b.hs    .Lalf_lid_run_topk
    ldr     s2, [x12, w13, uxtw #2]
    fmul    s2, s2, s0
    str     s2, [x12, w13, uxtw #2]
    add     w13, w13, #1
    b       .Lalf_lidw_sc

.Lalf_lid_run_topk:
    ldr     x12, [sp, #16]          // lid_w
    ldr     w9, [x19, #CTX_IDX_N_HEADS]
    add     x13, x12, w9, uxtw #2   // top_idxs ptr
    str     x13, [sp, #24]
    ldr     w10, [x19, #CTX_IDX_TOP_K]
    ldr     w11, [sp, #8]          // n_visible
    cmp     w11, w10
    csel    w10, w11, w10, lo      // same bound for the index array
    add     x14, x13, w10, uxtw #2  // scores_and_kvec scratch

    // Layer base inside kv_lid: kv_blob + kv_lid_off + layer * max_csa * idx_dim * elem_bytes
    ldr     w11, [x19, #CTX_MAX_SEQ]
    lsr     w11, w11, #2
    ldr     w15, [x19, #CTX_IDX_HEAD_DIM]
    umull   x11, w11, w15
    mul     x11, x11, x20           // layer elem offset
    ldr     w16, [x19, #CTX_KV_IS_F16]
    cmp     w16, #0
    lsl     x15, x11, #1
    lsl     x11, x11, #2
    csel    x11, x15, x11, ne
    ldr     x3, [x19, #CTX_KV_BLOB_PTR]
    ldr     x15, [x19, #CTX_KV_LID_OFF]
    add     x3, x3, x15
    add     x3, x3, x11             // layer lid_cache_base

    sub     sp, sp, #16
    uxtw    x16, w16
    str     x16, [sp, #0]
    str     x14, [sp, #8]
    mov     x0, x13                 // top_idxs
    mov     x1, x23                 // lid_q
    mov     x2, x12                 // lid_w
    ldr     w4, [sp, #(16 + 8)]     // n_visible
    ldr     w5, [x19, #CTX_IDX_N_HEADS]
    ldr     w6, [x19, #CTX_IDX_HEAD_DIM]
    ldr     w7, [x19, #CTX_IDX_TOP_K]
    bl      lid_select_topk_f32
    add     sp, sp, #16

    // Gather k_sel (w0) selected CSA blocks into keys_buf
    str     w0, [sp, #8]            // k_sel
    str     wzr, [sp, #12]          // j = 0
.Lalf_csa_sel_lp:
    ldr     w9, [sp, #12]
    ldr     w10, [sp, #8]
    cmp     w9, w10
    b.hs    .Lalf_run_mha
    ldr     x13, [sp, #24]          // top_idxs
    ldr     w11, [x13, w9, uxtw #2] // b = top_idxs[j]

    ldr     w12, [sp, #4]           // n_keys
    ldr     w14, [x19, #CTX_HEAD_DIM]
    umull   x15, w12, w14
    add     x0, x28, x15, lsl #2

    ldr     w15, [x19, #CTX_MAX_SEQ]
    lsr     w15, w15, #2            // max_csa
    umull   x2, w20, w15
    add     x2, x2, w11, uxtw       // csa slot_idx
    ldr     x1, [x19, #CTX_KV_BLOB_PTR]
    ldr     x16, [x19, #CTX_KV_CSA_OFF]
    add     x1, x1, x16
    mov     w3, w14
    ldr     w4, [x19, #CTX_KV_IS_F16]
    bl      kv_load_vec

    ldr     w9, [sp, #12]
    ldr     w12, [sp, #4]
    add     w9, w9, #1
    add     w12, w12, #1
    str     w9, [sp, #12]
    str     w12, [sp, #4]
    b       .Lalf_csa_sel_lp

.Lalf_hca_gather:
    add     w9, w21, #1
    lsr     w9, w9, #7              // n_visible = (pos + 1) / 128
    cbz     w9, .Lalf_run_mha
    str     w9, [sp, #8]            // n_visible
    str     wzr, [sp, #12]          // b = 0
.Lalf_hca_sel_lp:
    ldr     w11, [sp, #12]
    ldr     w9,  [sp, #8]
    cmp     w11, w9
    b.hs    .Lalf_run_mha

    ldr     w12, [sp, #4]           // n_keys
    ldr     w14, [x19, #CTX_HEAD_DIM]
    umull   x15, w12, w14
    add     x0, x28, x15, lsl #2

    ldr     w15, [x19, #CTX_MAX_SEQ]
    lsr     w15, w15, #7
    cmp     w15, #1
    csel    w15, w15, wzr, hi
    cbnz    w15, .Lalf_hca_gmax
    mov     w15, #1
.Lalf_hca_gmax:
    umull   x2, w20, w15
    add     x2, x2, w11, uxtw
    ldr     x1, [x19, #CTX_KV_BLOB_PTR]
    ldr     x16, [x19, #CTX_KV_HCA_OFF]
    add     x1, x1, x16
    mov     w3, w14
    ldr     w4, [x19, #CTX_KV_IS_F16]
    bl      kv_load_vec

    ldr     w11, [sp, #12]
    ldr     w12, [sp, #4]
    add     w11, w11, #1
    add     w12, w12, #1
    str     w11, [sp, #12]
    str     w12, [sp, #4]
    b       .Lalf_hca_sel_lp

// ============================================================================
// 7. Softmax attention with sinks -> inverse de-RoPE -> grouped wo_a -> wo_b
// ============================================================================
.Lalf_run_mha:
    ldr     w26, [sp, #4]           // total n_keys
    add     sp, sp, #32

    mov     x0, x19
    mov     w1, w20
    mov     w2, #LSLOT_ATTN_SINKS
    bl      store_get_layer_ptr
    mov     x3, x0                  // sinks

    ldr     w5, [x19, #CTX_HEAD_DIM]
    umull   x9, w26, w5
    add     x7, x28, x9, lsl #2     // scores_scratch right after gathered keys!
    mov     x0, x27                 // attn_out_buf [n_heads * head_dim]
    mov     x1, x25                 // q_buf
    mov     x2, x28                 // keys_buf
    ldr     w4, [x19, #CTX_N_HEADS]
    mov     w6, w26                 // n_keys
    ldr     w8, [x19, #CTX_SLIDING_WIN]
    add     w9, w21, #1
    cmp     w9, w8
    csel    w8, w9, w8, lo          // min(pos+1, sliding_win)
    bl      .Lamha_segments

    // Inverse de-RoPE (ggml_rope_ext_back: sin_sign = -1.0f)
    ldr     x5, [x19, #CTX_ROPE_MAIN_PTR]
    ldr     x9, [x19, #CTX_ROPE_COMP_PTR]
    cmp     w22, #0
    csel    x5, x9, x5, ne
    mov     x0, x27
    ldr     w1, [x19, #CTX_N_HEADS]
    ldr     w2, [x19, #CTX_HEAD_DIM]
    ldr     w3, [x19, #CTX_ROPE_DIM]
    mov     w4, w21                 // pos
    fmov    s0, #-1.0
    bl      apply_rope_params_f32

    // Grouped wo_a: o_groups chunks of [o_group_dim -> o_lora_rank]
    mov     x0, x19
    mov     w1, w20
    mov     w2, #LSLOT_ATTN_OUT_A
    bl      store_get_layer_ptr
    // x0 = wo_a_base, w1 = wo_a_dtype, x2 = wo_a_total_bytes
    ldr     w9, [x19, #CTX_O_GROUPS]
    uxtw    x10, w9
    udiv    x11, x2, x10            // group_weight_stride_bytes = total_bytes / o_groups

    ldr     w12, [x19, #CTX_N_HEADS]
    udiv    w12, w12, w9            // heads_per_group
    ldr     w13, [x19, #CTX_HEAD_DIM]
    mul     w12, w12, w13           // o_group_dim

    // Save loop state on stack (48 B)
    sub     sp, sp, #48
    str     x0,  [sp, #0]           // wo_a_base
    str     w1,  [sp, #8]           // wo_a_dtype
    str     w9,  [sp, #12]          // o_groups
    str     x11, [sp, #16]          // group_w_stride
    str     w12, [sp, #24]          // o_group_dim
    str     wzr, [sp, #28]          // g = 0

.Lalf_woa_grp:
    ldr     w9,  [sp, #28]
    ldr     w10, [sp, #12]
    cmp     w9, w10
    b.hs    .Lalf_wob

    ldr     w11, [x19, #CTX_O_LORA_RANK]
    umull   x12, w9, w11
    add     x0, x28, x12, lsl #2    // &oa_buf[g * o_lora_rank] (reuse x28)

    ldr     x13, [sp, #0]
    ldr     x14, [sp, #16]
    uxtw    x15, w9
    madd    x1, x15, x14, x13       // wo_a + g * group_w_stride
    ldr     w2, [sp, #8]

    ldr     w14, [sp, #24]          // o_group_dim
    umull   x15, w9, w14
    add     x3, x27, x15, lsl #2    // attn_out_buf + g * o_group_dim
    ldr     x4, [x19, #CTX_Q8_0_SCRATCH_PTR]
    ldr     x5, [x19, #CTX_Q8_K_SCRATCH_PTR]
    uxtw    x6, w14                 // n_in = o_group_dim
    uxtw    x7, w11                 // n_out = o_lora_rank
    bl      gemv_dispatch

    ldr     w9, [sp, #28]
    add     w9, w9, #1
    str     w9, [sp, #28]
    b       .Lalf_woa_grp

.Lalf_wob:
    add     sp, sp, #48

    // wo_b: [o_groups * o_lora_rank -> n_embd] into CTX_SUB_OUT_PTR
    mov     x0, x19
    mov     w1, w20
    mov     w2, #LSLOT_ATTN_OUT_B
    bl      store_get_layer_ptr
    mov     w2, w1
    mov     x1, x0
    ldr     x0, [x19, #CTX_SUB_OUT_PTR]
    mov     x3, x28                 // oa_buf
    ldr     x4, [x19, #CTX_Q8_0_SCRATCH_PTR]
    ldr     x5, [x19, #CTX_Q8_K_SCRATCH_PTR]
    ldr     w9, [x19, #CTX_O_GROUPS]
    ldr     w10, [x19, #CTX_O_LORA_RANK]
    umull   x6, w9, w10
    ldr     w7, [x19, #CTX_N_EMBD]
    bl      gemv_dispatch

    mov     x0, #0
    ldp     d8, d9,   [sp, #96]
    ldr     x30,      [sp, #80]
    ldp     x27, x28, [sp, #64]
    ldp     x25, x26, [sp, #48]
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #112
    ret

    .section .rodata
    .balign 8
.Lattn_consts:
    .word   0xff800000              // -INFINITY
    .word   0x00000000
