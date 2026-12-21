// Manifold-Constrained Hyper-Connections (mHC, 4 residual streams, 20-iter Sinkhorn-Knopp)
// matching deepseek4.cpp:325-514.

.include "constants.inc"

    .text

// ============================================================================
// void sinkhorn_4x4_f32(float *comb x0, uint32_t sinkhorn_iters w1, float hc_eps s0)
// In-place Sinkhorn-Knopp doubly-stochastic projection on 4x4 matrix comb[dst + 4*src]
// (ne[0]=4 dst contiguous, ne[1]=4 src rows), matching build_sinkhorn_comb in deepseek4.cpp:
// 1. Row-wise softmax over dst=0..3 for each src=0..3, then add hc_eps to all 16 entries.
// 2. norm_cols(): for each dst=0..3, sum over src=0..3, divide col by (col_sum + hc_eps).
// 3. Repeat (sinkhorn_iters - 1) times:
//    norm_rows() (sum over dst=0..3 for each src, divide row by row_sum + hc_eps)
//    followed by norm_cols().
// ============================================================================
    .global sinkhorn_4x4_f32
sinkhorn_4x4_f32:
    stp     x19, x20, [sp, #-48]!
    stp     x21, x30, [sp, #16]
    stp     d8, d9,   [sp, #32]

    mov     x19, x0                 // comb[16]
    mov     w20, w1                 // sinkhorn_iters
    fmov    s8, s0                  // hc_eps

    // Step 1: row-wise softmax over dst=0..3 for each src=0..3, then + hc_eps
    mov     w21, #0                 // src = 0..3
.Lsh_sm_row:
    cmp     w21, #4
    b.hs    .Lsh_first_col
    add     x2, x19, w21, uxtw #4   // &comb[4 * src] (16 bytes per row)
    ldr     q0, [x2]
    fmaxv   s9, v0.4s               // row max

    mov     w3, #0
    fmov    s1, wzr                 // sum_exp (keep in stack or d9? i4_expf clobbers d0-d5!)
    // Use stack [sp-16] for sum_exp and row idx
    sub     sp, sp, #16
    str     wzr, [sp, #0]           // sum_exp = 0.0f
    mov     w20, w20                // preserved in w20
    // Save w3 in callee-saved? Let's unroll the 4 elements cleanly!
    ldr     s0, [x2, #0]
    fsub    s0, s0, s9
    bl      i4_expf
    str     s0, [x2, #0]
    str     s0, [sp, #0]

    ldr     s0, [x2, #4]
    fsub    s0, s0, s9
    bl      i4_expf
    str     s0, [x2, #4]
    ldr     s1, [sp, #0]
    fadd    s1, s1, s0
    str     s1, [sp, #0]

    ldr     s0, [x2, #8]
    fsub    s0, s0, s9
    bl      i4_expf
    str     s0, [x2, #8]
    ldr     s1, [sp, #0]
    fadd    s1, s1, s0
    str     s1, [sp, #0]

    ldr     s0, [x2, #12]
    fsub    s0, s0, s9
    bl      i4_expf
    add     x2, x19, w21, uxtw #4
    str     s0, [x2, #12]
    ldr     s1, [sp, #0]
    fadd    s1, s1, s0              // total sum_exp
    add     sp, sp, #16

    dup     v1.4s, v1.s[0]
    dup     v2.4s, v8.s[0]          // hc_eps
    ldr     q0, [x2]
    fmov    v3.4s, #1.0
    fdiv    v1.4s, v3.4s, v1.4s
    fmla    v2.4s, v0.4s, v1.4s
    mov     v0.16b, v2.16b
    str     q0, [x2]

    add     w21, w21, #1
    b       .Lsh_sm_row

.Lsh_first_col:
    // Step 2: norm_cols() across src=0..3 for each dst=0..3
    dup     v4.4s, v8.s[0]          // hc_eps vector
    ldp     q0, q1, [x19, #0]       // src 0, src 1
    ldp     q2, q3, [x19, #32]      // src 2, src 3
    fmov    v7.4s, #1.0
    // Start with epsilon and accumulate each column in source order.
.Lsh_norm_cols:
    fadd    v5.4s, v4.4s, v0.4s
    fadd    v5.4s, v5.4s, v1.4s
    fadd    v5.4s, v5.4s, v2.4s
    fadd    v5.4s, v5.4s, v3.4s
    fdiv    v5.4s, v7.4s, v5.4s
    fmul    v0.4s, v0.4s, v5.4s
    fmul    v1.4s, v1.4s, v5.4s
    fmul    v2.4s, v2.4s, v5.4s
    fmul    v3.4s, v3.4s, v5.4s
    cmp     w20, #1
    b.ls    .Lsh_store_done
    sub     w20, w20, #1
    // Transpose four rows for ordered sums, then multiply by reciprocals.
    trn1    v16.4s, v0.4s, v1.4s
    trn2    v17.4s, v0.4s, v1.4s
    trn1    v18.4s, v2.4s, v3.4s
    trn2    v19.4s, v2.4s, v3.4s
    trn1    v5.2d, v16.2d, v18.2d
    fadd    v5.4s, v4.4s, v5.4s
    trn1    v6.2d, v17.2d, v19.2d
    fadd    v5.4s, v5.4s, v6.4s
    trn2    v6.2d, v16.2d, v18.2d
    fadd    v5.4s, v5.4s, v6.4s
    trn2    v6.2d, v17.2d, v19.2d
    fadd    v5.4s, v5.4s, v6.4s
    fdiv    v5.4s, v7.4s, v5.4s
    fmul    v0.4s, v0.4s, v5.s[0]
    fmul    v1.4s, v1.4s, v5.s[1]
    fmul    v2.4s, v2.4s, v5.s[2]
    fmul    v3.4s, v3.4s, v5.s[3]
    b       .Lsh_norm_cols

.Lsh_store_done:
    stp     q0, q1, [x19, #0]
    stp     q2, q3, [x19, #32]

    ldp     d8, d9,   [sp, #32]
    ldp     x21, x30, [sp, #16]
    ldp     x19, x20, [sp], #48
    ret

// ============================================================================
// void hc_pre_4_f32(
//     float *cur_out x0,           // [n_embd]
//     float *post_out x1,          // [4]
//     float *comb_out x2,          // [16]
//     const float *streams x3,     // [4 * n_embd] (stream s at s * n_embd)
//     const void *fn_w x4,         // [4 * n_embd, 24]
//     uint32_t fn_dtype w5,
//     const float *base_f32 x6,    // [24]
//     const float *scale_f32 x7,   // [3]
//     // stack args:
//     // [sp, #0]  = uint64_t n_embd
//     // [sp, #8]  = uint64_t sinkhorn_iters
//     // [sp, #16] = float *norm_scratch ([4 * n_embd])
//     // [sp, #24] = void *q8_0_scratch
//     // [sp, #32] = void *q8_K_scratch
//     float rms_eps s0,
//     float hc_eps s1
// )
// ============================================================================
    .global hc_pre_4_f32
hc_pre_4_f32:
    stp     x19, x20, [sp, #-240]!
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    stp     x25, x26, [sp, #48]
    stp     x27, x28, [sp, #64]
    str     x30,      [sp, #80]
    stp     d8, d9,   [sp, #96]
    stp     d10, d11, [sp, #112]
    // mixes[24] = 96 B at [sp, #128..223], pre[4] = 16 B at [sp, #224..239]

    mov     x19, x0                 // cur_out
    mov     x20, x1                 // post_out
    mov     x21, x2                 // comb_out
    mov     x22, x3                 // streams
    mov     x23, x4                 // fn_w
    mov     w24, w5                 // fn_dtype
    mov     x25, x6                 // base_f32
    mov     x26, x7                 // scale_f32
    fmov    s8, s0                  // rms_eps
    fmov    s9, s1                  // hc_eps

    ldr     x27, [sp, #240]         // n_embd
    ldr     x28, [sp, #248]         // sinkhorn_iters
    ldr     x8,  [sp, #256]         // norm_scratch

    // 1. Parameterless RMSNorm over flattened [4 * n_embd]
    mov     x0, x8                  // dst = norm_scratch
    mov     x1, x22                 // src = streams
    mov     x2, #0                  // weight = NULL
    lsl     x3, x27, #2             // 4 * n_embd
    fmov    s0, s8
    bl      rmsnorm_f32

    // 2. mixes[24] = fn_w @ norm_scratch
    add     x0, sp, #128            // &mixes[0]
    mov     x1, x23
    mov     w2, w24
    ldr     x3, [sp, #256]          // norm_scratch
    ldr     x4, [sp, #264]          // q8_0_scratch
    ldr     x5, [sp, #272]          // q8_K_scratch
    lsl     x6, x27, #2             // n_in = 4 * n_embd
    mov     x7, #24                 // n_out = 24
    bl      gemv_dispatch

    // 3. pre[0..3] = sigmoid(scale[0] * mixes[0..3] + base[0..3]) + hc_eps
    ldr     s10, [x26, #0]          // scale[0]
    mov     w23, #0
.Lhcp_pre:
    cmp     w23, #4
    b.hs    .Lhcp_post_init
    add     x9, sp, #128
    ldr     s0, [x9, w23, uxtw #2]
    ldr     s1, [x25, w23, uxtw #2]
    fmul    s0, s0, s10
    fadd    s0, s0, s1
    bl      i4_sigmoidf
    fadd    s0, s0, s9              // + hc_eps
    add     x9, sp, #224
    str     s0, [x9, w23, uxtw #2]
    add     w23, w23, #1
    b       .Lhcp_pre

.Lhcp_post_init:
    // 4. post[0..3] = 2.0f * sigmoid(scale[1] * mixes[4..7] + base[4..7])
    ldr     s10, [x26, #4]          // scale[1]
    fmov    s11, #2.0
    mov     w23, #0
.Lhcp_post:
    cmp     w23, #4
    b.hs    .Lhcp_comb_init
    add     w10, w23, #4
    add     x9, sp, #128
    ldr     s0, [x9, w10, uxtw #2]
    ldr     s1, [x25, w10, uxtw #2]
    fmul    s0, s0, s10
    fadd    s0, s0, s1
    bl      i4_sigmoidf
    fmul    s0, s0, s11
    str     s0, [x20, w23, uxtw #2]
    add     w23, w23, #1
    b       .Lhcp_post

.Lhcp_comb_init:
    // 5. comb_raw[0..15] = scale[2] * mixes[8..23] + base[8..23], then sinkhorn_4x4_f32
    ldr     s10, [x26, #8]          // scale[2]
    dup     v10.4s, v10.s[0]
    add     x9, sp, #160            // &mixes[8]
    add     x10, x25, #32           // &base[8]
    mov     x11, #0
.Lhcp_comb_lin:
    cmp     x11, #64
    b.hs    .Lhcp_sinkhorn
    ldr     q0, [x9, x11]
    ldr     q1, [x10, x11]
    fmla    v1.4s, v0.4s, v10.4s
    str     q1, [x21, x11]
    add     x11, x11, #16
    b       .Lhcp_comb_lin

.Lhcp_sinkhorn:
    mov     x0, x21
    mov     w1, w28
    fmov    s0, s9
    bl      sinkhorn_4x4_f32

    // 6. Collapse 4 streams into cur_out[0..n_embd-1] = sum_{s=0..3} pre[s] * stream[s]
    ldr     s0, [sp, #224]
    ldr     s1, [sp, #228]
    ldr     s2, [sp, #232]
    ldr     s3, [sp, #236]
    dup     v0.4s, v0.s[0]
    dup     v1.4s, v1.s[0]
    dup     v2.4s, v2.s[0]
    dup     v3.4s, v3.s[0]

    lsl     x9, x27, #2             // stream_stride_bytes = n_embd * 4
    mov     x10, x22                // s0 ptr
    add     x11, x10, x9            // s1 ptr
    add     x12, x11, x9            // s2 ptr
    add     x13, x12, x9            // s3 ptr
    mov     x14, x19                // dst
    mov     x15, x27                // n_embd
.Lhcp_col4:
    cmp     x15, #4
    b.lo    .Lhcp_col1
    ldr     q4, [x10], #16
    ldr     q5, [x11], #16
    ldr     q6, [x12], #16
    ldr     q7, [x13], #16
    fmul    v4.4s, v4.4s, v0.4s
    fmla    v4.4s, v5.4s, v1.4s
    fmla    v4.4s, v6.4s, v2.4s
    fmla    v4.4s, v7.4s, v3.4s
    str     q4, [x14], #16
    sub     x15, x15, #4
    b       .Lhcp_col4
.Lhcp_col1:
    cbz     x15, .Lhcp_done
    ldr     s4, [x10], #4
    ldr     s5, [x11], #4
    ldr     s6, [x12], #4
    ldr     s7, [x13], #4
    fmul    s4, s4, s0
    fmadd   s4, s5, s1, s4
    fmadd   s4, s6, s2, s4
    fmadd   s4, s7, s3, s4
    str     s4, [x14], #4
    sub     x15, x15, #1
    b       .Lhcp_col1

.Lhcp_done:
    ldp     d10, d11, [sp, #112]
    ldp     d8, d9,   [sp, #96]
    ldr     x30,      [sp, #80]
    ldp     x27, x28, [sp, #64]
    ldp     x25, x26, [sp, #48]
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #240
    ret

// ============================================================================
// void hc_post_4_f32(float *streams_inout x0, const float *sub_out x1,
//                    const float *post_f32 x2, const float *comb_f32 x3,
//                    uint64_t n_embd x4)
// Updates 4 streams in-place (4 floats across streams at a time so no extra buffer is needed):
// new_stream[dst, i] = post[dst] * sub_out[i] + sum_{src=0..3} comb[dst + 4*src] * old_stream[src, i].
// ============================================================================
    .global hc_post_4_f32
hc_post_4_f32:
    cbz     x4, .Lhcpo_ret
    ldr     q16, [x2]               // post[0..3]
    ldp     q17, q18, [x3, #0]      // comb[dst, src=0], comb[dst, src=1]
    ldp     q19, q20, [x3, #32]     // comb[dst, src=2], comb[dst, src=3]

    lsl     x5, x4, #2              // stride = n_embd * 4
    mov     x6, x0                  // s0
    add     x7, x6, x5              // s1
    add     x8, x7, x5              // s2
    add     x9, x8, x5              // s3

.Lhcpo_lp4:
    cmp     x4, #4
    b.lo    .Lhcpo_lp1

    ldr     q0, [x6]                // old s0[i..i+3]
    ldr     q1, [x7]                // old s1[i..i+3]
    ldr     q2, [x8]                // old s2[i..i+3]
    ldr     q3, [x9]                // old s3[i..i+3]
    ldr     q4, [x1], #16           // sub_out[i..i+3]

    // dst = 0
    dup     v5.4s, v16.s[0]
    fmul    v5.4s, v4.4s, v5.4s
    dup     v6.4s, v17.s[0]
    fmla    v5.4s, v0.4s, v6.4s
    dup     v6.4s, v18.s[0]
    fmla    v5.4s, v1.4s, v6.4s
    dup     v6.4s, v19.s[0]
    fmla    v5.4s, v2.4s, v6.4s
    dup     v6.4s, v20.s[0]
    fmla    v5.4s, v3.4s, v6.4s
    str     q5, [x6], #16

    // dst = 1
    dup     v5.4s, v16.s[1]
    fmul    v5.4s, v4.4s, v5.4s
    dup     v6.4s, v17.s[1]
    fmla    v5.4s, v0.4s, v6.4s
    dup     v6.4s, v18.s[1]
    fmla    v5.4s, v1.4s, v6.4s
    dup     v6.4s, v19.s[1]
    fmla    v5.4s, v2.4s, v6.4s
    dup     v6.4s, v20.s[1]
    fmla    v5.4s, v3.4s, v6.4s
    str     q5, [x7], #16

    // dst = 2
    dup     v5.4s, v16.s[2]
    fmul    v5.4s, v4.4s, v5.4s
    dup     v6.4s, v17.s[2]
    fmla    v5.4s, v0.4s, v6.4s
    dup     v6.4s, v18.s[2]
    fmla    v5.4s, v1.4s, v6.4s
    dup     v6.4s, v19.s[2]
    fmla    v5.4s, v2.4s, v6.4s
    dup     v6.4s, v20.s[2]
    fmla    v5.4s, v3.4s, v6.4s
    str     q5, [x8], #16

    // dst = 3
    dup     v5.4s, v16.s[3]
    fmul    v5.4s, v4.4s, v5.4s
    dup     v6.4s, v17.s[3]
    fmla    v5.4s, v0.4s, v6.4s
    dup     v6.4s, v18.s[3]
    fmla    v5.4s, v1.4s, v6.4s
    dup     v6.4s, v19.s[3]
    fmla    v5.4s, v2.4s, v6.4s
    dup     v6.4s, v20.s[3]
    fmla    v5.4s, v3.4s, v6.4s
    str     q5, [x9], #16

    sub     x4, x4, #4
    b       .Lhcpo_lp4

.Lhcpo_lp1:
    cbz     x4, .Lhcpo_ret
    ldr     s0, [x6]
    ldr     s1, [x7]
    ldr     s2, [x8]
    ldr     s3, [x9]
    ldr     s4, [x1], #4

    dup     v5.4s, v4.s[0]
    fmul    v5.4s, v5.4s, v16.4s
    dup     v6.4s, v0.s[0]
    fmla    v5.4s, v17.4s, v6.4s
    dup     v6.4s, v1.s[0]
    fmla    v5.4s, v18.4s, v6.4s
    dup     v6.4s, v2.s[0]
    fmla    v5.4s, v19.4s, v6.4s
    dup     v6.4s, v3.s[0]
    fmla    v5.4s, v20.4s, v6.4s

    str     s5, [x6], #4
    mov     s0, v5.s[1]
    str     s0, [x7], #4
    mov     s0, v5.s[2]
    str     s0, [x8], #4
    mov     s0, v5.s[3]
    str     s0, [x9], #4
    sub     x4, x4, #1
    b       .Lhcpo_lp1
.Lhcpo_ret:
    ret

// ============================================================================
// void hc_head_4_f32(
//     float *cur_out x0,           // [n_embd]
//     const float *streams x1,     // [4 * n_embd]
//     const void *fn_w x2,         // [4 * n_embd, 4]
//     uint32_t fn_dtype w3,
//     const float *base_f32 x4,    // [4]
//     const float *scale_f32 x5,   // [1]
//     uint64_t n_embd x6,
//     float *norm_scratch x7,
//     // stack args: [sp, #0] = q8_0_scratch, [sp, #8] = q8_K_scratch
//     float rms_eps s0,
//     float hc_eps s1
// )
// ============================================================================
    .global hc_head_4_f32
hc_head_4_f32:
    stp     x19, x20, [sp, #-144]!
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    stp     x25, x26, [sp, #48]
    stp     x27, x30, [sp, #64]
    stp     d8, d9,   [sp, #80]
    str     d10,      [sp, #96]
    // [sp, #112..127] = mixes[4], [sp, #128..143] = pre[4]

    mov     x19, x0                 // cur_out
    mov     x20, x1                 // streams
    mov     x21, x2                 // fn_w
    mov     w22, w3                 // fn_dtype
    mov     x23, x4                 // base_f32
    mov     x24, x5                 // scale_f32
    mov     x25, x6                 // n_embd
    mov     x26, x7                 // norm_scratch
    fmov    s8, s0                  // rms_eps
    fmov    s9, s1                  // hc_eps

    mov     x0, x26
    mov     x1, x20
    mov     x2, #0
    lsl     x3, x25, #2
    fmov    s0, s8
    bl      rmsnorm_f32

    add     x0, sp, #112            // &mixes[0]
    mov     x1, x21
    mov     w2, w22
    mov     x3, x26
    ldr     x4, [sp, #144]          // q8_0_scratch
    ldr     x5, [sp, #152]          // q8_K_scratch
    lsl     x6, x25, #2
    mov     x7, #4
    bl      gemv_dispatch

    ldr     s10, [x24, #0]          // scale[0]
    mov     w27, #0
.Lhch_pre:
    cmp     w27, #4
    b.hs    .Lhch_col
    add     x9, sp, #112
    ldr     s0, [x9, w27, uxtw #2]
    ldr     s1, [x23, w27, uxtw #2]
    fmul    s0, s0, s10
    fadd    s0, s0, s1
    bl      i4_sigmoidf
    fadd    s0, s0, s9
    add     x9, sp, #128
    str     s0, [x9, w27, uxtw #2]
    add     w27, w27, #1
    b       .Lhch_pre

.Lhch_col:
    ldr     s0, [sp, #128]
    ldr     s1, [sp, #132]
    ldr     s2, [sp, #136]
    ldr     s3, [sp, #140]
    dup     v0.4s, v0.s[0]
    dup     v1.4s, v1.s[0]
    dup     v2.4s, v2.s[0]
    dup     v3.4s, v3.s[0]

    lsl     x9, x25, #2
    mov     x10, x20
    add     x11, x10, x9
    add     x12, x11, x9
    add     x13, x12, x9
    mov     x14, x19
    mov     x15, x25
.Lhch_col4:
    cmp     x15, #4
    b.lo    .Lhch_col1
    ldr     q4, [x10], #16
    ldr     q5, [x11], #16
    ldr     q6, [x12], #16
    ldr     q7, [x13], #16
    fmul    v4.4s, v4.4s, v0.4s
    fmla    v4.4s, v5.4s, v1.4s
    fmla    v4.4s, v6.4s, v2.4s
    fmla    v4.4s, v7.4s, v3.4s
    str     q4, [x14], #16
    sub     x15, x15, #4
    b       .Lhch_col4
.Lhch_col1:
    cbz     x15, .Lhch_done
    ldr     s4, [x10], #4
    ldr     s5, [x11], #4
    ldr     s6, [x12], #4
    ldr     s7, [x13], #4
    fmul    s4, s4, s0
    fmadd   s4, s5, s1, s4
    fmadd   s4, s6, s2, s4
    fmadd   s4, s7, s3, s4
    str     s4, [x14], #4
    sub     x15, x15, #1
    b       .Lhch_col1

.Lhch_done:
    ldr     d10,      [sp, #96]
    ldp     d8, d9,   [sp, #80]
    ldp     x27, x30, [sp, #64]
    ldp     x25, x26, [sp, #48]
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #144
    ret
