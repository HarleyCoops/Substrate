// ARMv8.2-A NEON + dotprod activation quantizers, row dequantizers, Q8_0/Q4_0/F32 GEMV,
// and clamped SwiGLU kernels.

.include "constants.inc"

    .text

// ============================================================================
// void quantize_row_q8_0(void *dst_q8_0 x0, const float *src_f32 x1, uint64_t k x2)
// k must be a multiple of 32. Each block_q8_0 is 34 bytes: fp16 d (+0), int8 qs[32] (+2).
// ============================================================================
    .global quantize_row_q8_0
quantize_row_q8_0:
    lsr     x2, x2, #5              // nb = k / 32
    cbz     x2, .Lqq80_ret
    adrp    x9, .Lq8_consts
    add     x9, x9, :lo12:.Lq8_consts
    ldr     s16, [x9, #0]           // 127.0f
    fmov    s17, #1.0
.Lqq80_blk:
    ldp     q0, q1, [x1]
    ldp     q2, q3, [x1, #32]
    ldp     q4, q5, [x1, #64]
    ldp     q6, q7, [x1, #96]

    fabs    v18.4s, v0.4s
    fabs    v19.4s, v1.4s
    fmax    v18.4s, v18.4s, v19.4s
    fabs    v19.4s, v2.4s
    fmax    v18.4s, v18.4s, v19.4s
    fabs    v19.4s, v3.4s
    fmax    v18.4s, v18.4s, v19.4s
    fabs    v19.4s, v4.4s
    fmax    v18.4s, v18.4s, v19.4s
    fabs    v19.4s, v5.4s
    fmax    v18.4s, v18.4s, v19.4s
    fabs    v19.4s, v6.4s
    fmax    v18.4s, v18.4s, v19.4s
    fabs    v19.4s, v7.4s
    fmax    v18.4s, v18.4s, v19.4s
    fmaxv   s18, v18.4s             // amax

    fdiv    s19, s18, s16           // d = amax / 127.0f
    fcvt    h20, s19
    str     h20, [x0], #2

    fcmp    s18, #0.0
    b.eq    .Lqq80_zero
    fdiv    s19, s17, s19           // id = 1.0f / d
    dup     v19.4s, v19.s[0]

    fmul    v0.4s, v0.4s, v19.4s
    fmul    v1.4s, v1.4s, v19.4s
    fmul    v2.4s, v2.4s, v19.4s
    fmul    v3.4s, v3.4s, v19.4s
    fmul    v4.4s, v4.4s, v19.4s
    fmul    v5.4s, v5.4s, v19.4s
    fmul    v6.4s, v6.4s, v19.4s
    fmul    v7.4s, v7.4s, v19.4s

    fcvtns  v0.4s, v0.4s
    fcvtns  v1.4s, v1.4s
    fcvtns  v2.4s, v2.4s
    fcvtns  v3.4s, v3.4s
    fcvtns  v4.4s, v4.4s
    fcvtns  v5.4s, v5.4s
    fcvtns  v6.4s, v6.4s
    fcvtns  v7.4s, v7.4s

    sqxtn   v0.4h, v0.4s
    sqxtn2  v0.8h, v1.4s
    sqxtn   v2.4h, v2.4s
    sqxtn2  v2.8h, v3.4s
    sqxtn   v4.4h, v4.4s
    sqxtn2  v4.8h, v5.4s
    sqxtn   v6.4h, v6.4s
    sqxtn2  v6.8h, v7.4s

    sqxtn   v0.8b, v0.8h
    sqxtn2  v0.16b, v2.8h
    sqxtn   v4.8b, v4.8h
    sqxtn2  v4.16b, v6.8h

    str     q0, [x0, #0]
    str     q4, [x0, #16]
    add     x0, x0, #32
    add     x1, x1, #128
    subs    x2, x2, #1
    b.ne    .Lqq80_blk
    b       .Lqq80_ret

.Lqq80_zero:
    stp     xzr, xzr, [x0]
    stp     xzr, xzr, [x0, #16]
    add     x0, x0, #32
    add     x1, x1, #128
    subs    x2, x2, #1
    b.ne    .Lqq80_blk
.Lqq80_ret:
    ret

// ============================================================================
// void quantize_row_q8_K(void *dst_q8_K x0, const float *src_f32 x1, uint64_t k x2)
// Matches ggml quantize_row_q8_K_ref (292 B / 256 floats: float d, int8 qs[256], int16 bsums[16]).
// ============================================================================
    .global quantize_row_q8_K
quantize_row_q8_K:
    lsr     x2, x2, #8              // nb = k / 256
    cbz     x2, .Lqq8k_ret
    adrp    x9, .Lq8_consts
    add     x9, x9, :lo12:.Lq8_consts
    ldr     s16, [x9, #8]           // -127.0f
    fmov    s17, #1.0
.Lqq8k_blk:
    fmov    s0, wzr                 // amax = 0
    fmov    s1, wzr                 // signed max = 0
    mov     x3, #0
.Lqq8k_max_lp:
    cmp     x3, #256
    b.hs    .Lqq8k_check_zero
    ldr     s2, [x1, x3, lsl #2]
    fabs    s3, s2
    fcmp    s3, s0
    b.ls    .Lqq8k_max_next
    fmov    s0, s3
    fmov    s1, s2
.Lqq8k_max_next:
    add     x3, x3, #1
    b       .Lqq8k_max_lp

.Lqq8k_check_zero:
    fcmp    s0, #0.0
    b.ne    .Lqq8k_quant
    // Zero entire 292-byte block
    mov     x3, x0
    mov     x4, #18                 // 18 * 16 = 288 B
.Lqq8k_zlp:
    stp     xzr, xzr, [x3], #16
    subs    x4, x4, #1
    b.ne    .Lqq8k_zlp
    str     wzr, [x3]               // +4 B = 292 B
    add     x0, x0, #292
    add     x1, x1, #1024
    subs    x2, x2, #1
    b.ne    .Lqq8k_blk
    b       .Lqq8k_ret

.Lqq8k_quant:
    fdiv    s4, s16, s1             // iscale = -127.0f / max
    fdiv    s5, s17, s4             // d = 1.0f / iscale
    str     s5, [x0]                // block.d
    add     x5, x0, #4              // &block.qs[0]
    mov     x3, #0
.Lqq8k_qlp:
    cmp     x3, #256
    b.hs    .Lqq8k_bsums
    ldr     s2, [x1, x3, lsl #2]
    fmul    s2, s2, s4
    fcvtas  w6, s2                  // round nearest ties away
    cmp     w6, #127
    mov     w7, #127
    csel    w6, w7, w6, gt
    cmn     w6, #128
    mov     w7, #-128
    csel    w6, w7, w6, lt
    strb    w6, [x5, x3]
    add     x3, x3, #1
    b       .Lqq8k_qlp

.Lqq8k_bsums:
    add     x6, x0, #260            // &block.bsums[0]
    mov     x3, #0                  // group g = 0..15
.Lqq8k_bs_grp:
    cmp     x3, #16
    b.hs    .Lqq8k_next
    lsl     x7, x3, #4
    ldr     q2, [x5, x7]            // 16 signed int8s
    saddlp  v2.8h, v2.16b
    addv    h2, v2.8h
    str     h2, [x6, x3, lsl #1]
    add     x3, x3, #1
    b       .Lqq8k_bs_grp

.Lqq8k_next:
    add     x0, x0, #292
    add     x1, x1, #1024
    subs    x2, x2, #1
    b.ne    .Lqq8k_blk
.Lqq8k_ret:
    ret

// ============================================================================
// void dequant_row_any(float *dst x0, const void *src x1, uint32_t dtype_id w2, uint64_t k x3)
// Supports GGML_TYPE_F32 (0), GGML_TYPE_F16 (1), GGML_TYPE_Q8_0 (8), GGML_TYPE_Q4_0 (2).
// ============================================================================
    .global dequant_row_any
dequant_row_any:
    cmp     w2, #GGML_TYPE_F32
    b.eq    .Ldq_f32
    cmp     w2, #GGML_TYPE_Q8_0
    b.eq    .Ldq_q8_0
    cmp     w2, #GGML_TYPE_F16
    b.eq    .Ldq_f16
    cmp     w2, #GGML_TYPE_Q4_0
    b.eq    .Ldq_q4_0
    ret

.Ldq_f32:
    lsl     x2, x3, #2
    b       mem_copy

.Ldq_f16:
    cbz     x3, .Ldq_ret
.Ldq_f16_lp:
    cmp     x3, #4
    b.lo    .Ldq_f16_1
    ldr     d0, [x1], #8
    fcvtl   v0.4s, v0.4h
    str     q0, [x0], #16
    sub     x3, x3, #4
    b       .Ldq_f16_lp
.Ldq_f16_1:
    cbz     x3, .Ldq_ret
    ldr     h0, [x1], #2
    fcvt    s0, h0
    str     s0, [x0], #4
    sub     x3, x3, #1
    b       .Ldq_f16_1

.Ldq_q8_0:
    lsr     x3, x3, #5              // nb = k / 32
    cbz     x3, .Ldq_ret
.Ldq_q80_blk:
    ldr     h0, [x1], #2
    fcvt    s0, h0
    mov     x4, #32
.Ldq_q80_el:
    ldrsb   w5, [x1], #1
    scvtf   s1, w5
    fmul    s1, s1, s0
    str     s1, [x0], #4
    subs    x4, x4, #1
    b.ne    .Ldq_q80_el
    subs    x3, x3, #1
    b.ne    .Ldq_q80_blk
    ret

.Ldq_q4_0:
    lsr     x3, x3, #5              // nb = k / 32
    cbz     x3, .Ldq_ret
.Ldq_q40_blk:
    ldr     h0, [x1], #2
    fcvt    s0, h0
    add     x4, x0, #64             // &dst[16]
    mov     x5, #16
.Ldq_q40_el:
    ldrb    w6, [x1], #1
    and     w7, w6, #0xf
    sub     w7, w7, #8
    scvtf   s1, w7
    fmul    s1, s1, s0
    str     s1, [x0], #4
    lsr     w7, w6, #4
    sub     w7, w7, #8
    scvtf   s1, w7
    fmul    s1, s1, s0
    str     s1, [x4], #4
    subs    x5, x5, #1
    b.ne    .Ldq_q40_el
    mov     x0, x4
    subs    x3, x3, #1
    b.ne    .Ldq_q40_blk
.Ldq_ret:
    ret

// ============================================================================
// void gemv_q8_0_q8_0(float *dst x0, const void *w_q8_0 x1, const void *x_q8_0 x2,
//                     uint64_t n_in x3, uint64_t n_out x4)
// ARMv8.2-A NEON + dotprod (sdot) matrix-vector product.
// ============================================================================
    .global gemv_q8_0_q8_0
gemv_q8_0_q8_0:
    cbz     x4, .Lgq80_ret
    lsr     x5, x3, #5              // nb = n_in / 32
    // The pinned ARM64 GGML kernel keeps two groups of four partial sums.
    // Separate FMUL and FADD preserve its rounding before the next quantizer.
    .macro q8_block
    ldr     h1, [x1]
    ldr     h2, [x6]
    fcvt    s1, h1
    fcvt    s2, h2
    fmul    s1, s1, s2
    ldur    q3, [x1, #2]
    ldur    q4, [x1, #18]
    ldur    q5, [x6, #2]
    ldur    q6, [x6, #18]
    movi    v7.4s, #0
    sdot    v7.4s, v3.16b, v5.16b
    sdot    v7.4s, v4.16b, v6.16b
    add     x1, x1, #34
    add     x6, x6, #34
    .endm
.Lgq80_row:
    movi    v0.4s, #0
    movi    v16.4s, #0
    mov     x6, x2
    lsr     x7, x5, #1
    cbz     x7, .Lgq80_reduce
.Lgq80_blk:
    q8_block
    scvtf   v7.4s, v7.4s
    fmul    v7.4s, v7.4s, v1.s[0]
    fadd    v0.4s, v0.4s, v7.4s
    q8_block
    scvtf   v7.4s, v7.4s
    fmul    v7.4s, v7.4s, v1.s[0]
    fadd    v16.4s, v16.4s, v7.4s
    subs    x7, x7, #1
    b.ne    .Lgq80_blk
.Lgq80_reduce:
    faddp   v0.4s, v0.4s, v0.4s
    faddp   v16.4s, v16.4s, v16.4s
    faddp   s0, v0.2s
    faddp   s16, v16.2s
    fadd    s0, s0, s16
    tbz     x5, #0, .Lgq80_store
    q8_block
    addv    s7, v7.4s
    scvtf   s7, s7
    fmadd   s0, s7, s1, s0
.Lgq80_store:
    .purgem q8_block
    str     s0, [x0], #4
    subs    x4, x4, #1
    b.ne    .Lgq80_row
.Lgq80_ret:
    ret

// ============================================================================
// void gemv_q4_0_q8_0(float *dst x0, const void *w_q4_0 x1, const void *x_q8_0 x2,
//                     uint64_t n_in x3, uint64_t n_out x4)
// ARMv8.2-A NEON + dotprod (sdot) Q4_0 x Q8_0 matrix-vector product.
// ============================================================================
    .global gemv_q4_0_q8_0
gemv_q4_0_q8_0:
    cbz     x4, .Lgq40_ret
    lsr     x5, x3, #5              // nb = n_in / 32
    movi    v16.16b, #0x0f
    movi    v17.16b, #8
.Lgq40_row:
    movi    v0.4s, #0
    mov     x6, x2
    mov     x7, x5
.Lgq40_blk:
    ldr     h1, [x1]
    ldr     h2, [x6]
    fcvt    s1, h1
    fcvt    s2, h2
    fmul    s1, s1, s2

    ldur    q3, [x1, #2]            // 16 packed bytes
    and     v4.16b, v3.16b, v16.16b // low nibbles (0..15)
    ushr    v5.16b, v3.16b, #4      // high nibbles (16..31)
    sub     v4.16b, v4.16b, v17.16b // signed [-8..7]
    sub     v5.16b, v5.16b, v17.16b

    ldur    q6, [x6, #2]
    ldur    q7, [x6, #18]
    movi    v18.4s, #0
    sdot    v18.4s, v4.16b, v6.16b
    sdot    v18.4s, v5.16b, v7.16b
    addv    s18, v18.4s
    scvtf   s18, s18
    fmadd   s0, s18, s1, s0

    add     x1, x1, #18
    add     x6, x6, #34
    subs    x7, x7, #1
    b.ne    .Lgq40_blk

    str     s0, [x0], #4
    subs    x4, x4, #1
    b.ne    .Lgq40_row
.Lgq40_ret:
    ret

// ============================================================================
// void gemv_f32(float *dst x0, const float *w_f32 x1, const float *x_f32 x2,
//               uint64_t n_in x3, uint64_t n_out x4)
// ============================================================================
    .global gemv_f32
gemv_f32:
    cbz     x4, .Lgf32_ret
.Lgf32_row:
    movi    v0.4s, #0
    mov     x5, x2
    mov     x6, x3
    // Four independent accumulators, reduced in the pinned CPU order.
    movi    v3.4s, #0
    movi    v4.4s, #0
    movi    v5.4s, #0
.Lgf32_16:
    cmp     x6, #16
    b.lo    .Lgf32_reduce
    ldp     q1, q2, [x1], #32
    ldp     q6, q7, [x5], #32
    fmla    v0.4s, v1.4s, v6.4s
    fmla    v3.4s, v2.4s, v7.4s
    ldp     q1, q2, [x1], #32
    ldp     q6, q7, [x5], #32
    fmla    v4.4s, v1.4s, v6.4s
    fmla    v5.4s, v2.4s, v7.4s
    sub     x6, x6, #16
    b       .Lgf32_16
.Lgf32_reduce:
    fadd    v0.4s, v0.4s, v4.4s
    fadd    v3.4s, v3.4s, v5.4s
    fadd    v0.4s, v0.4s, v3.4s
.Lgf32_rem:
    faddp   v0.4s, v0.4s, v0.4s
    faddp   s0, v0.2s
.Lgf32_1:
    cbz     x6, .Lgf32_store
    ldr     s1, [x1], #4
    ldr     s2, [x5], #4
    fmadd   s0, s1, s2, s0
    sub     x6, x6, #1
    b       .Lgf32_1
.Lgf32_store:
    str     s0, [x0], #4
    subs    x4, x4, #1
    b.ne    .Lgf32_row
.Lgf32_ret:
    ret

// ============================================================================
// void swiglu_clamp_f32(float *dst x0, const float *gate x1, const float *up x2,
//                       uint64_t n x3, float limit s0)
// Matches ggml swiglu_oai / clamp: g = min(gate, limit), u = clamp(up, -limit, +limit),
// dst = (g / (1 + exp(-g))) * u.
// ============================================================================
    .global swiglu_clamp_f32
swiglu_clamp_f32:
    cbz     x3, .Lswg_ret
    stp     x19, x20, [sp, #-64]!
    stp     x21, x22, [sp, #16]
    str     x30, [sp, #32]
    stp     d8, d9,   [sp, #48]

    mov     x19, x0
    mov     x20, x1
    mov     x21, x2
    mov     x22, x3
    fmov    s8, s0                  // +limit
    fneg    s9, s0                  // -limit

    // ggml_compute_forward_swiglu_clamp_f32 uses scalar expf, with
    // the division rounded before multiplication by the up projection.
.Lswg_lp:
    ldr     s0, [x20], #4
    fmin    s0, s0, s8
    str     s0, [sp, #-16]!
    fneg    s0, s0
    bl      i4_expf
    ldr     s1, [sp], #16
    fmov    s2, #1.0
    fadd    s0, s0, s2
    fdiv    s0, s1, s0
    ldr     s2, [x21], #4
    fmin    s2, s2, s8
    fmax    s2, s2, s9
    fmul    s0, s0, s2
    str     s0, [x19], #4
    subs    x22, x22, #1
    b.ne    .Lswg_lp
.Lswg_done:
    ldp     d8, d9,   [sp, #48]
    ldr     x30, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #64
.Lswg_ret:
    ret

    .section .rodata
    .balign 16
.Lq8_consts:
    .float  127.0                   // +0
    .float  0.007874015748031496    // +4 (1.0 / 127.0)
    .float  -127.0                  // +8
