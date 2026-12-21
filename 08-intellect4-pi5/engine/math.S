// ARMv8.2-A scalar and NEON math kernels for INTELLECT-4:
// - Double-backed 0.5-ULP expf, logf, softplus (log1p(exp(x))), sigmoid, sincos
// - Weighted and parameterless RMSNorm (NEON)
// - Sylvester fast Walsh-Hadamard transform (O(n log n) + 1/sqrt(n))
// - Interleaved (LLAMA_ROPE_TYPE_NORM) partial RoPE, YaRN frequency table init, and de-RoPE

.include "constants.inc"

    .text

// ============================================================================
// d0 = i4_exp_f64(d0), clamped to [-700.0, 700.0]
// Clobbers: x9, x10, d0-d5
// ============================================================================
    .global i4_exp_f64
i4_exp_f64:
    adrp    x9, .Lmath_consts
    add     x9, x9, :lo12:.Lmath_consts
    ldr     d1, [x9, #0]            // -700.0
    fmax    d0, d0, d1
    ldr     d1, [x9, #8]            // +700.0
    fmin    d0, d0, d1
    ldr     d1, [x9, #16]           // LOG2E
    fmul    d1, d0, d1
    frintn  d1, d1
    fcvtzs  x10, d1
    ldr     d2, [x9, #24]           // LN2
    fmsub   d0, d1, d2, d0          // r = x - k * ln(2)

    ldr     d3, [x9, #32]           // 1/10!
    ldr     d4, [x9, #40]           // 1/9!
    fmadd   d3, d3, d0, d4
    ldr     d4, [x9, #48]           // 1/8!
    fmadd   d3, d3, d0, d4
    ldr     d4, [x9, #56]           // 1/7!
    fmadd   d3, d3, d0, d4
    ldr     d4, [x9, #64]           // 1/6!
    fmadd   d3, d3, d0, d4
    ldr     d4, [x9, #72]           // 1/5!
    fmadd   d3, d3, d0, d4
    ldr     d4, [x9, #80]           // 1/4!
    fmadd   d3, d3, d0, d4
    ldr     d4, [x9, #88]           // 1/3!
    fmadd   d3, d3, d0, d4
    ldr     d4, [x9, #96]           // 0.5
    fmadd   d3, d3, d0, d4
    ldr     d4, [x9, #104]          // 1.0
    fmadd   d3, d3, d0, d4
    fmadd   d3, d3, d0, d4

    add     x10, x10, #1023
    lsl     x10, x10, #52
    fmov    d2, x10
    fmul    d0, d3, d2
    ret

// ============================================================================
// s0 = i4_expf(s0)
// Clobbers: x9, x10, d0-d5
// ============================================================================
    .global i4_expf
i4_expf:
    str     x30, [sp, #-16]!
    adrp    x9, .Lmath_consts
    add     x9, x9, :lo12:.Lmath_consts
    ldr     s1, [x9, #240]          // -103.97208f
    fcmp    s0, s1
    b.le    .Lexpf_zero
    ldr     s1, [x9, #244]          // 88.72283f
    fmin    s0, s0, s1
    fcvt    d0, s0
    bl      i4_exp_f64
    fcvt    s0, d0
    ldr     x30, [sp], #16
    ret
.Lexpf_zero:
    fmov    s0, wzr
    ldr     x30, [sp], #16
    ret

// ============================================================================
// d0 = i4_log_f64(d0) (for d0 > 0)
// Clobbers: x9, x10, x11, x12, d0-d5
// ============================================================================
    .global i4_log_f64
i4_log_f64:
    adrp    x9, .Lmath_consts
    add     x9, x9, :lo12:.Lmath_consts
    fmov    x10, d0
    lsr     x11, x10, #52
    sub     x11, x11, #1023
    ldr     x12, [x9, #112]         // mantissa mask 0x000fffffffffffff
    and     x10, x10, x12
    ldr     x12, [x9, #120]         // 0x3ff0000000000000 (1.0)
    orr     x10, x10, x12
    fmov    d0, x10
    ldr     d1, [x9, #128]          // sqrt(2)
    fcmp    d0, d1
    b.lo    .Llog_red
    ldr     d1, [x9, #96]           // 0.5
    fmul    d0, d0, d1
    add     x11, x11, #1
.Llog_red:
    ldr     d1, [x9, #104]          // 1.0
    fsub    d2, d0, d1
    fadd    d3, d0, d1
    fdiv    d0, d2, d3              // u = (m - 1) / (m + 1)
    fmul    d2, d0, d0              // u^2
    ldr     d3, [x9, #136]          // 1/13
    ldr     d4, [x9, #144]          // 1/11
    fmadd   d3, d3, d2, d4
    ldr     d4, [x9, #152]          // 1/9
    fmadd   d3, d3, d2, d4
    ldr     d4, [x9, #160]          // 1/7
    fmadd   d3, d3, d2, d4
    ldr     d4, [x9, #168]          // 1/5
    fmadd   d3, d3, d2, d4
    ldr     d4, [x9, #176]          // 1/3
    fmadd   d3, d3, d2, d4
    ldr     d4, [x9, #104]          // 1.0
    fmadd   d3, d3, d2, d4
    fmul    d3, d3, d0
    fadd    d3, d3, d3
    scvtf   d4, x11
    ldr     d5, [x9, #24]           // LN2
    fmadd   d0, d4, d5, d3
    ret

// ============================================================================
// s0 = i4_logf(s0)
// ============================================================================
    .global i4_logf
i4_logf:
    str     x30, [sp, #-16]!
    fcvt    d0, s0
    bl      i4_log_f64
    fcvt    s0, d0
    ldr     x30, [sp], #16
    ret

// ============================================================================
// s0 = i4_sigmoidf(s0) = 1.0f / (1.0f + expf(-s0))
// ============================================================================
    .global i4_sigmoidf
i4_sigmoidf:
    str     x30, [sp, #-16]!
    fneg    s0, s0
    bl      i4_expf
    fmov    s1, #1.0
    fadd    s0, s0, s1
    fdiv    s0, s1, s0
    ldr     x30, [sp], #16
    ret

// ============================================================================
// s0 = i4_sqrt_softplusf(s0) = sqrtf(logf(1.0f + expf(s0)))
// Overflow-safe: for x > 20.0f, log(1 + exp(x)) == x in FP32.
// ============================================================================
    .global i4_sqrt_softplusf
i4_sqrt_softplusf:
    str     x30, [sp, #-16]!
    fmov    s1, #20.0
    fcmp    s0, s1
    b.gt    .Lssp_large
    // Match the FP32 boundaries in sqrtf(log1pf(expf(x))).
    bl      i4_expf
    // log1p(y) rounds to y for positive y below 2^-25.
    mov     w9, #0x33000000
    fmov    s1, w9
    fcmp    s0, s1
    b.lo    .Lssp_large
    fcvt    d0, s0
    fmov    d1, #1.0
    fadd    d0, d0, d1
    bl      i4_log_f64
    fcvt    s0, d0
    fsqrt   s0, s0
    ldr     x30, [sp], #16
    ret
.Lssp_large:
    fsqrt   s0, s0
    ldr     x30, [sp], #16
    ret

// ============================================================================
// (s0 = sin, s1 = cos) = i4_sincosf(s0)
// Clobbers: x9, x10, d0-d6
// ============================================================================
    .global i4_sincosf
i4_sincosf:
    adrp    x9, .Lmath_consts
    add     x9, x9, :lo12:.Lmath_consts
    fcvt    d0, s0
    ldr     d1, [x9, #184]          // 2/pi
    fmul    d1, d0, d1
    frintn  d1, d1
    fcvtzs  x10, d1
    ldr     d2, [x9, #192]          // PIO2_HI
    fmsub   d0, d1, d2, d0
    ldr     d2, [x9, #200]          // PIO2_LO
    fmsub   d0, d1, d2, d0
    fmul    d2, d0, d0              // r^2

    // Arm optimized-routines v23.01, math/sincosf.h and math/sincosf_data.c.
    // Keep the same polynomial grouping as the native sincosf routine.
    adrp    x9, .Larm_trig
    add     x9, x9, :lo12:.Larm_trig
    fmul    d1, d0, d2              // r^3
    fmul    d3, d2, d2              // r^4
    ldp     d4, d5, [x9, #0]        // c0, c1
    fmadd   d4, d2, d5, d4
    ldp     d5, d6, [x9, #16]       // c2, c3
    fmadd   d4, d3, d5, d4
    ldr     d5, [x9, #32]           // c4
    fmadd   d6, d2, d5, d6
    fmul    d3, d3, d2              // r^6
    fmadd   d4, d3, d6, d4
    ldr     d5, [x9, #40]           // s1
    fmadd   d3, d1, d5, d0
    ldp     d5, d6, [x9, #48]       // s2, s3
    fmadd   d5, d2, d6, d5
    fmul    d1, d1, d2              // r^5
    fmadd   d3, d1, d5, d3

    ands    x10, x10, #3
    b.eq    .Lsc_0
    cmp     x10, #1
    b.eq    .Lsc_1
    cmp     x10, #2
    b.eq    .Lsc_2
    fneg    d0, d4
    fmov    d1, d3
    b       .Lsc_out
.Lsc_0:
    fmov    d0, d3
    fmov    d1, d4
    b       .Lsc_out
.Lsc_1:
    fmov    d0, d4
    fneg    d1, d3
    b       .Lsc_out
.Lsc_2:
    fneg    d0, d3
    fneg    d1, d4
.Lsc_out:
    fcvt    s0, d0
    fcvt    s1, d1
    ret

// ============================================================================
// void rmsnorm_f32(float *dst x0, const float *src x1, const float *weight_or_null x2,
//                  uint64_t n x3, float eps s0)
// Supports dst == src and weight_or_null == NULL (parameterless RMSNorm).
// ============================================================================
    .global rmsnorm_f32
rmsnorm_f32:
    cbz     x3, .Lrms_ret
    // GGML squares in float, accumulates in ggml_float (double), then
    // narrows the mean once before adding the float epsilon.
    fmov    d1, xzr
    mov     x4, x1
    mov     x5, x3
.Lrms_acc1:
    ldr     s2, [x4], #4
    fmul    s2, s2, s2
    fcvt    d2, s2
    fadd    d1, d1, d2
    subs    x5, x5, #1
    b.ne    .Lrms_acc1
    ucvtf   d2, x3
    fdiv    d1, d1, d2
    fcvt    s1, d1
    fadd    s1, s1, s0              // mean(x^2) + eps
    fsqrt   s1, s1
    fmov    s2, #1.0
    fdiv    s1, s2, s1              // inv_rms
    dup     v1.4s, v1.s[0]

    cbz     x2, .Lrms_noweight
    mov     x5, x3
.Lrms_w4:
    cmp     x5, #4
    b.lo    .Lrms_w1
    ldr     q2, [x1], #16
    ldr     q3, [x2], #16
    fmul    v2.4s, v2.4s, v1.4s
    fmul    v2.4s, v2.4s, v3.4s
    str     q2, [x0], #16
    sub     x5, x5, #4
    b       .Lrms_w4
.Lrms_w1:
    cbz     x5, .Lrms_ret
    ldr     s2, [x1], #4
    ldr     s3, [x2], #4
    fmul    s2, s2, s1
    fmul    s2, s2, s3
    str     s2, [x0], #4
    sub     x5, x5, #1
    b       .Lrms_w1

.Lrms_noweight:
    mov     x5, x3
.Lrms_nw4:
    cmp     x5, #4
    b.lo    .Lrms_nw1
    ldr     q2, [x1], #16
    fmul    v2.4s, v2.4s, v1.4s
    str     q2, [x0], #16
    sub     x5, x5, #4
    b       .Lrms_nw4
.Lrms_nw1:
    cbz     x5, .Lrms_ret
    ldr     s2, [x1], #4
    fmul    s2, s2, s1
    str     s2, [x0], #4
    sub     x5, x5, #1
    b       .Lrms_nw1
.Lrms_ret:
    ret

// ============================================================================
// void hadamard_f32(float *vec x0, uint64_t n x1)
// In-place Sylvester fast Walsh-Hadamard transform scaled by 1 / sqrtf(n).
// n must be a power of 2 >= 1.
// ============================================================================
    .global hadamard_f32
hadamard_f32:
    cmp     x1, #1
    b.ls    .Lhad_ret
    mov     x2, #1                  // s = 1
.Lhad_stage:
    cmp     x2, x1
    b.hs    .Lhad_norm
    lsl     x3, x2, #1              // step = 2 * s
    mov     x4, #0                  // base = 0
.Lhad_blk:
    cmp     x4, x1
    b.hs    .Lhad_next_s
    mov     x5, #0                  // j = 0
    add     x6, x0, x4, lsl #2      // &vec[base]
    add     x7, x6, x2, lsl #2      // &vec[base + s]
.Lhad_vec4:
    sub     x8, x2, x5
    cmp     x8, #4
    b.lo    .Lhad_scalar
    ldr     q0, [x6]
    ldr     q1, [x7]
    fadd    v2.4s, v0.4s, v1.4s
    fsub    v3.4s, v0.4s, v1.4s
    str     q2, [x6], #16
    str     q3, [x7], #16
    add     x5, x5, #4
    b       .Lhad_vec4
.Lhad_scalar:
    cmp     x5, x2
    b.hs    .Lhad_next_blk
    ldr     s0, [x6]
    ldr     s1, [x7]
    fadd    s2, s0, s1
    fsub    s3, s0, s1
    str     s2, [x6], #4
    str     s3, [x7], #4
    add     x5, x5, #1
    b       .Lhad_scalar
.Lhad_next_blk:
    add     x4, x4, x3
    b       .Lhad_blk
.Lhad_next_s:
    lsl     x2, x2, #1
    b       .Lhad_stage

.Lhad_norm:
    ucvtf   s0, x1
    fsqrt   s0, s0
    fmov    s1, #1.0
    fdiv    s0, s1, s0
    dup     v0.4s, v0.s[0]
    mov     x2, x0
    mov     x3, x1
.Lhad_sc4:
    cmp     x3, #4
    b.lo    .Lhad_sc1
    ldr     q1, [x2]
    fmul    v1.4s, v1.4s, v0.4s
    str     q1, [x2], #16
    sub     x3, x3, #4
    b       .Lhad_sc4
.Lhad_sc1:
    cbz     x3, .Lhad_ret
    ldr     s1, [x2]
    fmul    s1, s1, s0
    str     s1, [x2], #4
    sub     x3, x3, #1
    b       .Lhad_sc1
.Lhad_ret:
    ret

// ============================================================================
// void init_yarn_inv_freq(float *out x0, uint32_t rope_dim w1, uint32_t n_ctx_orig w2,
//                         float freq_base s0, float freq_scale s1,
//                         float beta_fast s2, float beta_slow s3, float ext_factor s4)
// Precomputes per-pair effective inverse frequencies matching ggml rope_yarn.
// ============================================================================
    .global init_yarn_inv_freq
init_yarn_inv_freq:
    mov     w3, #0
    b       .Liy_common
    // Same parameters. The engine needs the recurrence, not a pre-scaled angle.
    .global init_yarn_params
init_yarn_params:
    mov     w3, #1
.Liy_common:
    stp     x19, x20, [sp, #-112]!
    stp     x21, x22, [sp, #16]
    stp     x23, x30, [sp, #32]
    stp     d8, d9,   [sp, #48]
    stp     d10, d11, [sp, #64]
    stp     d12, d13, [sp, #80]
    stp     d14, d15, [sp, #96]

    mov     x19, x0                 // out
    mov     w23, w3
    mov     w20, w1                 // rope_dim
    mov     w21, w2                 // n_ctx_orig
    fmov    s8, s0                  // freq_base
    fmov    s9, s1                  // freq_scale
    fmov    s10, s2                 // beta_fast
    fmov    s11, s3                 // beta_slow
    fmov    s12, s4                 // ext_factor

    // theta_scale = powf(freq_base, -2.0f / rope_dim) = exp(-2.0 * log(freq_base) / rope_dim)
    fcvt    d0, s8
    bl      i4_log_f64
    fmov    d8, d0                  // ln(freq_base)
    ucvtf   d1, w20
    fmov    d2, #-2.0
    fmul    d0, d8, d2
    fdiv    d0, d0, d1
    bl      i4_exp_f64
    fcvt    s13, d0                 // s13 = theta_scale (float32, matching ggml powf)

    // Compute corr_dims[0] (s14) and corr_dims[1] (s15) when ext_factor != 0
    fmov    s14, wzr
    fmov    s15, wzr
    fcmp    s12, #0.0
    b.eq    .Liy_loop_init

    // corr_dim(n_rot) = n_dims * logf(n_ctx_orig / (n_rot * 2 * pi)) / (2 * logf(base))
    adrp    x9, .Lmath_consts
    add     x9, x9, :lo12:.Lmath_consts
    ldr     s5, [x9, #256]          // 2*pi (float32)
    ucvtf   s6, w21                 // (float)n_ctx_orig
    fmul    s7, s10, s5             // beta_fast * 2*pi
    fdiv    s0, s6, s7
    bl      i4_logf
    ucvtf   s6, w20
    fmul    s0, s0, s6
    fcvt    s7, d8                  // logf(freq_base)
    fadd    s7, s7, s7              // 2 * logf(freq_base)
    fdiv    s0, s0, s7
    frintm  s0, s0                  // floorf(start)
    fmov    s6, wzr
    fmax    s14, s0, s6             // corr_dims[0] = max(0, floor(start))

    adrp    x9, .Lmath_consts
    add     x9, x9, :lo12:.Lmath_consts
    ldr     s5, [x9, #256]          // 2*pi
    ucvtf   s6, w21
    fmul    s7, s11, s5             // beta_slow * 2*pi
    fdiv    s0, s6, s7
    bl      i4_logf
    ucvtf   s6, w20
    fmul    s0, s0, s6
    fcvt    s7, d8
    fadd    s7, s7, s7
    fdiv    s0, s0, s7
    frintp  s0, s0                  // ceilf(end)
    sub     w22, w20, #1
    scvtf   s6, w22
    fmin    s15, s0, s6             // corr_dims[1] = min(n_dims - 1, ceil(end))

.Liy_loop_init:
    cbz     w23, .Liy_table
    stp     s13, s9, [x19]          // ratio between successive pairs, interpolation scale
    stp     s14, s15, [x19, #8]     // correction dimensions
    str     s12, [x19, #16]         // extension factor
    b       .Liy_done
.Liy_table:
    lsr     w22, w20, #1            // n_pairs = rope_dim / 2
    mov     w23, #0                 // m = 0
    fmov    s8, #1.0                // cur_theta = 1.0f

.Liy_loop:
    cmp     w23, w22
    b.hs    .Liy_done
    fmul    s0, s9, s8              // theta_interp = freq_scale * cur_theta
    fcmp    s12, #0.0
    b.eq    .Liy_store

    // y = (m - corr_dims[0]) / max(0.001f, corr_dims[1] - corr_dims[0])
    ucvtf   s1, w23
    fsub    s1, s1, s14
    fsub    s2, s15, s14
    adrp    x9, .Lmath_consts
    add     x9, x9, :lo12:.Lmath_consts
    ldr     s3, [x9, #260]          // 0.001f
    fmax    s2, s2, s3
    fdiv    s1, s1, s2              // y
    fmov    s3, wzr
    fmax    s1, s1, s3
    fmov    s4, #1.0
    fmin    s1, s1, s4
    fsub    s1, s4, s1              // 1 - clamp(y, 0, 1)
    fmul    s1, s1, s12             // ramp_mix = (...) * ext_factor
    fsub    s2, s4, s1              // 1 - ramp_mix
    fmul    s0, s0, s2
    fmadd   s0, s8, s1, s0          // theta_interp*(1 - ramp_mix) + theta_extrap*ramp_mix

.Liy_store:
    str     s0, [x19, w23, uxtw #2]
    fmul    s8, s8, s13             // cur_theta *= theta_scale
    add     w23, w23, #1
    b       .Liy_loop

.Liy_done:
    ldp     d14, d15, [sp, #96]
    ldp     d12, d13, [sp, #80]
    ldp     d10, d11, [sp, #64]
    ldp     d8, d9,   [sp, #48]
    ldp     x23, x30, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #112
    ret

// ============================================================================
// void apply_rope_norm_f32(float *data x0, uint32_t n_heads w1, uint32_t head_dim w2,
//                          uint32_t rope_dim w3, int32_t pos w4,
//                          const float *inv_freq x5, float sin_sign s0)
// Rotates interleaved pairs (v[off + 2*m], v[off + 2*m + 1]) in-place for all heads,
// where off = head_dim - rope_dim. sin_sign = +1.0f forward, -1.0f inverse (de-RoPE).
// ============================================================================
    .global apply_rope_norm_f32
apply_rope_norm_f32:
    mov     w6, #0
    b       .Lrp_common
    .global apply_rope_params_f32
apply_rope_params_f32:
    mov     w6, #1
.Lrp_common:
    cbz     w1, .Lrp_ret
    cbz     w3, .Lrp_ret
    stp     x19, x20, [sp, #-80]!
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    stp     x25, x30, [sp, #48]
    stp     d8, d9,   [sp, #64]

    mov     x19, x0                 // data
    mov     w20, w1                 // n_heads
    mov     w21, w2                 // head_dim
    lsr     w22, w3, #1             // n_pairs = rope_dim / 2
    sub     w23, w2, w3             // nope_off = head_dim - rope_dim
    scvtf   s8, w4                  // (float)pos
    fmov    s9, s0                  // sin_sign
    mov     x24, x5                 // table or recurrence parameters
    mov     w15, w6                 // i4_sincosf preserves x15

    mov     w25, #0                 // pair idx m
.Lrp_pair:
    cmp     w25, w22
    b.hs    .Lrp_done
    cbz     w15, .Lrp_table
    // Round after each multiplication starting from the actual position.
    ldp     s16, s17, [x24]
    ldr     s18, [x24, #16]
    fmul    s0, s17, s8
    fcmp    s18, #0.0
    b.eq    .Lrp_advance
    ldp     s19, s20, [x24, #8]
    ucvtf   s1, w25
    fsub    s1, s1, s19
    fsub    s2, s20, s19
    adrp    x9, .Lmath_consts
    add     x9, x9, :lo12:.Lmath_consts
    ldr     s3, [x9, #260]
    fmax    s2, s2, s3
    fdiv    s1, s1, s2
    fmov    s3, wzr
    fmax    s1, s1, s3
    fmov    s4, #1.0
    fmin    s1, s1, s4
    fsub    s1, s4, s1
    fmul    s1, s1, s18
    fsub    s2, s4, s1
    fmul    s1, s1, s8
    fmadd   s0, s0, s2, s1
.Lrp_advance:
    fmul    s8, s8, s16
    b       .Lrp_trig
.Lrp_table:
    ldr     s0, [x24, w25, uxtw #2]
    fmul    s0, s0, s8
.Lrp_trig:
    bl      i4_sincosf              // s0 = sin, s1 = cos
    fmul    s0, s0, s9              // s0 = sin * sin_sign

    add     w6, w23, w25, lsl #1    // elem_off = nope_off + 2*m
    add     x7, x19, w6, uxtw #2    // &data[0 * head_dim + elem_off]
    lsl     x8, x21, #2             // head_stride_bytes = head_dim * 4
    mov     w9, w20                 // head counter
.Lrp_head:
    ldp     s2, s3, [x7]            // x0, x1
    fmul    s4, s2, s1              // x0 * cos
    fmsub   s4, s3, s0, s4          // x0 * cos - x1 * sin
    fmul    s5, s3, s1              // x1 * cos
    fmadd   s5, s2, s0, s5          // x0 * sin + x1 * cos
    stp     s4, s5, [x7]
    add     x7, x7, x8
    subs    w9, w9, #1
    b.ne    .Lrp_head

    add     w25, w25, #1
    b       .Lrp_pair

.Lrp_done:
    ldp     d8, d9,   [sp, #64]
    ldp     x25, x30, [sp, #48]
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #80
.Lrp_ret:
    ret

    .section .rodata
    .balign 16
.Lmath_consts:
    .double -700.0                          // +0
    .double 700.0                           // +8
    .double 1.44269504088896340736          // +16 LOG2E
    .double 0.69314718055994530942          // +24 LN2
    .double 2.75573192239858906526e-7       // +32 1/10!
    .double 2.75573192239858906526e-6       // +40 1/9!
    .double 2.48015873015873015873e-5       // +48 1/8!
    .double 1.98412698412698412698e-4       // +56 1/7!
    .double 1.38888888888888888889e-3       // +64 1/6!
    .double 8.33333333333333333333e-3       // +72 1/5!
    .double 4.16666666666666666667e-2       // +80 1/4!
    .double 1.66666666666666666667e-1       // +88 1/3!
    .double 0.5                             // +96 0.5
    .double 1.0                             // +104 1.0
    .quad   0x000fffffffffffff              // +112 mantissa mask
    .quad   0x3ff0000000000000              // +120 1.0 bits
    .double 1.41421356237309504880          // +128 sqrt(2)
    .double 7.69230769230769230769e-2       // +136 1/13
    .double 9.09090909090909090909e-2       // +144 1/11
    .double 1.11111111111111111111e-1       // +152 1/9
    .double 1.42857142857142857143e-1       // +160 1/7
    .double 0.2                             // +168 1/5
    .double 3.33333333333333333333e-1       // +176 1/3
    .double 0.63661977236758134308          // +184 2/pi
    .double 1.57079632679489655800          // +192 PIO2_HI
    .double 6.12323399573676603587e-17      // +200 PIO2_LO
    .double 2.75573192239858906526e-6       // +208 +1/9!
    .double -1.98412698412698412698e-4      // +216 -1/7!
    .double -1.66666666666666666667e-1      // +224 -1/3!
    .double -1.38888888888888888889e-3      // +232 -1/6!
    .float  -103.97208                      // +240 expf underflow
    .float  88.72283                        // +244 expf overflow
    .double -0.5                            // +248 -0.5
    .float  6.283185307179586               // +256 2*pi
    .float  0.001                           // +260 0.001f

// Range-reduced FP32 exponential for four attention scores.
// Match the NEON polynomial in llama.cpp ggml-cpu/vec.h at 165d8a2f.
// Retain the scalar path for extreme arguments. Preserves x11-x15 and d8-d15.
    .text
    .global i4_exp4_neon
i4_exp4_neon:
    adrp    x9, .Lexp4_coeffs
    add     x9, x9, :lo12:.Lexp4_coeffs
    ld1r    {v16.4s}, [x9], #4
    ld1r    {v17.4s}, [x9], #4
    ld1r    {v18.4s}, [x9], #4
    ld1r    {v19.4s}, [x9], #4
    ld1r    {v20.4s}, [x9], #4
    ld1r    {v21.4s}, [x9], #4
    ld1r    {v22.4s}, [x9], #4
    ld1r    {v23.4s}, [x9], #4
    ld1r    {v24.4s}, [x9], #4
    ld1r    {v25.4s}, [x9], #4
    mov     v1.16b, v16.16b
    fmla    v1.4s, v0.4s, v17.4s
    fsub    v2.4s, v1.4s, v16.4s
    facgt   v3.4s, v2.4s, v25.4s
    umaxv   s3, v3.4s
    fmov    w10, s3
    cbnz    w10, .Lexp4_extreme
    fmls    v0.4s, v2.4s, v18.4s
    fmls    v0.4s, v2.4s, v19.4s
    shl     v1.4s, v1.4s, #23
    fmov    v4.4s, #1.0
    add     v4.4s, v4.4s, v1.4s
    fmul    v5.4s, v0.4s, v0.4s
    fmla    v21.4s, v22.4s, v0.4s
    fmla    v23.4s, v24.4s, v0.4s
    fmul    v20.4s, v20.4s, v0.4s
    fmla    v21.4s, v23.4s, v5.4s
    fmla    v20.4s, v21.4s, v5.4s
    mov     v0.16b, v4.16b
    fmla    v0.4s, v20.4s, v4.4s
    ret
.Lexp4_extreme:
    str     x30, [sp, #-32]!
    str     q0, [sp, #16]
    ldr     s0, [sp, #16]
    bl      i4_expf
    str     s0, [sp, #16]
    ldr     s0, [sp, #20]
    bl      i4_expf
    str     s0, [sp, #20]
    ldr     s0, [sp, #24]
    bl      i4_expf
    str     s0, [sp, #24]
    ldr     s0, [sp, #28]
    bl      i4_expf
    str     s0, [sp, #28]
    ldr     q0, [sp, #16]
    ldr     x30, [sp], #32
    ret
    .section .rodata
    .balign 16
.Lexp4_coeffs:
    .word   0x4b400000        // 0x1.8p23
    .word   0x3fb8aa3b        // 0x1.715476p0
    .word   0x3f317200        // 0x1.62e4p-1
    .word   0x35bfbe8e        // 0x1.7f7d1cp-20
    .word   0x3f7ffff6        // 0x1.ffffecp-1
    .word   0x3efffedb        // 0x1.fffdb6p-2
    .word   0x3e2aaf33        // 0x1.555e66p-3
    .word   0x3d2b9f17        // 0x1.573e2ep-5
    .word   0x3c072010        // 0x1.0e4020p-7
    .word   0x42fc0000        // 0x1.f8p6

// Trigonometric polynomial and constants adapted under the MIT license.
// Copyright (c) 2018-2019, Arm Limited.
// MIT License
// -----------
//
// Copyright (c) 1999-2022, Arm Limited.
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
    .balign 16
.Larm_trig:
    .quad 0x3ff0000000000000  // 0x1p0
    .quad 0xbfdffffffd0c621c  // -0x1.ffffffd0c621cp-2
    .quad 0x3fa55553e1068f19  // 0x1.55553e1068f19p-5
    .quad 0xbf56c087e89a359d  // -0x1.6c087e89a359dp-10
    .quad 0x3ef99343027bf8c3  // 0x1.99343027bf8c3p-16
    .quad 0xbfc555545995a603  // -0x1.555545995a603p-3
    .quad 0x3f81107605230bc4  // 0x1.1107605230bc4p-7
    .quad 0xbf2994eb3774cf24  // -0x1.994eb3774cf24p-13
