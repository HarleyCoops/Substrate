// ARMv8.2-A FP64 NEON attention kernels for Looped Weight-Space Programming:
// - wsp_attn_head_f64:    exact general attention (none / causal / KV-cached decode),
//                         with dk==1 scalar fast path, NEON fmla.2d dot/V-sum, and exact 0-weight skip.
// - wsp_attn_grid5x5_f64: exact 5x5 local neighborhood attention for 2D grid models (maze),
//                         mathematically bit-identical to full attention (outside weight < e^-400).

.include "constants.inc"

    .text

// ============================================================================
// void wsp_attn_head_f64(double *O x0, const double *Q x1, const double *K x2,
//                        const double *V x3, double *scores x4,
//                        const wsp_attn_args_t *args x5)
// Computes exact scaled dot-product softmax attention for one head.
// O, Q, K, V are pre-offset to the head's column slice (q_off / v_off).
// ============================================================================
    .global wsp_attn_head_f64
wsp_attn_head_f64:
    stp     x19, x20, [sp, #-112]!
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    stp     x25, x26, [sp, #48]
    stp     x27, x28, [sp, #64]
    stp     x29, x30, [sp, #80]
    str     d8,       [sp, #96]

    mov     x19, x0                 // O
    mov     x20, x1                 // Q
    mov     x21, x2                 // K
    mov     x22, x3                 // V
    mov     x23, x4                 // scores[n_k]
    mov     x29, x5                 // args

    ldr     x24, [x29, #AARG_N_Q]
    ldr     x25, [x29, #AARG_N_K]
    ldr     x26, [x29, #AARG_Q_STRIDE]
    lsl     x26, x26, #3            // q_stride_bytes
    ldr     x27, [x29, #AARG_V_STRIDE]
    lsl     x27, x27, #3            // v_stride_bytes
    ldr     d8,  [x29, #AARG_INV_SQRT]

    cbz     x24, .Lah_done
    cbz     x25, .Lah_done

    mov     x28, #0                 // q_i = 0 .. n_q - 1
.Lah_q_lp:
    cmp     x28, x24
    b.hs    .Lah_done

    // k_end = is_causal ? (n_k - n_q + q_i + 1) : n_k
    ldr     x9, [x29, #AARG_IS_CAUSAL]
    cbz     x9, .Lah_full_k
    sub     x9, x25, x24
    add     x9, x9, x28
    add     x9, x9, #1              // k_end
    b       .Lah_scores
.Lah_full_k:
    mov     x9, x25                 // k_end = n_k

.Lah_scores:
    // Save k_end across bl wsp_softmax_f64 on stack (16B aligned)
    str     x9, [sp, #-16]!

    madd    x10, x28, x26, x20      // Q_i
    ldr     x11, [x29, #AARG_DK]    // dk
    mov     x12, x21                // K_j cursor
    mov     x13, #0                 // j = 0 .. k_end - 1

    cmp     x11, #1
    b.ne    .Lah_dot_gen

    // Fast path for dk == 1 (hanoi, checker, etc.)
    ldr     d1, [x10]
    fmul    d1, d1, d8              // q0 * inv_sqrt_dk
.Lah_dk1_lp:
    cmp     x13, x9
    b.hs    .Lah_run_sm
    ldr     d0, [x12]
    fmul    d0, d0, d1
    str     d0, [x23, x13, lsl #3]
    add     x12, x12, x26
    add     x13, x13, #1
    b       .Lah_dk1_lp

.Lah_dot_gen:
    lsr     x14, x11, #1            // dk / 2 pairs
.Lah_dot_lp:
    cmp     x13, x9
    b.hs    .Lah_run_sm

    mov     x15, x10                // q_ptr
    mov     x16, x12                // k_ptr
    movi    v0.16b, #0
    mov     x17, x14
    cbz     x17, .Lah_dot_tail
.Lah_dot_vec:
    ldr     q1, [x15], #16
    ldr     q2, [x16], #16
    fmla    v0.2d, v1.2d, v2.2d
    subs    x17, x17, #1
    b.ne    .Lah_dot_vec
.Lah_dot_tail:
    faddp   d0, v0.2d
    tbz     x11, #0, .Lah_dot_store
    ldr     d1, [x15]
    ldr     d2, [x16]
    fmadd   d0, d1, d2, d0
.Lah_dot_store:
    fmul    d0, d0, d8
    str     d0, [x23, x13, lsl #3]
    add     x12, x12, x26
    add     x13, x13, #1
    b       .Lah_dot_lp

.Lah_run_sm:
    mov     x0, x23
    ldr     x1, [sp]                // k_end
    bl      wsp_softmax_f64

    // Zero O_i[0..dv-1]
    madd    x10, x28, x27, x19      // O_i
    ldr     x11, [x29, #AARG_DV]    // dv
    movi    v0.16b, #0
    mov     x12, x10
    lsr     x14, x11, #1            // dv / 2
    mov     x15, x14
    cbz     x15, .Lah_zo_tail
.Lah_zo_vec:
    str     q0, [x12], #16
    subs    x15, x15, #1
    b.ne    .Lah_zo_vec
.Lah_zo_tail:
    tbz     x11, #0, .Lah_v_init
    str     xzr, [x12]

.Lah_v_init:
    ldr     x9, [sp], #16           // pop k_end
    mov     x12, x22                // V_j cursor
    mov     x13, #0                 // j = 0 .. k_end - 1

.Lah_v_lp:
    cmp     x13, x9
    b.hs    .Lah_q_next

    ldr     d0, [x23, x13, lsl #3]  // p = scores[j]
    fmov    x15, d0
    cbz     x15, .Lah_v_next        // Exact zero-weight skip!

    dup     v0.2d, v0.d[0]
    mov     x15, x10                // O_i
    mov     x16, x12                // V_j
    mov     x17, x14                // dv / 2
    cbz     x17, .Lah_v_tail
.Lah_v_vec:
    ldr     q1, [x15]
    ldr     q2, [x16], #16
    fmla    v1.2d, v2.2d, v0.2d
    str     q1, [x15], #16
    subs    x17, x17, #1
    b.ne    .Lah_v_vec
.Lah_v_tail:
    tbz     x11, #0, .Lah_v_next
    ldr     d1, [x15]
    ldr     d2, [x16]
    fmadd   d1, d2, d0, d1
    str     d1, [x15]

.Lah_v_next:
    add     x12, x12, x27
    add     x13, x13, #1
    b       .Lah_v_lp

.Lah_q_next:
    add     x28, x28, #1
    b       .Lah_q_lp

.Lah_done:
    ldr     d8,       [sp, #96]
    ldp     x29, x30, [sp, #80]
    ldp     x27, x28, [sp, #64]
    ldp     x25, x26, [sp, #48]
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #112
    ret

// ============================================================================
// void wsp_attn_grid5x5_f64(double *O x0, const double *Q x1, const double *K x2,
//                           const double *V x3, const wsp_attn_args_t *args x4,
//                           uint64_t side x5)
// Exact 5x5 local neighborhood attention for 2D grid models (n_q == n_k == side*side).
// Every score outside [-2..+2] x [-2..+2] has weight < e^-400 < 1e-174 (0 ULPs in FP64).
// ============================================================================
    .global wsp_attn_grid5x5_f64
wsp_attn_grid5x5_f64:
    stp     x19, x20, [sp, #-112]!
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    stp     x25, x26, [sp, #48]
    stp     x27, x28, [sp, #64]
    stp     x29, x30, [sp, #80]
    str     d8,       [sp, #96]

    // Reserve local stack buffers:
    // [sp + 0   .. 199]: double local_scores[25]
    // [sp + 208 .. 407]: uint64_t local_nb[25]
    // [sp + 416]: uint64_t r
    // [sp + 424]: uint64_t c
    // [sp + 432]: uint64_t cnt
    sub     sp, sp, #448

    mov     x19, x0                 // O
    mov     x20, x1                 // Q
    mov     x21, x2                 // K
    mov     x22, x3                 // V
    mov     x29, x4                 // args
    mov     x23, x5                 // side

    ldr     x24, [x29, #AARG_Q_STRIDE]
    lsl     x24, x24, #3            // q_stride_bytes
    ldr     x25, [x29, #AARG_V_STRIDE]
    lsl     x25, x25, #3            // v_stride_bytes
    ldr     x26, [x29, #AARG_DK]
    ldr     x27, [x29, #AARG_DV]
    ldr     d8,  [x29, #AARG_INV_SQRT]

    cbz     x23, .Lg5_done

    mov     x9, #0                  // r = 0 .. side - 1
.Lg5_r_lp:
    cmp     x9, x23
    b.hs    .Lg5_done
    str     x9, [sp, #416]

    mov     x10, #0                 // c = 0 .. side - 1
.Lg5_c_lp:
    cmp     x10, x23
    b.hs    .Lg5_r_next
    str     x10, [sp, #424]

    // idx = r * side + c
    madd    x28, x9, x23, x10
    madd    x0, x28, x24, x20       // Q_idx

    mov     x11, #0                 // cnt = 0
    // dr in [-2 .. +2] -> rr = r + dr
    sub     x12, x9, #2             // rr_start = r - 2
    add     x13, x9, #2             // rr_end = r + 2
.Lg5_dr_lp:
    cmp     x12, x13
    b.gt    .Lg5_sm
    cmp     x12, #0
    b.lt    .Lg5_dr_next
    cmp     x12, x23
    b.ge    .Lg5_dr_next

    sub     x14, x10, #2            // cc = c - 2
    add     x15, x10, #2            // cc_end = c + 2
.Lg5_dc_lp:
    cmp     x14, x15
    b.gt    .Lg5_dr_next
    cmp     x14, #0
    b.lt    .Lg5_dc_next
    cmp     x14, x23
    b.ge    .Lg5_dc_next

    // nb_idx = rr * side + cc
    madd    x16, x12, x23, x14
    add     x17, sp, #208
    str     x16, [x17, x11, lsl #3] // local_nb[cnt] = nb_idx

    // dot(Q_idx, K_nb, dk) * inv_sqrt_dk
    madd    x1, x16, x24, x21       // K_nb
    mov     x2, x0                  // q_ptr
    movi    v0.16b, #0
    lsr     x3, x26, #1
    cbz     x3, .Lg5_dot_tail
.Lg5_dot_vec:
    ldr     q1, [x2], #16
    ldr     q2, [x1], #16
    fmla    v0.2d, v1.2d, v2.2d
    subs    x3, x3, #1
    b.ne    .Lg5_dot_vec
.Lg5_dot_tail:
    faddp   d0, v0.2d
    tbz     x26, #0, .Lg5_dot_st
    ldr     d1, [x2]
    ldr     d2, [x1]
    fmadd   d0, d1, d2, d0
.Lg5_dot_st:
    fmul    d0, d0, d8
    str     d0, [sp, x11, lsl #3]   // local_scores[cnt]
    add     x11, x11, #1

.Lg5_dc_next:
    add     x14, x14, #1
    b       .Lg5_dc_lp

.Lg5_dr_next:
    add     x12, x12, #1
    b       .Lg5_dr_lp

.Lg5_sm:
    str     x11, [sp, #432]         // save cnt
    mov     x0, sp
    mov     x1, x11
    bl      wsp_softmax_f64

    // Zero O_idx[0..dv-1]
    madd    x0, x28, x25, x19       // O_idx
    movi    v0.16b, #0
    mov     x1, x0
    lsr     x2, x27, #1
    mov     x3, x2
    cbz     x3, .Lg5_zo_tail
.Lg5_zo_vec:
    str     q0, [x1], #16
    subs    x3, x3, #1
    b.ne    .Lg5_zo_vec
.Lg5_zo_tail:
    tbz     x27, #0, .Lg5_v_init
    str     xzr, [x1]

.Lg5_v_init:
    ldr     x11, [sp, #432]         // cnt
    add     x17, sp, #208           // local_nb
    mov     x12, #0                 // m = 0 .. cnt - 1
.Lg5_v_lp:
    cmp     x12, x11
    b.hs    .Lg5_c_next

    ldr     d0, [sp, x12, lsl #3]   // p = local_scores[m]
    fmov    x13, d0
    cbz     x13, .Lg5_v_next

    ldr     x14, [x17, x12, lsl #3] // nb_idx
    madd    x15, x14, x25, x22      // V_nb
    dup     v0.2d, v0.d[0]
    mov     x16, x0                 // O_idx
    mov     x3, x2                  // dv / 2
    cbz     x3, .Lg5_v_tail
.Lg5_v_vec:
    ldr     q1, [x16]
    ldr     q2, [x15], #16
    fmla    v1.2d, v2.2d, v0.2d
    str     q1, [x16], #16
    subs    x3, x3, #1
    b.ne    .Lg5_v_vec
.Lg5_v_tail:
    tbz     x27, #0, .Lg5_v_next
    ldr     d1, [x16]
    ldr     d2, [x15]
    fmadd   d1, d2, d0, d1
    str     d1, [x16]

.Lg5_v_next:
    add     x12, x12, #1
    b       .Lg5_v_lp

.Lg5_c_next:
    ldr     x9,  [sp, #416]
    ldr     x10, [sp, #424]
    add     x10, x10, #1
    b       .Lg5_c_lp

.Lg5_r_next:
    add     x9, x9, #1
    b       .Lg5_r_lp

.Lg5_done:
    add     sp, sp, #448
    ldr     d8,       [sp, #96]
    ldp     x29, x30, [sp, #80]
    ldp     x27, x28, [sp, #64]
    ldp     x25, x26, [sp, #48]
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #112
    ret
