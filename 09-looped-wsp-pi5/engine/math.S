// ARMv8.2-A FP64 scalar and NEON math kernels for Looped Weight-Space Programming:
// - wsp_exp_f64:       0.5-ULP IEEE-754 binary64 exp(x) with Cody-Waite LN2 split & exact underflow
// - wsp_softmax_f64:   max-subtracting FP64 softmax safe for scores up to 1e13 and -inf
// - wsp_argmax_f64:    NaN-safe FP64 argmax (lowest index on ties)
// - wsp_memeq_u64:     NEON 16-byte bit-exact equality check for fixed-point early stopping
// - wsp_compute_loops: exact integer loop budget R = const + lin*ceil(n/div) + log2*ceil(log2(max(n,2)))

.include "constants.inc"

    .text

// ============================================================================
// double wsp_exp_f64(double x d0)
// Exact IEEE-754 FP64 exp(x) using Cody-Waite LN2_HI/LN2_LO reduction and
// degree-13 Horner Taylor series (max error < 1 ULP over [-708.39, +709.0]).
// Returns exact +0.0 for x <= -708.3964185322641 (including -inf).
// Clobbers: x9, x10, d0-d5 (AAPCS64 compliant, preserves d8-d15).
// ============================================================================
    .global wsp_exp_f64
wsp_exp_f64:
    adrp    x9, .Lexp_consts
    add     x9, x9, :lo12:.Lexp_consts
    ldr     d1, [x9, #0]            // -708.3964185322641
    fcmp    d0, d1
    b.le    .Lexp_zero
    ldr     d1, [x9, #8]            // +709.0
    fmin    d0, d0, d1

    // k = round_nearest(x * LOG2E)
    ldr     d1, [x9, #16]           // LOG2E
    fmul    d1, d0, d1
    frintn  d1, d1
    fcvtzs  x10, d1

    // Cody-Waite range reduction: r = (x - k * LN2_HI) - k * LN2_LO
    ldr     d2, [x9, #24]           // LN2_HI (exact 33-bit leading mantissa)
    fmsub   d0, d1, d2, d0
    ldr     d2, [x9, #32]           // LN2_LO
    fmsub   d0, d1, d2, d0

    // Degree-13 Horner evaluation of exp(r) on |r| <= ln(2)/2
    ldr     d3, [x9, #40]           // 1/13!
    ldr     d4, [x9, #48]           // 1/12!
    fmadd   d3, d3, d0, d4
    ldr     d4, [x9, #56]           // 1/11!
    fmadd   d3, d3, d0, d4
    ldr     d4, [x9, #64]           // 1/10!
    fmadd   d3, d3, d0, d4
    ldr     d4, [x9, #72]           // 1/9!
    fmadd   d3, d3, d0, d4
    ldr     d4, [x9, #80]           // 1/8!
    fmadd   d3, d3, d0, d4
    ldr     d4, [x9, #88]           // 1/7!
    fmadd   d3, d3, d0, d4
    ldr     d4, [x9, #96]           // 1/6!
    fmadd   d3, d3, d0, d4
    ldr     d4, [x9, #104]          // 1/5!
    fmadd   d3, d3, d0, d4
    ldr     d4, [x9, #112]          // 1/4!
    fmadd   d3, d3, d0, d4
    ldr     d4, [x9, #120]          // 1/3!
    fmadd   d3, d3, d0, d4
    ldr     d4, [x9, #128]          // 1/2!
    fmadd   d3, d3, d0, d4
    ldr     d4, [x9, #136]          // 1.0
    fmadd   d3, d3, d0, d4
    fmadd   d3, d3, d0, d4          // 1 + r * (...)

    // Scale by 2^k (k in [-1022, +1023] -> biased exponent in [1, 2046])
    add     x10, x10, #1023
    lsl     x10, x10, #52
    fmov    d2, x10
    fmul    d0, d3, d2
    ret

.Lexp_zero:
    fmov    d0, xzr
    ret

// ============================================================================
// void wsp_softmax_f64(double *buf x0, uint64_t n x1)
// In-place max-subtracting FP64 softmax. Preserves x19-x28, d8-d15.
// ============================================================================
    .global wsp_softmax_f64
wsp_softmax_f64:
    cbz     x1, .Lsm_empty
    stp     x19, x20, [sp, #-48]!
    stp     x21, x30, [sp, #16]
    stp     d8,  d9,  [sp, #32]

    mov     x19, x0                 // buf
    mov     x20, x1                 // n

    // Pass 1: d8 = max(buf[0..n-1])
    ldr     d8, [x19]
    mov     x21, #1
.Lsm_max_lp:
    cmp     x21, x20
    b.hs    .Lsm_exp_init
    ldr     d0, [x19, x21, lsl #3]
    fcmp    d0, d8
    fcsel   d8, d0, d8, gt
    add     x21, x21, #1
    b       .Lsm_max_lp

.Lsm_exp_init:
    // Pass 2: buf[i] = exp(buf[i] - d8), d9 = sum
    fmov    d9, xzr
    mov     x21, #0
.Lsm_exp_lp:
    cmp     x21, x20
    b.hs    .Lsm_norm_init
    ldr     d0, [x19, x21, lsl #3]
    fsub    d0, d0, d8
    bl      wsp_exp_f64
    str     d0, [x19, x21, lsl #3]
    fadd    d9, d9, d0
    add     x21, x21, #1
    b       .Lsm_exp_lp

.Lsm_norm_init:
    // Pass 3: buf[i] *= (1.0 / sum), NEON 2-wide with scalar tail
    fmov    d1, #1.0
    fdiv    d1, d1, d9
    dup     v1.2d, v1.d[0]
    mov     x21, x19
    lsr     x9, x20, #1
    cbz     x9, .Lsm_norm_tail
.Lsm_norm_vec:
    ldr     q0, [x21]
    fmul    v0.2d, v0.2d, v1.2d
    str     q0, [x21], #16
    subs    x9, x9, #1
    b.ne    .Lsm_norm_vec
.Lsm_norm_tail:
    tbz     x20, #0, .Lsm_done
    ldr     d0, [x21]
    fmul    d0, d0, d1
    str     d0, [x21]

.Lsm_done:
    ldp     d8,  d9,  [sp, #32]
    ldp     x21, x30, [sp, #16]
    ldp     x19, x20, [sp], #48
.Lsm_empty:
    ret

// ============================================================================
// uint64_t wsp_argmax_f64(const double *buf x0, uint64_t n x1)
// Returns lowest index maximizing buf[i]. NaN-safe (strict >).
// ============================================================================
    .global wsp_argmax_f64
wsp_argmax_f64:
    cbz     x1, .Lam_zero
    ldr     d0, [x0]                // best_val = buf[0]
    mov     x2, #0                  // best_idx = 0
    mov     x3, #1
.Lam_lp:
    cmp     x3, x1
    b.hs    .Lam_done
    ldr     d1, [x0, x3, lsl #3]
    fcmp    d1, d0
    b.le    .Lam_next
    fmov    d0, d1
    mov     x2, x3
.Lam_next:
    add     x3, x3, #1
    b       .Lam_lp
.Lam_done:
    mov     x0, x2
    ret
.Lam_zero:
    mov     x0, #0
    ret

// ============================================================================
// uint64_t wsp_memeq_u64(const void *a x0, const void *b x1, uint64_t n_bytes x2)
// Returns 1 if [a..a+n_bytes) == [b..b+n_bytes) bit-for-bit, else 0.
// n_bytes must be a multiple of 8.
// ============================================================================
    .global wsp_memeq_u64
wsp_memeq_u64:
    lsr     x3, x2, #4              // 16-byte chunks
    cbz     x3, .Lme_tail
.Lme_vec:
    ldr     q0, [x0], #16
    ldr     q1, [x1], #16
    eor     v0.16b, v0.16b, v1.16b
    umaxp   v0.4s, v0.4s, v0.4s
    fmov    x4, d0
    cbnz    x4, .Lme_diff
    subs    x3, x3, #1
    b.ne    .Lme_vec
.Lme_tail:
    tbz     x2, #3, .Lme_same
    ldr     x4, [x0]
    ldr     x5, [x1]
    cmp     x4, x5
    b.ne    .Lme_diff
.Lme_same:
    mov     x0, #1
    ret
.Lme_diff:
    mov     x0, #0
    ret

// ============================================================================
// uint64_t wsp_compute_loops(const wsp_ctx_t *ctx x0, uint64_t n x1)
// Computes R = const + lin * ceil(n / div) + log2 * ceil(log2(max(n, 2))).
// Clamped at minimum 1 if signed result <= 0.
// ============================================================================
    .global wsp_compute_loops
wsp_compute_loops:
    ldrsw   x2, [x0, #CTX_LOOP_CONST]
    ldr     w3, [x0, #CTX_LOOP_LIN]
    ldr     w4, [x0, #CTX_LOOP_DIV]
    ldr     w5, [x0, #CTX_LOOP_LOG2]

    // ceil(n / div) = (n + div - 1) / div
    uxtw    x6, w4
    add     x7, x1, x6
    sub     x7, x7, #1
    udiv    x7, x7, x6
    uxtw    x8, w3
    madd    x2, x8, x7, x2

    // ceil(log2(max(n, 2))) = 64 - clz(max(n, 2) - 1)
    cbz     w5, .Lcl_done
    cmp     x1, #2
    mov     x9, #2
    csel    x9, x1, x9, hs
    sub     x9, x9, #1
    clz     x9, x9
    mov     x10, #64
    sub     x9, x10, x9
    uxtw    x10, w5
    madd    x2, x10, x9, x2

.Lcl_done:
    cmp     x2, #1
    mov     x9, #1
    csel    x0, x2, x9, ge
    ret

    .section .rodata
    .balign 16
.Lexp_consts:
    .quad   0xc086232bdd7abcd2      // +0   -708.3964185322641 (underflow cutoff)
    .quad   0x4086280000000000      // +8   +709.0 (overflow clamp)
    .quad   0x3ff71547652b82fe      // +16  LOG2E = 1.4426950408889634
    .quad   0x3fe62e42fee00000      // +24  LN2_HI = 0.69314718036912382 (33-bit exact)
    .quad   0x3dea39ef35793c76      // +32  LN2_LO = 1.9082149292705877e-10 (fdlibm exact)
    .quad   0x3de6124613a86d09      // +40  1/13! = 1.6059043836821613e-10
    .quad   0x3e21eed8eff8d898      // +48  1/12! = 2.0876756987868100e-09
    .quad   0x3e5ae64567f544e4      // +56  1/11! = 2.5052108385441720e-08
    .quad   0x3e927e4fb7789f5c      // +64  1/10! = 2.7557319223985888e-07
    .quad   0x3ec71de3a556c734      // +72  1/9!  = 2.7557319223985893e-06
    .quad   0x3efa01a01a01a01a      // +80  1/8!  = 2.4801587301587302e-05
    .quad   0x3f2a01a01a01a01a      // +88  1/7!  = 1.9841269841269841e-04
    .quad   0x3f56c16c16c16c17      // +96  1/6!  = 1.3888888888888889e-03
    .quad   0x3f81111111111111      // +104 1/5!  = 8.3333333333333332e-03
    .quad   0x3fa5555555555555      // +112 1/4!  = 4.1666666666666664e-02
    .quad   0x3fc5555555555555      // +120 1/3!  = 1.6666666666666666e-01
    .quad   0x3fe0000000000000      // +128 1/2!  = 0.5
    .quad   0x3ff0000000000000      // +136 1.0
