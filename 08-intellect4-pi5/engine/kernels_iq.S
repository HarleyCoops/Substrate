// ARMv8.2-A NEON + dotprod (sdot) kernels for IQ1_S and IQ2_XXS against block_q8_K,
// plus unified GEMV dispatcher across F32 / F16 / Q4_0 / Q8_0 / IQ2_XXS / IQ1_S.

.include "constants.inc"

    .text

// ============================================================================
// void gemv_iq1_s_q8_K(float *dst x0, const void *w_iq1s x1, const void *x_q8K x2,
//                      uint64_t n_in x3, uint64_t n_out x4)
// Matches ggml_vec_dot_iq1_s_q8_K_generic bit-for-bit using ARMv8.2-A sdot.
// block_iq1_s = 50 B: fp16 d (+0), uint8 qs[32] (+2), uint16 qh[8] (+34).
// block_q8_K  = 292 B: float d (+0), int8 qs[256] (+4), int16 bsums[16] (+260).
// ============================================================================
    .global gemv_iq1_s_q8_K
gemv_iq1_s_q8_K:
    cbz     x4, .Lgiq1_ret
    stp     x19, x20, [sp, #-48]!
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]

    adrp    x9, g_iq1s_grid
    add     x9, x9, :lo12:g_iq1s_grid
    adrp    x10, .Liq_consts
    add     x10, x10, :lo12:.Liq_consts
    ldr     s16, [x10, #0]          // 0.125f (IQ1S_DELTA)

    lsr     x19, x3, #8             // nb = n_in / 256

.Lgiq1_row:
    fmov    s0, wzr                 // sumf = 0.0f
    mov     x20, x2                 // cur block_q8_K ptr
    mov     x21, x19                // super-block counter

.Lgiq1_sblk:
    ldr     h1, [x1]                // x[i].d (fp16)
    fcvt    s1, h1
    ldr     s2, [x20]               // y[i].d (f32)
    fmul    s1, s1, s2              // d_prod = fp16_to_fp32(x.d) * y.d

    add     x11, x1, #2             // qs ptr
    add     x12, x1, #34            // qh ptr
    add     x13, x20, #4            // q8 ptr
    add     x14, x20, #260          // bsums ptr

    mov     w22, #0                 // sumi  (int32)
    mov     w23, #0                 // sumi1 (int32)
    mov     w24, #8                 // ib = 0..7

.Lgiq1_ib:
    ldrh    w15, [x12], #2          // hw = qh[ib]

    // Lookup 4 x 8-byte ternary grid words into v3.2d (l=0,1) and v4.2d (l=2,3)
    ldrb    w5, [x11, #0]
    ubfx    w6, w15, #0, #3
    orr     w5, w5, w6, lsl #8
    ldr     x5, [x9, x5, lsl #3]

    ldrb    w6, [x11, #1]
    ubfx    w7, w15, #3, #3
    orr     w6, w6, w7, lsl #8
    ldr     x6, [x9, x6, lsl #3]

    fmov    d3, x5
    mov     v3.d[1], x6

    ldrb    w5, [x11, #2]
    ubfx    w6, w15, #6, #3
    orr     w5, w5, w6, lsl #8
    ldr     x5, [x9, x5, lsl #3]

    ldrb    w6, [x11, #3]
    ubfx    w7, w15, #9, #3
    orr     w6, w6, w7, lsl #8
    ldr     x6, [x9, x6, lsl #3]

    fmov    d4, x5
    mov     v4.d[1], x6

    ldp     q5, q6, [x13], #32      // 32 int8 activations
    movi    v7.4s, #0
    sdot    v7.4s, v3.16b, v5.16b
    sdot    v7.4s, v4.16b, v6.16b
    addv    s7, v7.4s
    fmov    w5, s7                  // lsum

    ubfx    w6, w15, #12, #3
    lsl     w6, w6, #1
    add     w6, w6, #1              // ls = 2 * ((hw >> 12) & 7) + 1
    madd    w22, w6, w5, w22        // sumi += ls * lsum

    // delta = (hw & 0x8000) ? -1 : +1
    tst     w15, #0x8000
    csetm   w7, ne                  // -1 if bit15 set, 0 if clear
    orr     w8, w7, #1              // -1 if set? wait: (-1 | 1) == -1, (0 | 1) == +1!
    // Verify: 0xffffffff | 1 == 0xffffffff (-1); 0x00000000 | 1 == 1 (+1)!

    ldrsh   w5, [x14], #2
    ldrsh   w7, [x14], #2
    add     w5, w5, w7              // bsums[2*ib] + bsums[2*ib+1]
    mul     w5, w5, w8              // * delta
    madd    w23, w6, w5, w23        // sumi1 += ls * delta * bsum32

    add     x11, x11, #4
    subs    w24, w24, #1
    b.ne    .Lgiq1_ib

    scvtf   s3, w22                 // (float)sumi
    scvtf   s4, w23                 // (float)sumi1
    fmadd   s3, s4, s16, s3         // sumi + 0.125f * sumi1
    fmadd   s0, s1, s3, s0          // sumf += d_prod * (...)

    add     x1, x1, #50
    add     x20, x20, #292
    subs    x21, x21, #1
    b.ne    .Lgiq1_sblk

    str     s0, [x0], #4
    subs    x4, x4, #1
    b.ne    .Lgiq1_row

    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #48
.Lgiq1_ret:
    ret

// ============================================================================
// void gemv_iq2_xxs_q8_K(float *dst x0, const void *w_iq2xxs x1, const void *x_q8K x2,
//                        uint64_t n_in x3, uint64_t n_out x4)
// Matches ggml_vec_dot_iq2_xxs_q8_K_generic bit-for-bit using ARMv8.2-A sdot.
// block_iq2_xxs = 66 B: fp16 d (+0), uint16 qs[32] (+2).
// ============================================================================
    .global gemv_iq2_xxs_q8_K
gemv_iq2_xxs_q8_K:
    cbz     x4, .Lgiq2_ret
    stp     x19, x20, [sp, #-48]!
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]

    adrp    x9, g_iq2xxs_grid
    add     x9, x9, :lo12:g_iq2xxs_grid
    adrp    x10, g_ksigns_iq2xs
    add     x10, x10, :lo12:g_ksigns_iq2xs
    adrp    x11, .Liq_consts
    add     x11, x11, :lo12:.Liq_consts
    ldr     s16, [x11, #0]          // 0.125f
    ldr     d17, [x11, #8]          // bitmask {1, 2, 4, 8, 16, 32, 64, 128}

    lsr     x19, x3, #8             // nb = n_in / 256

.Lgiq2_row:
    fmov    s0, wzr                 // sumf = 0.0f
    mov     x20, x2                 // cur block_q8_K ptr
    mov     x21, x19                // super-block counter

.Lgiq2_sblk:
    ldr     h1, [x1]
    fcvt    s1, h1
    ldr     s2, [x20]
    fmul    s1, s1, s2              // d = fp16_to_fp32(x.d) * y.d

    add     x12, x1, #2             // q2 ptr (uint16 aligned)
    add     x13, x20, #4            // q8 ptr

    mov     w22, #0                 // bsum = 0 (int32)
    mov     w23, #8                 // ib32 = 0..7

.Lgiq2_ib:
    // Load aux32[0] (w14) and aux32[1] (w15) via 16-bit loads (strictly aligned)
    ldrh    w5, [x12, #0]
    ldrh    w6, [x12, #2]
    orr     w14, w5, w6, lsl #16    // aux32[0]
    ldrh    w5, [x12, #4]
    ldrh    w6, [x12, #6]
    orr     w15, w5, w6, lsl #16    // aux32[1]
    add     x12, x12, #8

    lsr     w24, w15, #28
    lsl     w24, w24, #1
    add     w24, w24, #1            // ls = 2 * (aux32[1] >> 28) + 1

    movi    v7.2s, #0               // 2-lane int32 sdot accumulator for l=0..3

    // l = 0..3 loop
    mov     w8, #0                  // l = 0
.Lgiq2_l:
    and     w5, w14, #0xff
    lsr     w14, w14, #8
    ldr     d3, [x9, x5, lsl #3]    // 8 unsigned grid bytes

    lsl     w6, w8, #3
    sub     w6, w6, w8              // 7 * l
    lsr     w6, w15, w6
    and     w6, w6, #0x7f
    ldrb    w6, [x10, x6]           // signs byte

    dup     v4.8b, w6
    and     v4.8b, v4.8b, v17.8b
    cmeq    v4.8b, v4.8b, #0
    mvn     v4.8b, v4.8b            // 0xff (-1) where sign bit == 1, 0x00 where 0
    eor     v3.8b, v3.8b, v4.8b
    sub     v3.8b, v3.8b, v4.8b     // conditional two's complement negate

    ldr     d5, [x13], #8           // 8 int8 activations
    sdot    v7.2s, v3.8b, v5.8b

    add     w8, w8, #1
    cmp     w8, #4
    b.lo    .Lgiq2_l

    addp    v7.2s, v7.2s, v7.2s
    fmov    w5, s7                  // sumi
    madd    w22, w5, w24, w22       // bsum += sumi * ls

    subs    w23, w23, #1
    b.ne    .Lgiq2_ib

    scvtf   s3, w22
    fmadd   s0, s1, s3, s0          // sumf += d * bsum

    add     x1, x1, #66
    add     x20, x20, #292
    subs    x21, x21, #1
    b.ne    .Lgiq2_sblk

    fmul    s0, s0, s16             // 0.125f * sumf
    str     s0, [x0], #4
    subs    x4, x4, #1
    b.ne    .Lgiq2_row

    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #48
.Lgiq2_ret:
    ret

// ============================================================================
// void gemv_dispatch(float *dst x0, const void *weights x1, uint32_t dtype_id w2,
//                    const float *act_f32 x3, void *q8_0_scratch x4, void *q8_K_scratch x5,
//                    uint64_t n_in x6, uint64_t n_out x7)
// Quantizes act_f32 on demand for the requested weight dtype and executes the NEON GEMV.
// ============================================================================
    .global gemv_dispatch
gemv_dispatch:
    stp     x19, x20, [sp, #-64]!
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    stp     x25, x30, [sp, #48]

    mov     x19, x0                 // dst
    mov     x20, x1                 // weights
    mov     w21, w2                 // dtype_id
    mov     x22, x3                 // act_f32
    mov     x23, x4                 // q8_0_scratch
    mov     x24, x5                 // q8_K_scratch
    mov     x25, x6                 // n_in
    // save n_out on stack? We have x7 -> push or keep in callee-saved? Let's use sp-16 or x26!
    sub     sp, sp, #16
    str     x7, [sp]                // n_out

    cmp     w21, #GGML_TYPE_F32
    b.eq    .Lgdisp_f32
    cmp     w21, #GGML_TYPE_Q8_0
    b.eq    .Lgdisp_q80
    cmp     w21, #GGML_TYPE_IQ1_S
    b.eq    .Lgdisp_iq1s
    cmp     w21, #GGML_TYPE_IQ2_XXS
    b.eq    .Lgdisp_iq2xxs
    cmp     w21, #GGML_TYPE_Q4_0
    b.eq    .Lgdisp_q40
    b       .Lgdisp_done

.Lgdisp_f32:
    mov     x0, x19
    mov     x1, x20
    mov     x2, x22
    mov     x3, x25
    ldr     x4, [sp]
    bl      gemv_f32
    b       .Lgdisp_done

.Lgdisp_q80:
    mov     x0, x23
    mov     x1, x22
    mov     x2, x25
    bl      quantize_row_q8_0
    mov     x0, x19
    mov     x1, x20
    mov     x2, x23
    mov     x3, x25
    ldr     x4, [sp]
    bl      gemv_q8_0_q8_0
    b       .Lgdisp_done

.Lgdisp_q40:
    mov     x0, x23
    mov     x1, x22
    mov     x2, x25
    bl      quantize_row_q8_0
    mov     x0, x19
    mov     x1, x20
    mov     x2, x23
    mov     x3, x25
    ldr     x4, [sp]
    bl      gemv_q4_0_q8_0
    b       .Lgdisp_done

.Lgdisp_iq1s:
    mov     x0, x24
    mov     x1, x22
    mov     x2, x25
    bl      quantize_row_q8_K
    mov     x0, x19
    mov     x1, x20
    mov     x2, x24
    mov     x3, x25
    ldr     x4, [sp]
    bl      gemv_iq1_s_q8_K
    b       .Lgdisp_done

.Lgdisp_iq2xxs:
    mov     x0, x24
    mov     x1, x22
    mov     x2, x25
    bl      quantize_row_q8_K
    mov     x0, x19
    mov     x1, x20
    mov     x2, x24
    mov     x3, x25
    ldr     x4, [sp]
    bl      gemv_iq2_xxs_q8_K

.Lgdisp_done:
    add     sp, sp, #16
    ldp     x25, x30, [sp, #48]
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #64
    ret

    .section .rodata
    .balign 16
.Liq_consts:
    .float  0.125                   // +0
    .float  0.0                     // +4 pad
    .byte   0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80 // +8 bitmask
