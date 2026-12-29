// SUBPATCH1 v1 (.subp) weight-patch validator, zero-copy mmap loader, hot-swap manager,
// and ARMv8.2-A FP32 NEON low-rank residual & router-bias overlay kernels.

.include "constants.inc"

    .text

// ============================================================================
// void patch_apply_lowrank_f32(
//     float *y_inout x0,      // [d_out]
//     const float *h_in x1,   // [d_in]
//     const float *v_mat x2,  // [rank, d_in] row-major FP32
//     const float *u_mat x3,  // [rank, d_out] row-major FP32
//     uint32_t rank w4,
//     uint32_t d_in w5,
//     uint32_t d_out w6,
//     float alpha s0
// )
// Computes y_inout += alpha * sum_{k=0..rank-1} <V[k], h_in> * U[k].
// Exact 0-ULP no-op when rank == 0, d_in == 0, d_out == 0, or alpha == 0.0f.
// Uses only caller-saved registers x9..x15 and v0..v6.
// ============================================================================
    .global patch_apply_lowrank_f32
patch_apply_lowrank_f32:
    cbz     w4, .Lpal_ret
    cbz     w5, .Lpal_ret
    cbz     w6, .Lpal_ret
    fcmp    s0, #0.0
    b.eq    .Lpal_ret

    mov     x9, x2                  // cur V row ptr
    mov     x10, x3                 // cur U row ptr
    mov     w11, w4                 // remaining rank rows

.Lpal_rank_lp:
    mov     x12, x1                 // h_in cursor
    mov     w13, w5                 // remaining d_in
    movi    v2.4s, #0               // 4-lane dot accumulator

.Lpal_dot4:
    cmp     w13, #4
    b.lo    .Lpal_dot_red
    ldr     q3, [x9], #16
    ldr     q4, [x12], #16
    fmla    v2.4s, v3.4s, v4.4s
    sub     w13, w13, #4
    b       .Lpal_dot4

.Lpal_dot_red:
    faddp   v2.4s, v2.4s, v2.4s
    faddp   s2, v2.2s

.Lpal_dot1:
    cbz     w13, .Lpal_axpy_init
    ldr     s3, [x9], #4
    ldr     s4, [x12], #4
    fmadd   s2, s3, s4, s2
    sub     w13, w13, #1
    b       .Lpal_dot1

.Lpal_axpy_init:
    fmul    s2, s2, s0              // coeff = alpha * dot
    dup     v2.4s, v2.s[0]
    mov     x12, x0                 // y_inout cursor
    mov     w13, w6                 // remaining d_out

.Lpal_axpy4:
    cmp     w13, #4
    b.lo    .Lpal_axpy1
    ldr     q3, [x12]
    ldr     q4, [x10], #16
    fmla    v3.4s, v4.4s, v2.4s
    str     q3, [x12], #16
    sub     w13, w13, #4
    b       .Lpal_axpy4

.Lpal_axpy1:
    cbz     w13, .Lpal_next_rank
    ldr     s3, [x12]
    ldr     s4, [x10], #4
    fmadd   s3, s4, s2, s3
    str     s3, [x12], #4
    sub     w13, w13, #1
    b       .Lpal_axpy1

.Lpal_next_rank:
    sub     w11, w11, #1
    cbnz    w11, .Lpal_rank_lp

.Lpal_ret:
    ret

// ============================================================================
// int64_t patch_check_header(const void *hdr x0, uint64_t actual_size x1,
//                            const void *ctx_or_null x2)
// Validates 128-byte SUBPATCH1 header, 64-byte alignment, overflow-safe section
// bounds, optional architecture dimensions, and optional store_manifest_sha256.
// ============================================================================
    .global patch_check_header
patch_check_header:
    cmp     x1, #SUBP_HDR_SIZEOF
    b.lo    .Lpch_e1
    tst     x1, #0x3f               // file_size must be 64-byte aligned
    b.ne    .Lpch_e2

    // Magic "SUBP1\0\0\0" == 0x0000003150425553 little-endian
    ldr     x3, [x0, #SUBP_HDR_MAGIC]
    movz    x4, #0x5553, lsl #0
    movk    x4, #0x5042, lsl #16
    movk    x4, #0x0031, lsl #32
    cmp     x3, x4
    b.ne    .Lpch_e3

    ldr     w3, [x0, #SUBP_HDR_VERSION]
    cmp     w3, #SUBP_VERSION
    b.ne    .Lpch_e4

    ldr     w3, [x0, #SUBP_HDR_ENDIAN]
    movz    w4, #0x0304
    movk    w4, #0x0102, lsl #16
    cmp     w3, w4
    b.ne    .Lpch_e5

    ldr     x3, [x0, #SUBP_HDR_FILE_SIZE]
    cmp     x3, x1
    b.ne    .Lpch_e6

    ldr     w4, [x0, #SUBP_HDR_N_RECORDS]
    cmp     w4, #MAX_PATCH_RECORDS
    b.hi    .Lpch_e7

    ldr     x5, [x0, #SUBP_HDR_RECORDS_OFF]
    cmp     x5, #SUBP_HDR_SIZEOF
    b.ne    .Lpch_e8

    ldr     x6, [x0, #SUBP_HDR_PAYLOAD_OFF]
    tst     x6, #0x3f
    b.ne    .Lpch_e9
    cmp     x6, x1
    b.hi    .Lpch_e9

    // records_off + n_records * 64 <= payload_off
    uxtw    x7, w4
    lsl     x7, x7, #6
    adds    x7, x5, x7
    b.cs    .Lpch_e10
    cmp     x7, x6
    b.hi    .Lpch_e10

    // Optional metadata range check
    ldr     x8, [x0, #SUBP_HDR_META_OFF]
    ldr     x9, [x0, #SUBP_HDR_META_LEN]
    cbz     x9, .Lpch_ctx_chk
    tst     x8, #0x3f
    b.ne    .Lpch_e11
    cmp     x8, x6
    b.lo    .Lpch_e11
    adds    x10, x8, x9
    b.cs    .Lpch_e11
    cmp     x10, x1
    b.hi    .Lpch_e11

.Lpch_ctx_chk:
    cbz     x2, .Lpch_ok

    // Check architecture dimensions if non-zero in patch header
    ldr     w3, [x0, #SUBP_HDR_N_LAYERS]
    cbz     w3, .Lpch_chk_embd
    ldr     w4, [x2, #CTX_N_LAYERS]
    cmp     w3, w4
    b.ne    .Lpch_e12
.Lpch_chk_embd:
    ldr     w3, [x0, #SUBP_HDR_N_EMBD]
    cbz     w3, .Lpch_chk_inter
    ldr     w4, [x2, #CTX_N_EMBD]
    cmp     w3, w4
    b.ne    .Lpch_e12
.Lpch_chk_inter:
    ldr     w3, [x0, #SUBP_HDR_MOE_INTER]
    cbz     w3, .Lpch_chk_rexp
    ldr     w4, [x2, #CTX_MOE_INTER]
    cmp     w3, w4
    b.ne    .Lpch_e12
.Lpch_chk_rexp:
    ldr     w3, [x0, #SUBP_HDR_N_ROUTED_EXP]
    cbz     w3, .Lpch_chk_sha
    ldr     w4, [x2, #CTX_N_ROUTED_EXP]
    cmp     w3, w4
    b.ne    .Lpch_e12

.Lpch_chk_sha:
    ldr     w3, [x0, #SUBP_HDR_FLAGS]
    tbz     w3, #0, .Lpch_ok        // SUBP_FLAG_BIND_SHA256
    ldr     x4, [x2, #CTX_RESIDENT_BASE]
    cbz     x4, .Lpch_e13
    add     x4, x4, #ST_HDR_MANIFEST_SHA256
    add     x5, x0, #SUBP_HDR_STORE_SHA256
    ldp     x6, x7, [x4, #0]
    ldp     x8, x9, [x5, #0]
    eor     x6, x6, x8
    eor     x7, x7, x9
    orr     x6, x6, x7
    ldp     x8, x9, [x4, #16]
    ldp     x10, x11, [x5, #16]
    eor     x8, x8, x10
    eor     x9, x9, x11
    orr     x8, x8, x9
    orr     x6, x6, x8
    cbnz    x6, .Lpch_e13

.Lpch_ok:
    mov     x0, #0
    ret

.Lpch_e1:  mov x0, #-1
    ret
.Lpch_e2:  mov x0, #-2
    ret
.Lpch_e3:  mov x0, #-3
    ret
.Lpch_e4:  mov x0, #-4
    ret
.Lpch_e5:  mov x0, #-5
    ret
.Lpch_e6:  mov x0, #-6
    ret
.Lpch_e7:  mov x0, #-7
    ret
.Lpch_e8:  mov x0, #-8
    ret
.Lpch_e9:  mov x0, #-9
    ret
.Lpch_e10: mov x0, #-10
    ret
.Lpch_e11: mov x0, #-11
    ret
.Lpch_e12: mov x0, #-12
    ret
.Lpch_e13: mov x0, #-13
    ret

// ============================================================================
// Internal helper: ensure 64 KiB runtime patch arena is allocated in g_ctx
// Layout inside 65536-byte anonymous mmap:
//   +0     (49152 B): patch_rt_entry_t[1024] (48 B each) -> CTX_PATCH_RT_PTR
//   +49152   (512 B): file_map_t[32] (16 B: base, len)   -> CTX_PATCH_FILES_PTR
//   +49664   (128 B): uint8_t lmask[128]                 -> CTX_PATCH_LMASK_PTR
// ============================================================================
patch_ensure_arena:
    ldr     x1, [x0, #CTX_PATCH_RT_PTR]
    cbnz    x1, .Lpea_ok
    stp     x19, x30, [sp, #-16]!
    mov     x19, x0
    mov     x0, #65536
    bl      sys_mmap_anon
    cmn     x0, #4095
    b.hi    .Lpea_err
    str     x0, [x19, #CTX_PATCH_RT_PTR]
    mov     x1, #49152
    add     x2, x0, x1
    str     x2, [x19, #CTX_PATCH_FILES_PTR]
    add     x2, x2, #512
    str     x2, [x19, #CTX_PATCH_LMASK_PTR]
    mov     x0, #0
    ldp     x19, x30, [sp], #16
    ret
.Lpea_err:
    mov     x0, #-12
    ldp     x19, x30, [sp], #16
    ret
.Lpea_ok:
    mov     x0, #0
    ret

// ============================================================================
// int64_t patch_load_file(void *ctx x0, const char *path x1)
// Validates and mmaps a .subp file, appending all records atomically to g_ctx.
// Returns new total active record count (>= 0) on success, or negative error.
// ============================================================================
    .global patch_load_file
patch_load_file:
    stp     x19, x20, [sp, #-80]!
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    stp     x25, x26, [sp, #48]
    stp     x27, x30, [sp, #64]

    mov     x19, x0                 // ctx
    mov     x20, x1                 // path

    bl      patch_ensure_arena
    cmp     x0, #0
    b.lt    .Lplf_ret

    ldr     w9, [x19, #CTX_PATCH_N_FILES]
    cmp     w9, #MAX_PATCH_FILES
    b.hs    .Lplf_efull

    mov     x0, x20
    bl      sys_open_ro
    cmp     x0, #0
    b.lt    .Lplf_ret
    mov     x21, x0                 // fd

    mov     x0, x21
    bl      sys_fstat_size
    cmp     x0, #0
    b.lt    .Lplf_close_fail
    mov     x22, x0                 // file_size

    mov     x0, x21
    mov     x1, x22
    mov     x2, #0
    bl      sys_mmap_file_ro
    mov     x23, x0                 // mapped base
    mov     x0, x21
    bl      sys_close
    cmn     x23, #4095
    b.hi    .Lplf_mmap_err

    // Validate header + binding
    mov     x0, x23
    mov     x1, x22
    mov     x2, x19
    bl      patch_check_header
    cmp     x0, #0
    b.lt    .Lplf_unmap_fail

    ldr     w24, [x23, #SUBP_HDR_N_RECORDS]
    ldr     w25, [x19, #CTX_PATCH_N_RECS]
    add     w9, w25, w24
    cmp     w9, #MAX_PATCH_RECORDS
    b.hi    .Lplf_unmap_efull

    // First pass: validate every record before mutating g_ctx
    ldr     x26, [x23, #SUBP_HDR_PAYLOAD_OFF]
    add     x27, x23, #SUBP_HDR_SIZEOF
    mov     w9, #0                  // idx = 0..n_records-1
.Lplf_val_lp:
    cmp     w9, w24
    b.hs    .Lplf_commit

    ldr     w10, [x27, #SUBP_REC_SITE]
    ldr     w11, [x27, #SUBP_REC_LAYER]
    ldrsw   x12, [x27, #SUBP_REC_EXPERT]
    ldr     w13, [x27, #SUBP_REC_RANK]
    ldr     w14, [x27, #SUBP_REC_D_IN]
    ldr     w15, [x27, #SUBP_REC_D_OUT]

    ldr     w0, [x19, #CTX_N_LAYERS]
    cmp     w11, w0
    b.hs    .Lplf_unmap_ebad
    cbz     w13, .Lplf_unmap_ebad
    cbz     w14, .Lplf_unmap_ebad

    // Check V payload bounds and alignment
    ldr     x1, [x27, #SUBP_REC_V_OFF]
    ldr     x2, [x27, #SUBP_REC_V_BYTES]
    tst     x1, #0x3f
    b.ne    .Lplf_unmap_ebad
    cmp     x1, x26
    b.lo    .Lplf_unmap_ebad
    adds    x3, x1, x2
    b.cs    .Lplf_unmap_ebad
    cmp     x3, x22
    b.hi    .Lplf_unmap_ebad
    umull   x4, w13, w14
    lsl     x4, x4, #2
    cmp     x2, x4
    b.ne    .Lplf_unmap_ebad

    cmp     w10, #SUBP_SITE_SHARED_DOWN
    b.eq    .Lplf_val_sh
    cmp     w10, #SUBP_SITE_ROUTED_DOWN
    b.eq    .Lplf_val_rt
    cmp     w10, #SUBP_SITE_ROUTER_BIAS
    b.eq    .Lplf_val_rb
    b       .Lplf_unmap_ebad

.Lplf_val_sh:
    cmn     x12, #1                 // expert must be -1
    b.ne    .Lplf_unmap_ebad
    ldr     w0, [x19, #CTX_MOE_INTER]
    ldr     w1, [x19, #CTX_N_SHARED_EXP]
    cmp     w1, #1
    csel    w1, w1, wzr, hi
    cbnz    w1, 1f
    mov     w1, #1
1:  mul     w0, w0, w1
    cmp     w14, w0
    b.ne    .Lplf_unmap_ebad
    ldr     w0, [x19, #CTX_N_EMBD]
    cmp     w15, w0
    b.ne    .Lplf_unmap_ebad
    b       .Lplf_val_u

.Lplf_val_rt:
    cmp     x12, #0
    b.lt    .Lplf_unmap_ebad
    ldr     w0, [x19, #CTX_N_ROUTED_EXP]
    cmp     w12, w0
    b.hs    .Lplf_unmap_ebad
    ldr     w0, [x19, #CTX_MOE_INTER]
    cmp     w14, w0
    b.ne    .Lplf_unmap_ebad
    ldr     w0, [x19, #CTX_N_EMBD]
    cmp     w15, w0
    b.ne    .Lplf_unmap_ebad

.Lplf_val_u:
    ldr     x1, [x27, #SUBP_REC_U_OFF]
    ldr     x2, [x27, #SUBP_REC_U_BYTES]
    tst     x1, #0x3f
    b.ne    .Lplf_unmap_ebad
    cmp     x1, x26
    b.lo    .Lplf_unmap_ebad
    adds    x3, x1, x2
    b.cs    .Lplf_unmap_ebad
    cmp     x3, x22
    b.hi    .Lplf_unmap_ebad
    umull   x4, w13, w15
    lsl     x4, x4, #2
    cmp     x2, x4
    b.ne    .Lplf_unmap_ebad
    b       .Lplf_val_next

.Lplf_val_rb:
    cmn     x12, #1
    b.ne    .Lplf_unmap_ebad
    cmp     w13, #1
    b.ne    .Lplf_unmap_ebad
    cbnz    w15, .Lplf_unmap_ebad
    ldr     w0, [x19, #CTX_N_HASH_LAYERS]
    cmp     w11, w0
    b.lo    .Lplf_unmap_ebad
    ldr     w0, [x19, #CTX_N_ROUTED_EXP]
    cmp     w14, w0
    b.ne    .Lplf_unmap_ebad
    ldr     x1, [x27, #SUBP_REC_U_OFF]
    ldr     x2, [x27, #SUBP_REC_U_BYTES]
    orr     x1, x1, x2
    cbnz    x1, .Lplf_unmap_ebad

.Lplf_val_next:
    add     x27, x27, #SUBP_REC_SIZEOF
    add     w9, w9, #1
    b       .Lplf_val_lp

.Lplf_commit:
    // Record file mmap in CTX_PATCH_FILES_PTR
    ldr     w21, [x19, #CTX_PATCH_N_FILES]
    ldr     x0, [x19, #CTX_PATCH_FILES_PTR]
    add     x0, x0, w21, uxtw #4
    stp     x23, x22, [x0]
    add     w0, w21, #1
    str     w0, [x19, #CTX_PATCH_N_FILES]

    // Append runtime records and set per-layer bitmasks
    ldr     x0, [x19, #CTX_PATCH_RT_PTR]
    mov     x1, #PRT_SIZEOF
    umaddl  x0, w25, w1, x0         // dst = rt_base + n_recs * 48
    ldr     x2, [x19, #CTX_PATCH_LMASK_PTR]
    add     x27, x23, #SUBP_HDR_SIZEOF
    mov     w9, #0
.Lplf_cp_lp:
    cmp     w9, w24
    b.hs    .Lplf_done
    ldr     w10, [x27, #SUBP_REC_SITE]
    ldr     w11, [x27, #SUBP_REC_LAYER]
    ldr     w12, [x27, #SUBP_REC_EXPERT]
    ldr     w13, [x27, #SUBP_REC_RANK]
    ldr     w14, [x27, #SUBP_REC_D_IN]
    ldr     w15, [x27, #SUBP_REC_D_OUT]
    ldr     w3,  [x27, #SUBP_REC_ALPHA]

    str     w10, [x0, #PRT_SITE]
    str     w11, [x0, #PRT_LAYER]
    str     w12, [x0, #PRT_EXPERT]
    str     w13, [x0, #PRT_RANK]
    str     w14, [x0, #PRT_D_IN]
    str     w15, [x0, #PRT_D_OUT]
    str     w3,  [x0, #PRT_ALPHA]
    str     w21, [x0, #PRT_FILE_IDX]

    ldr     x4, [x27, #SUBP_REC_V_OFF]
    add     x4, x23, x4
    str     x4, [x0, #PRT_V_PTR]

    ldr     x5, [x27, #SUBP_REC_U_OFF]
    cbz     x5, 1f
    add     x5, x23, x5
1:  str     x5, [x0, #PRT_U_PTR]

    // Set lmask[layer] |= (1 << (site - 1))
    sub     w6, w10, #1
    mov     w7, #1
    lsl     w7, w7, w6
    ldrb    w6, [x2, w11, uxtw]
    orr     w6, w6, w7
    strb    w6, [x2, w11, uxtw]

    add     x0, x0, #PRT_SIZEOF
    add     x27, x27, #SUBP_REC_SIZEOF
    add     w9, w9, #1
    b       .Lplf_cp_lp

.Lplf_done:
    add     w0, w25, w24
    str     w0, [x19, #CTX_PATCH_N_RECS]
    uxtw    x0, w0
    b       .Lplf_ret

.Lplf_unmap_efull:
    mov     x24, #-28               // -ENOSPC
    b       .Lplf_do_unmap
.Lplf_unmap_ebad:
    mov     x24, #-22               // -EINVAL
    b       .Lplf_do_unmap
.Lplf_unmap_fail:
    mov     x24, x0
.Lplf_do_unmap:
    mov     x0, x23
    mov     x1, x22
    bl      sys_munmap
    mov     x0, x24
    b       .Lplf_ret
.Lplf_close_fail:
    mov     x22, x0
    mov     x0, x21
    bl      sys_close
    mov     x0, x22
    b       .Lplf_ret
.Lplf_mmap_err:
    mov     x0, x23
    b       .Lplf_ret
.Lplf_efull:
    mov     x0, #-28
.Lplf_ret:
    ldp     x27, x30, [sp, #64]
    ldp     x25, x26, [sp, #48]
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #80
    ret

// ============================================================================
// int64_t patch_clear_all(void *ctx x0)
// Unmaps all loaded .subp files and resets active patch records and layer masks.
// ============================================================================
    .global patch_clear_all
patch_clear_all:
    stp     x19, x20, [sp, #-32]!
    stp     x21, x30, [sp, #16]
    mov     x19, x0

    ldr     x20, [x19, #CTX_PATCH_FILES_PTR]
    cbz     x20, .Lpca_done
    ldr     w21, [x19, #CTX_PATCH_N_FILES]
.Lpca_unmap_lp:
    cbz     w21, .Lpca_zero
    ldp     x0, x1, [x20], #16
    cbz     x0, 1f
    bl      sys_munmap
1:  sub     w21, w21, #1
    b       .Lpca_unmap_lp

.Lpca_zero:
    str     wzr, [x19, #CTX_PATCH_N_FILES]
    str     wzr, [x19, #CTX_PATCH_N_RECS]
    ldr     x0, [x19, #CTX_PATCH_LMASK_PTR]
    mov     x1, #128
    bl      mem_zero
    ldr     x0, [x19, #CTX_PATCH_FILES_PTR]
    mov     x1, #512
    bl      mem_zero
.Lpca_done:
    mov     x0, #0
    ldp     x21, x30, [sp, #16]
    ldp     x19, x20, [sp], #32
    ret

// ============================================================================
// const float *patch_prepare_router_bias(
//     void *ctx x0,
//     uint32_t layer w1,
//     const float *base_bias_or_null x2,
//     float *tmp_out x3
// ) -> returns x0 = tmp_out containing base_bias + sum(alpha * delta_bias)
// ============================================================================
    .global patch_prepare_router_bias
patch_prepare_router_bias:
    stp     x19, x20, [sp, #-48]!
    stp     x21, x22, [sp, #16]
    stp     x23, x30, [sp, #32]

    mov     x19, x0                 // ctx
    mov     w20, w1                 // layer
    mov     x21, x2                 // base_bias
    mov     x22, x3                 // tmp_out
    ldr     w23, [x19, #CTX_N_ROUTED_EXP]

    cbz     x21, .Lppr_zero_base
    mov     x0, x22
    mov     x1, x21
    uxtw    x2, w23
    lsl     x2, x2, #2
    bl      mem_copy
    b       .Lppr_scan
.Lppr_zero_base:
    mov     x0, x22
    uxtw    x1, w23
    lsl     x1, x1, #2
    bl      mem_zero

.Lppr_scan:
    ldr     x9,  [x19, #CTX_PATCH_RT_PTR]
    ldr     w10, [x19, #CTX_PATCH_N_RECS]
.Lppr_lp:
    cbz     w10, .Lppr_done
    ldr     w11, [x9, #PRT_SITE]
    cmp     w11, #SUBP_SITE_ROUTER_BIAS
    b.ne    .Lppr_next
    ldr     w11, [x9, #PRT_LAYER]
    cmp     w11, w20
    b.ne    .Lppr_next

    ldr     s0, [x9, #PRT_ALPHA]
    fcmp    s0, #0.0
    b.eq    .Lppr_next
    dup     v0.4s, v0.s[0]
    ldr     x12, [x9, #PRT_V_PTR]
    mov     x13, x22
    mov     w14, w23
.Lppr_add4:
    cmp     w14, #4
    b.lo    .Lppr_add1
    ldr     q1, [x13]
    ldr     q2, [x12], #16
    fmla    v1.4s, v2.4s, v0.4s
    str     q1, [x13], #16
    sub     w14, w14, #4
    b       .Lppr_add4
.Lppr_add1:
    cbz     w14, .Lppr_hit
    ldr     s1, [x13]
    ldr     s2, [x12], #4
    fmadd   s1, s2, s0, s1
    str     s1, [x13], #4
    sub     w14, w14, #1
    b       .Lppr_add1
.Lppr_hit:
    ldr     x15, [x19, #CTX_PATCH_APPLIED_CNT]
    add     x15, x15, #1
    str     x15, [x19, #CTX_PATCH_APPLIED_CNT]

.Lppr_next:
    add     x9, x9, #PRT_SIZEOF
    sub     w10, w10, #1
    b       .Lppr_lp

.Lppr_done:
    mov     x0, x22
    ldp     x23, x30, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #48
    ret

// ============================================================================
// void patch_apply_routed_down(
//     void *ctx x0,
//     uint32_t layer w1,
//     uint32_t eid w2,
//     float *y_inout x3,
//     const float *h_in x4
// )
// Preserves all AAPCS64 callee-saved registers (including d8 holding weights[j]).
// ============================================================================
    .global patch_apply_routed_down
patch_apply_routed_down:
    stp     x19, x20, [sp, #-64]!
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    stp     x25, x30, [sp, #48]

    mov     x19, x0                 // ctx
    mov     w20, w1                 // layer
    mov     w21, w2                 // eid
    mov     x22, x3                 // y_inout
    mov     x23, x4                 // h_in

    ldr     x24, [x19, #CTX_PATCH_RT_PTR]
    ldr     w25, [x19, #CTX_PATCH_N_RECS]
.Lpard_lp:
    cbz     w25, .Lpard_done
    ldr     w9, [x24, #PRT_SITE]
    cmp     w9, #SUBP_SITE_ROUTED_DOWN
    b.ne    .Lpard_next
    ldr     w9, [x24, #PRT_LAYER]
    cmp     w9, w20
    b.ne    .Lpard_next
    ldr     w9, [x24, #PRT_EXPERT]
    cmp     w9, w21
    b.ne    .Lpard_next

    ldr     s0, [x24, #PRT_ALPHA]
    fcmp    s0, #0.0
    b.eq    .Lpard_next

    mov     x0, x22                 // y_inout
    mov     x1, x23                 // h_in
    ldr     x2, [x24, #PRT_V_PTR]
    ldr     x3, [x24, #PRT_U_PTR]
    ldr     w4, [x24, #PRT_RANK]
    ldr     w5, [x24, #PRT_D_IN]
    ldr     w6, [x24, #PRT_D_OUT]
    bl      patch_apply_lowrank_f32

    ldr     x9, [x19, #CTX_PATCH_APPLIED_CNT]
    add     x9, x9, #1
    str     x9, [x19, #CTX_PATCH_APPLIED_CNT]

.Lpard_next:
    add     x24, x24, #PRT_SIZEOF
    sub     w25, w25, #1
    b       .Lpard_lp

.Lpard_done:
    ldp     x25, x30, [sp, #48]
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #64
    ret

// ============================================================================
// void patch_apply_shared_down(
//     void *ctx x0,
//     uint32_t layer w1,
//     float *y_inout x2,
//     const float *h_in x3
// )
// ============================================================================
    .global patch_apply_shared_down
patch_apply_shared_down:
    stp     x19, x20, [sp, #-64]!
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    str     x30,      [sp, #48]

    mov     x19, x0                 // ctx
    mov     w20, w1                 // layer
    mov     x21, x2                 // y_inout
    mov     x22, x3                 // h_in

    ldr     x23, [x19, #CTX_PATCH_RT_PTR]
    ldr     w24, [x19, #CTX_PATCH_N_RECS]
.Lpasd_lp:
    cbz     w24, .Lpasd_done
    ldr     w9, [x23, #PRT_SITE]
    cmp     w9, #SUBP_SITE_SHARED_DOWN
    b.ne    .Lpasd_next
    ldr     w9, [x23, #PRT_LAYER]
    cmp     w9, w20
    b.ne    .Lpasd_next

    ldr     s0, [x23, #PRT_ALPHA]
    fcmp    s0, #0.0
    b.eq    .Lpasd_next

    mov     x0, x21                 // y_inout
    mov     x1, x22                 // h_in
    ldr     x2, [x23, #PRT_V_PTR]
    ldr     x3, [x23, #PRT_U_PTR]
    ldr     w4, [x23, #PRT_RANK]
    ldr     w5, [x23, #PRT_D_IN]
    ldr     w6, [x23, #PRT_D_OUT]
    bl      patch_apply_lowrank_f32

    ldr     x9, [x19, #CTX_PATCH_APPLIED_CNT]
    add     x9, x9, #1
    str     x9, [x19, #CTX_PATCH_APPLIED_CNT]

.Lpasd_next:
    add     x23, x23, #PRT_SIZEOF
    sub     w24, w24, #1
    b       .Lpasd_lp

.Lpasd_done:
    ldr     x30,      [sp, #48]
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #64
    ret
