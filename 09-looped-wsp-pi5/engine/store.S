// SUBWSP1 v1 binary store loader, overflow-safe 64-bit validator,
// and O(1) descriptor table initializer.

.include "constants.inc"

    .text

// ============================================================================
// int64_t wsp_check_mat(const wsp_mat_t *m x0, const void *base x1,
//                       uint64_t pay_start x2, uint64_t pay_end x3)
// Validates alignment, bounds, monotonicity, and index range of one wsp_mat_t.
// Returns 0 if valid, negative error code on failure.
// ============================================================================
    .global wsp_check_mat
wsp_check_mat:
    stp     x19, x20, [sp, #-32]!
    stp     x21, x30, [sp, #16]

    ldr     x4, [x0, #MAT_PTR_OFF]
    ldr     x5, [x0, #MAT_IDX_OFF]
    ldr     x6, [x0, #MAT_VAL_OFF]
    ldr     w7, [x0, #MAT_N_ROWS]
    ldr     w8, [x0, #MAT_N_COLS]
    ldr     w9, [x0, #MAT_NNZ]
    ldr     w10, [x0, #MAT_STORAGE]
    ldr     x11, [x0, #MAT_RESERVED]
    cbnz    x11, .Lcm_e1

    cmp     w10, #WSP_STORAGE_DENSE
    b.eq    .Lcm_dense
    cmp     w10, #WSP_STORAGE_CSC
    b.hi    .Lcm_e2

    // Sparse CSR (0) or CSC (1)
    // n_groups = (storage == CSR) ? n_rows : n_cols
    // n_inner  = (storage == CSR) ? n_cols : n_rows
    cmp     w10, #WSP_STORAGE_CSR
    csel    w12, w7, w8, eq         // n_groups
    csel    w13, w8, w7, eq         // n_inner

    cbnz    w12, .Lcm_has_grp
    // n_groups == 0 -> ptr_off, idx_off, val_off, nnz must all be 0
    orr     x14, x4, x5
    orr     x14, x14, x6
    orr     x14, x14, x9
    cbnz    x14, .Lcm_e3
    b       .Lcm_ok

.Lcm_has_grp:
    // Validate ptr_off: aligned to 64, [pay_start .. pay_end], size = (n_groups + 1) * 4
    tst     x4, #63
    b.ne    .Lcm_e4
    cmp     x4, x2
    b.lo    .Lcm_e4
    uxtw    x14, w12
    add     x14, x14, #1
    lsl     x14, x14, #2
    adds    x15, x4, x14
    b.cs    .Lcm_e4
    cmp     x15, x3
    b.hi    .Lcm_e4

    // Check ptr[0] == 0, ptr[n_groups] == nnz, and non-decreasing ptr[g] <= ptr[g+1]
    add     x16, x1, x4             // const uint32_t *ptr
    ldr     w14, [x16]
    cbnz    w14, .Lcm_e5
    uxtw    x17, w12
    ldr     w15, [x16, x17, lsl #2]
    cmp     w15, w9
    b.ne    .Lcm_e5

    mov     w14, #0                 // prev
    mov     x19, #1                 // g = 1..n_groups
.Lcm_ptr_lp:
    cmp     x19, x17
    b.hi    .Lcm_ptr_ok
    ldr     w15, [x16, x19, lsl #2]
    cmp     w15, w14
    b.lo    .Lcm_e6
    mov     w14, w15
    add     x19, x19, #1
    b       .Lcm_ptr_lp

.Lcm_ptr_ok:
    cbnz    w9, .Lcm_has_nnz
    orr     x14, x5, x6
    cbnz    x14, .Lcm_e7
    b       .Lcm_ok

.Lcm_has_nnz:
    // idx_off: 64B aligned, nnz * 4 B in [pay_start..pay_end]
    tst     x5, #63
    b.ne    .Lcm_e8
    cmp     x5, x2
    b.lo    .Lcm_e8
    uxtw    x14, w9
    lsl     x14, x14, #2
    adds    x15, x5, x14
    b.cs    .Lcm_e8
    cmp     x15, x3
    b.hi    .Lcm_e8

    // val_off: 64B aligned, nnz * 8 B in [pay_start..pay_end]
    tst     x6, #63
    b.ne    .Lcm_e9
    cmp     x6, x2
    b.lo    .Lcm_e9
    uxtw    x14, w9
    lsl     x14, x14, #3
    adds    x15, x6, x14
    b.cs    .Lcm_e9
    cmp     x15, x3
    b.hi    .Lcm_e9

    // Check every idx[k] < n_inner
    add     x16, x1, x5             // const uint32_t *idx
    uxtw    x19, w9
    mov     x20, #0
.Lcm_idx_lp:
    cmp     x20, x19
    b.hs    .Lcm_ok
    ldr     w14, [x16, x20, lsl #2]
    cmp     w14, w13
    b.hs    .Lcm_e10
    add     x20, x20, #1
    b       .Lcm_idx_lp

.Lcm_dense:
    orr     x14, x4, x5
    cbnz    x14, .Lcm_e11
    cbnz    w8, .Lcm_dense_nz
    cbnz    x6, .Lcm_e11
    b       .Lcm_ok
.Lcm_dense_nz:
    tst     x6, #63
    b.ne    .Lcm_e12
    cmp     x6, x2
    b.lo    .Lcm_e12
    uxtw    x14, w8
    lsl     x14, x14, #3
    adds    x15, x6, x14
    b.cs    .Lcm_e12
    cmp     x15, x3
    b.hi    .Lcm_e12

.Lcm_ok:
    mov     x0, #0
    b       .Lcm_ret
.Lcm_e1:  mov x0, #-21
    b .Lcm_ret
.Lcm_e2:  mov x0, #-22
    b .Lcm_ret
.Lcm_e3:  mov x0, #-23
    b .Lcm_ret
.Lcm_e4:  mov x0, #-24
    b .Lcm_ret
.Lcm_e5:  mov x0, #-25
    b .Lcm_ret
.Lcm_e6:  mov x0, #-26
    b .Lcm_ret
.Lcm_e7:  mov x0, #-27
    b .Lcm_ret
.Lcm_e8:  mov x0, #-28
    b .Lcm_ret
.Lcm_e9:  mov x0, #-29
    b .Lcm_ret
.Lcm_e10: mov x0, #-30
    b .Lcm_ret
.Lcm_e11: mov x0, #-31
    b .Lcm_ret
.Lcm_e12: mov x0, #-32
.Lcm_ret:
    ldp     x21, x30, [sp, #16]
    ldp     x19, x20, [sp], #32
    ret

// ============================================================================
// int64_t wsp_store_check(const void *base x0, uint64_t file_size x1)
// Validates Section 0 header, Section 2 descriptors, and all Section 3 pointers.
// Returns 0 on success, negative error code on any invalid/corrupt store.
// ============================================================================
    .global wsp_store_check
wsp_store_check:
    stp     x19, x20, [sp, #-64]!
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    stp     x25, x30, [sp, #48]

    mov     x19, x0                 // base
    mov     x20, x1                 // file_size

    cmp     x20, #PAGE_SIZE
    b.lo    .Lwsc_e1
    tst     x20, #0xfff
    b.ne    .Lwsc_e2

    // Magic "SUBWSP1\0" = 0x0031505357425553 little-endian
    ldr     x2, [x19, #WSP_HDR_MAGIC]
    movz    x3, #0x5553, lsl #0
    movk    x3, #0x5742, lsl #16
    movk    x3, #0x5053, lsl #32
    movk    x3, #0x0031, lsl #48
    cmp     x2, x3
    b.ne    .Lwsc_e3

    ldr     w2, [x19, #WSP_HDR_VERSION]
    cmp     w2, #WSP_VERSION
    b.ne    .Lwsc_e4

    ldr     w2, [x19, #WSP_HDR_ENDIAN]
    movz    w3, #0x0304
    movk    w3, #0x0102, lsl #16
    cmp     w2, w3
    b.ne    .Lwsc_e5

    ldr     x2, [x19, #WSP_HDR_FILE_SIZE]
    cmp     x2, x20
    b.ne    .Lwsc_e6

    ldr     x4, [x19, #WSP_HDR_MANIFEST_OFF]
    ldr     x5, [x19, #WSP_HDR_MANIFEST_LEN]
    ldr     x6, [x19, #WSP_HDR_BINDEX_OFF]
    ldr     x7, [x19, #WSP_HDR_BINDEX_LEN]
    ldr     x8, [x19, #WSP_HDR_PAYLOAD_OFF]
    ldr     x9, [x19, #WSP_HDR_PAYLOAD_LEN]

    cmp     x4, #PAGE_SIZE
    b.ne    .Lwsc_e7

    orr     x10, x6, x8
    orr     x10, x10, x9
    tst     x10, #0xfff
    b.ne    .Lwsc_e8

    adds    x10, x4, x5
    b.cs    .Lwsc_e9
    cmp     x10, x6
    b.hi    .Lwsc_e9

    adds    x10, x6, x7
    b.cs    .Lwsc_e10
    cmp     x10, x8
    b.hi    .Lwsc_e10

    adds    x10, x8, x9
    b.cs    .Lwsc_e11
    cmp     x10, x20
    b.ne    .Lwsc_e11

    // Architecture invariants
    ldr     w11, [x19, #WSP_HDR_D_MODEL]
    cbz     w11, .Lwsc_e12
    ldr     w12, [x19, #WSP_HDR_N_LAYERS]
    cbz     w12, .Lwsc_e12
    ldr     w13, [x19, #WSP_HDR_N_FIELDS]
    cbz     w13, .Lwsc_e12
    ldr     w14, [x19, #WSP_HDR_VOCAB_OUT]
    cbz     w14, .Lwsc_e12
    ldr     w15, [x19, #WSP_HDR_LOOP_DIV]
    cbz     w15, .Lwsc_e12
    ldr     w15, [x19, #WSP_HDR_N_IN_FIELDS]
    cbz     w15, .Lwsc_e12
    ldr     w16, [x19, #WSP_HDR_POS_FIELD]
    cmp     w16, #1
    b.hi    .Lwsc_e12
    add     w15, w15, w16
    cmp     w15, w13
    b.ne    .Lwsc_e12

    // Verify bindex_length == n_fields*48 + 96 + n_layers*416 + total_heads*32
    ldr     w14, [x19, #WSP_HDR_TOTAL_HEADS]
    uxtw    x15, w13
    mov     x16, #MAT_SIZEOF
    mul     x15, x15, x16
    add     x15, x15, #96
    uxtw    x16, w12
    mov     x17, #LAY_SIZEOF
    madd    x15, x16, x17, x15
    uxtw    x16, w14
    add     x15, x15, x16, lsl #5
    cmp     x7, x15
    b.ne    .Lwsc_e13

    mov     x21, x8                 // pay_start
    add     x22, x8, x9             // pay_end
    add     x23, x19, x6            // cur descriptor ptr

    // 1. Validate embedding descriptors (n_fields) + W_out + b_out (total n_fields + 2)
    add     w24, w13, #2
.Lwsc_emb_lp:
    cbz     w24, .Lwsc_layers
    mov     x0, x23
    mov     x1, x19
    mov     x2, x21
    mov     x3, x22
    bl      wsp_check_mat
    cmp     x0, #0
    b.lt    .Lwsc_ret
    add     x23, x23, #MAT_SIZEOF
    sub     w24, w24, #1
    b       .Lwsc_emb_lp

.Lwsc_layers:
    ldr     w24, [x19, #WSP_HDR_N_LAYERS]
    mov     w25, #0                 // running head_start check
.Lwsc_lay_lp:
    cbz     w24, .Lwsc_heads
    ldr     w2, [x23, #LAY_N_HEADS]
    ldr     w3, [x23, #LAY_HEAD_START]
    cmp     w3, w25
    b.ne    .Lwsc_e14
    add     w25, w25, w2

    // Validate 8 wsp_mat_t inside layer at offsets +24 .. +360
    add     x0, x23, #LAY_WQ
    mov     x1, x19
    mov     x2, x21
    mov     x3, x22
    bl      wsp_check_mat
    cmp     x0, #0
    b.lt    .Lwsc_ret

    add     x0, x23, #LAY_WK
    mov     x1, x19
    mov     x2, x21
    mov     x3, x22
    bl      wsp_check_mat
    cmp     x0, #0
    b.lt    .Lwsc_ret

    add     x0, x23, #LAY_WV
    mov     x1, x19
    mov     x2, x21
    mov     x3, x22
    bl      wsp_check_mat
    cmp     x0, #0
    b.lt    .Lwsc_ret

    add     x0, x23, #LAY_WO
    mov     x1, x19
    mov     x2, x21
    mov     x3, x22
    bl      wsp_check_mat
    cmp     x0, #0
    b.lt    .Lwsc_ret

    add     x0, x23, #LAY_W1
    mov     x1, x19
    mov     x2, x21
    mov     x3, x22
    bl      wsp_check_mat
    cmp     x0, #0
    b.lt    .Lwsc_ret

    add     x0, x23, #LAY_B1
    mov     x1, x19
    mov     x2, x21
    mov     x3, x22
    bl      wsp_check_mat
    cmp     x0, #0
    b.lt    .Lwsc_ret

    add     x0, x23, #LAY_W2
    mov     x1, x19
    mov     x2, x21
    mov     x3, x22
    bl      wsp_check_mat
    cmp     x0, #0
    b.lt    .Lwsc_ret

    add     x0, x23, #LAY_B2
    mov     x1, x19
    mov     x2, x21
    mov     x3, x22
    bl      wsp_check_mat
    cmp     x0, #0
    b.lt    .Lwsc_ret

    add     x23, x23, #LAY_SIZEOF
    sub     w24, w24, #1
    b       .Lwsc_lay_lp

.Lwsc_heads:
    ldr     w24, [x19, #WSP_HDR_TOTAL_HEADS]
    cmp     w25, w24
    b.ne    .Lwsc_e15
.Lwsc_hd_lp:
    cbz     w24, .Lwsc_ok
    ldr     w2, [x23, #HD_DK]
    ldr     w3, [x23, #HD_DV]
    ldr     w4, [x23, #HD_IS_CAUSAL]
    cbz     w2, .Lwsc_e16
    cbz     w3, .Lwsc_e16
    cmp     w4, #1
    b.hi    .Lwsc_e16
    add     x23, x23, #HD_SIZEOF
    sub     w24, w24, #1
    b       .Lwsc_hd_lp

.Lwsc_ok:
    mov     x0, #0
    b       .Lwsc_ret
.Lwsc_e1:  mov x0, #-1
    b .Lwsc_ret
.Lwsc_e2:  mov x0, #-2
    b .Lwsc_ret
.Lwsc_e3:  mov x0, #-3
    b .Lwsc_ret
.Lwsc_e4:  mov x0, #-4
    b .Lwsc_ret
.Lwsc_e5:  mov x0, #-5
    b .Lwsc_ret
.Lwsc_e6:  mov x0, #-6
    b .Lwsc_ret
.Lwsc_e7:  mov x0, #-7
    b .Lwsc_ret
.Lwsc_e8:  mov x0, #-8
    b .Lwsc_ret
.Lwsc_e9:  mov x0, #-9
    b .Lwsc_ret
.Lwsc_e10: mov x0, #-10
    b .Lwsc_ret
.Lwsc_e11: mov x0, #-11
    b .Lwsc_ret
.Lwsc_e12: mov x0, #-12
    b .Lwsc_ret
.Lwsc_e13: mov x0, #-13
    b .Lwsc_ret
.Lwsc_e14: mov x0, #-14
    b .Lwsc_ret
.Lwsc_e15: mov x0, #-15
    b .Lwsc_ret
.Lwsc_e16: mov x0, #-16
.Lwsc_ret:
    ldp     x25, x30, [sp, #48]
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #64
    ret

// ============================================================================
// int64_t wsp_store_open(wsp_ctx_t *ctx x0, const char *path x1)
// Opens, maps, validates, and populates ctx fields from SUBWSP1 store.
// ============================================================================
    .global wsp_store_open
wsp_store_open:
    stp     x19, x20, [sp, #-48]!
    stp     x21, x22, [sp, #16]
    str     x30, [sp, #32]

    mov     x19, x0                 // ctx
    mov     x0, x1
    bl      sys_open_ro
    cmp     x0, #0
    b.lt    .Lwso_ret
    mov     x20, x0                 // fd
    str     x20, [x19, #CTX_STORE_FD]

    bl      sys_fstat_size
    cmp     x0, #0
    b.lt    .Lwso_close_err
    mov     x21, x0                 // file_size
    str     x21, [x19, #CTX_FILE_SIZE]

    mov     x0, x20
    mov     x1, x21
    bl      sys_mmap_ro
    cmn     x0, #4095
    b.hi    .Lwso_close_err
    mov     x22, x0                 // base
    str     x22, [x19, #CTX_BASE_PTR]

    mov     x0, x22
    mov     x1, x21
    bl      wsp_store_check
    cmp     x0, #0
    b.lt    .Lwso_unmap_err

    // Populate cached header fields in ctx
    ldr     w2, [x22, #WSP_HDR_D_MODEL]
    str     w2, [x19, #CTX_D_MODEL]
    ldr     w3, [x22, #WSP_HDR_N_LAYERS]
    str     w3, [x19, #CTX_N_LAYERS]
    ldr     w4, [x22, #WSP_HDR_N_FIELDS]
    str     w4, [x19, #CTX_N_FIELDS]
    ldr     w5, [x22, #WSP_HDR_N_IN_FIELDS]
    str     w5, [x19, #CTX_N_IN_FIELDS]
    ldr     w5, [x22, #WSP_HDR_POS_FIELD]
    str     w5, [x19, #CTX_POS_FIELD]
    ldr     w5, [x22, #WSP_HDR_VOCAB_OUT]
    str     w5, [x19, #CTX_VOCAB_OUT]
    ldr     w5, [x22, #WSP_HDR_READOUT_MODE]
    str     w5, [x19, #CTX_READOUT_MODE]
    ldr     w5, [x22, #WSP_HDR_MASK_MODE]
    str     w5, [x19, #CTX_MASK_MODE]
    ldr     w5, [x22, #WSP_HDR_MAX_TOKENS]
    str     w5, [x19, #CTX_MAX_TOKENS]
    ldr     w5, [x22, #WSP_HDR_MAX_NEW]
    str     w5, [x19, #CTX_MAX_NEW]
    ldr     w5, [x22, #WSP_HDR_END_ID]
    str     w5, [x19, #CTX_END_ID]
    ldr     w5, [x22, #WSP_HDR_OUT_TOK_NF]
    str     w5, [x19, #CTX_OUT_TOK_NF]
    ldr     w5, [x22, #WSP_HDR_OUT_TOK_SLOT]
    str     w5, [x19, #CTX_OUT_TOK_SLOT]
    ldr     w5, [x22, #WSP_HDR_LOOP_CONST]
    str     w5, [x19, #CTX_LOOP_CONST]
    ldr     w5, [x22, #WSP_HDR_LOOP_LIN]
    str     w5, [x19, #CTX_LOOP_LIN]
    ldr     w5, [x22, #WSP_HDR_LOOP_DIV]
    str     w5, [x19, #CTX_LOOP_DIV]
    ldr     w5, [x22, #WSP_HDR_LOOP_LOG2]
    str     w5, [x19, #CTX_LOOP_LOG2]
    ldr     w5, [x22, #WSP_HDR_LOOP_N_MODE]
    str     w5, [x19, #CTX_LOOP_N_MODE]
    ldr     w5, [x22, #WSP_HDR_TOTAL_HEADS]
    str     w5, [x19, #CTX_TOTAL_HEADS]
    ldr     w5, [x22, #WSP_HDR_MAX_D_FF]
    str     w5, [x19, #CTX_MAX_D_FF]
    ldr     w5, [x22, #WSP_HDR_MAX_SK]
    str     w5, [x19, #CTX_MAX_SK]
    ldr     w5, [x22, #WSP_HDR_MAX_SV]
    str     w5, [x19, #CTX_MAX_SV]
    ldr     w5, [x22, #WSP_HDR_FLAGS]
    str     w5, [x19, #CTX_FLAGS]

    // Direct O(1) descriptor subtable pointers
    ldr     x6, [x22, #WSP_HDR_BINDEX_OFF]
    add     x6, x22, x6             // emb_tbl
    str     x6, [x19, #CTX_EMB_TBL]

    uxtw    x7, w4                  // n_fields
    mov     x8, #MAT_SIZEOF
    madd    x6, x7, x8, x6          // w_out_desc
    str     x6, [x19, #CTX_WOUT_DESC]
    add     x6, x6, #MAT_SIZEOF     // b_out_desc
    str     x6, [x19, #CTX_BOUT_DESC]
    add     x6, x6, #MAT_SIZEOF     // layers_tbl
    str     x6, [x19, #CTX_LAYERS_TBL]

    uxtw    x7, w3                  // n_layers
    mov     x8, #LAY_SIZEOF
    madd    x6, x7, x8, x6          // heads_tbl
    str     x6, [x19, #CTX_HEADS_TBL]

    mov     x0, #0
    b       .Lwso_ret

.Lwso_unmap_err:
    mov     x21, x0                 // preserve error
    mov     x0, x22
    ldr     x1, [x19, #CTX_FILE_SIZE]
    bl      sys_munmap
    mov     x0, x20
    bl      sys_close
    mov     x0, x21
    b       .Lwso_ret
.Lwso_close_err:
    mov     x21, x0
    mov     x0, x20
    bl      sys_close
    mov     x0, x21
.Lwso_ret:
    ldr     x30, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #48
    ret
