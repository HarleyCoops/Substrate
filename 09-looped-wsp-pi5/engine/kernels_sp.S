// ARMv8.2-A FP64 sparse linear algebra & fused MLP kernels for SUBWSP1:
// - wsp_embed_tokens_f64: multi-field CSR sparse embedding gather (+ optional position field)
// - wsp_spmm_csc_f64:     2-token unrolled CSC sparse FP64 SpMM (overwrite or residual accumulate)
// - wsp_add_bias_f64:     NEON FP64 dense bias broadcast (fast-skips all-zero bias)
// - wsp_mlp_fused_f64:    zero-allocation, register-fused, ReLU-gated CSC(W1)+CSR(W2) sparse MLP

.include "constants.inc"

    .text

// ============================================================================
// int64_t wsp_embed_tokens_f64(double *h x0, const wsp_ctx_t *ctx x1,
//                              const uint32_t *toks x2, uint64_t n_tok x3, uint64_t p0 x4)
// Computes h[i, :] = sum_f E_f[toks[i, f]] (+ E_pos[p0 + i] if position_field==1).
// Returns 0 on success, -34 (-ERANGE) if any token or position index is out of bounds.
// ============================================================================
    .global wsp_embed_tokens_f64
wsp_embed_tokens_f64:
    stp     x19, x20, [sp, #-80]!
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    stp     x25, x26, [sp, #48]
    stp     x27, x30, [sp, #64]

    mov     x19, x0                 // h
    mov     x20, x1                 // ctx
    mov     x21, x2                 // toks
    mov     x22, x3                 // n_tok
    mov     x23, x4                 // p0

    ldr     w24, [x20, #CTX_D_MODEL]
    ldr     w25, [x20, #CTX_N_IN_FIELDS]
    ldr     x26, [x20, #CTX_BASE_PTR]
    ldr     x27, [x20, #CTX_EMB_TBL]

    // Zero h[0 .. n_tok * d_model - 1]
    uxtw    x9, w24
    mul     x9, x9, x22             // total doubles
    mov     x10, x19
    movi    v0.16b, #0
    lsr     x11, x9, #1
    cbz     x11, .Lemb_z_tail
.Lemb_z_vec:
    str     q0, [x10], #16
    subs    x11, x11, #1
    b.ne    .Lemb_z_vec
.Lemb_z_tail:
    tbz     x9, #0, .Lemb_tok_init
    str     xzr, [x10]

.Lemb_tok_init:
    mov     x9, #0                  // i = 0 .. n_tok - 1
    uxtw    x10, w24
    lsl     x10, x10, #3            // h row stride in bytes
.Lemb_tok_lp:
    cmp     x9, x22
    b.hs    .Lemb_ok

    madd    x11, x9, x10, x19       // h_row = h + i * d_model * 8
    uxtw    x12, w25
    mul     x12, x9, x12
    add     x12, x21, x12, lsl #2   // toks_row = &toks[i * n_in_fields]

    // Loop over input fields f = 0 .. n_in_fields - 1
    mov     w13, #0
    mov     x14, x27                // cur emb desc ptr
.Lemb_fld_lp:
    cmp     w13, w25
    b.hs    .Lemb_pos_chk

    ldr     w15, [x12, w13, uxtw #2] // tid = toks_row[f]
    ldr     w16, [x14, #MAT_N_ROWS]
    cmp     w15, w16
    b.hs    .Lemb_erange

    ldr     w16, [x14, #MAT_NNZ]
    cbz     w16, .Lemb_fld_next

    ldr     x16, [x14, #MAT_PTR_OFF]
    add     x16, x26, x16           // ptr
    uxtw    x17, w15
    ldr     w0, [x16, x17, lsl #2]  // k = ptr[tid]
    add     x17, x17, #1
    ldr     w1, [x16, x17, lsl #2]  // k_end = ptr[tid + 1]
    cmp     w0, w1
    b.hs    .Lemb_fld_next

    ldr     x2, [x14, #MAT_IDX_OFF]
    add     x2, x26, x2             // col idx
    ldr     x3, [x14, #MAT_VAL_OFF]
    add     x3, x26, x3             // vals
.Lemb_csr_lp:
    uxtw    x4, w0
    ldr     w5, [x2, x4, lsl #2]    // col
    ldr     d0, [x3, x4, lsl #3]    // val
    ldr     d1, [x11, w5, uxtw #3]  // h_row[col]
    fadd    d1, d1, d0
    str     d1, [x11, w5, uxtw #3]
    add     w0, w0, #1
    cmp     w0, w1
    b.lo    .Lemb_csr_lp

.Lemb_fld_next:
    add     w13, w13, #1
    add     x14, x14, #MAT_SIZEOF
    b       .Lemb_fld_lp

.Lemb_pos_chk:
    ldr     w15, [x20, #CTX_POS_FIELD]
    cbz     w15, .Lemb_tok_next
    // x14 already points to emb[n_in_fields] (the position embedding table)
    add     x15, x23, x9            // pos = p0 + i
    ldr     w16, [x14, #MAT_N_ROWS]
    cmp     x15, w16, uxtw
    b.hs    .Lemb_erange
    ldr     w16, [x14, #MAT_NNZ]
    cbz     w16, .Lemb_tok_next

    ldr     x16, [x14, #MAT_PTR_OFF]
    add     x16, x26, x16
    ldr     w0, [x16, x15, lsl #2]
    add     x17, x15, #1
    ldr     w1, [x16, x17, lsl #2]
    cmp     w0, w1
    b.hs    .Lemb_tok_next

    ldr     x2, [x14, #MAT_IDX_OFF]
    add     x2, x26, x2
    ldr     x3, [x14, #MAT_VAL_OFF]
    add     x3, x26, x3
.Lemb_pos_lp:
    uxtw    x4, w0
    ldr     w5, [x2, x4, lsl #2]
    ldr     d0, [x3, x4, lsl #3]
    ldr     d1, [x11, w5, uxtw #3]
    fadd    d1, d1, d0
    str     d1, [x11, w5, uxtw #3]
    add     w0, w0, #1
    cmp     w0, w1
    b.lo    .Lemb_pos_lp

.Lemb_tok_next:
    add     x9, x9, #1
    b       .Lemb_tok_lp

.Lemb_ok:
    mov     x0, #0
    b       .Lemb_ret
.Lemb_erange:
    mov     x0, #-34
.Lemb_ret:
    ldp     x27, x30, [sp, #64]
    ldp     x25, x26, [sp, #48]
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #80
    ret

// ============================================================================
// void wsp_spmm_csc_f64(double *Y x0, const double *X x1, const wsp_mat_t *W x2,
//                       const void *base x3, uint64_t n_tok x4,
//                       uint64_t x_stride x5, uint64_t y_stride x6, uint32_t mode w7)
// mode = 0: overwrite Y[0..n_tok-1, 0..n_cols-1] = X @ W (zeros Y first)
// mode = 1: residual accumulate Y += X @ W (leaves untouched columns intact)
// Processes 2 tokens per pass to halve sparse index/weight loads.
// ============================================================================
    .global wsp_spmm_csc_f64
wsp_spmm_csc_f64:
    stp     x19, x20, [sp, #-80]!
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    stp     x25, x26, [sp, #48]
    stp     x27, x28, [sp, #64]

    mov     x19, x0                 // Y
    mov     x20, x1                 // X
    mov     x21, x4                 // n_tok
    lsl     x22, x5, #3             // x_stride_bytes
    lsl     x23, x6, #3             // y_stride_bytes
    mov     w24, w7                 // mode (0=overwrite, 1=accum)

    ldr     w25, [x2, #MAT_N_COLS]  // n_cols
    cbz     x21, .Lsp_done
    cbz     w25, .Lsp_done

    // If mode == 0, zero Y[0..n_tok-1, 0..n_cols-1]
    cbnz    w24, .Lsp_chk_nnz
    movi    v0.16b, #0
    mov     x9, #0
    mov     x10, x19
.Lsp_zr_row:
    cmp     x9, x21
    b.hs    .Lsp_chk_nnz
    mov     x11, x10
    lsr     w12, w25, #1
    cbz     w12, .Lsp_zr_tail
.Lsp_zr_vec:
    str     q0, [x11], #16
    subs    w12, w12, #1
    b.ne    .Lsp_zr_vec
.Lsp_zr_tail:
    tbz     w25, #0, .Lsp_zr_next
    str     xzr, [x11]
.Lsp_zr_next:
    add     x10, x10, x23
    add     x9, x9, #1
    b       .Lsp_zr_row

.Lsp_chk_nnz:
    ldr     w9, [x2, #MAT_NNZ]
    cbz     w9, .Lsp_done

    ldr     x26, [x2, #MAT_PTR_OFF]
    add     x26, x3, x26            // ptr[n_cols + 1]
    ldr     x27, [x2, #MAT_IDX_OFF]
    add     x27, x3, x27            // row idx[nnz]
    ldr     x28, [x2, #MAT_VAL_OFF]
    add     x28, x3, x28            // val[nnz]

    // Main 2-token paired loop
    mov     x9, #0                  // i = 0
.Lsp_pair_lp:
    add     x10, x9, #1
    cmp     x10, x21
    b.hs    .Lsp_single_chk

    madd    x11, x9, x22, x20       // x0_row
    add     x12, x11, x22           // x1_row
    madd    x13, x9, x23, x19       // y0_row
    add     x14, x13, x23           // y1_row

    mov     w15, #0                 // c = 0 .. n_cols - 1
.Lsp_p_col:
    cmp     w15, w25
    b.hs    .Lsp_pair_next

    uxtw    x16, w15
    ldr     w0, [x26, x16, lsl #2]  // k = ptr[c]
    add     x17, x16, #1
    ldr     w1, [x26, x17, lsl #2]  // k_end = ptr[c + 1]
    cmp     w0, w1
    b.hs    .Lsp_p_cnext

    cbnz    w24, .Lsp_p_load_acc
    fmov    d0, xzr
    fmov    d1, xzr
    b       .Lsp_p_k
.Lsp_p_load_acc:
    ldr     d0, [x13, x16, lsl #3]
    ldr     d1, [x14, x16, lsl #3]

.Lsp_p_k:
    uxtw    x4, w0
    ldr     w5, [x27, x4, lsl #2]   // r = idx[k]
    ldr     d2, [x28, x4, lsl #3]   // w = val[k]
    ldr     d3, [x11, w5, uxtw #3]  // X[i, r]
    ldr     d4, [x12, w5, uxtw #3]  // X[i+1, r]
    fmadd   d0, d3, d2, d0
    fmadd   d1, d4, d2, d1
    add     w0, w0, #1
    cmp     w0, w1
    b.lo    .Lsp_p_k

    str     d0, [x13, x16, lsl #3]
    str     d1, [x14, x16, lsl #3]

.Lsp_p_cnext:
    add     w15, w15, #1
    b       .Lsp_p_col

.Lsp_pair_next:
    add     x9, x9, #2
    b       .Lsp_pair_lp

.Lsp_single_chk:
    cmp     x9, x21
    b.hs    .Lsp_done

    madd    x11, x9, x22, x20       // x0_row
    madd    x13, x9, x23, x19       // y0_row
    mov     w15, #0
.Lsp_s_col:
    cmp     w15, w25
    b.hs    .Lsp_done

    uxtw    x16, w15
    ldr     w0, [x26, x16, lsl #2]
    add     x17, x16, #1
    ldr     w1, [x26, x17, lsl #2]
    cmp     w0, w1
    b.hs    .Lsp_s_cnext

    cbnz    w24, .Lsp_s_load_acc
    fmov    d0, xzr
    b       .Lsp_s_k
.Lsp_s_load_acc:
    ldr     d0, [x13, x16, lsl #3]

.Lsp_s_k:
    uxtw    x4, w0
    ldr     w5, [x27, x4, lsl #2]
    ldr     d2, [x28, x4, lsl #3]
    ldr     d3, [x11, w5, uxtw #3]
    fmadd   d0, d3, d2, d0
    add     w0, w0, #1
    cmp     w0, w1
    b.lo    .Lsp_s_k

    str     d0, [x13, x16, lsl #3]

.Lsp_s_cnext:
    add     w15, w15, #1
    b       .Lsp_s_col

.Lsp_done:
    ldp     x27, x28, [sp, #64]
    ldp     x25, x26, [sp, #48]
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #80
    ret

// ============================================================================
// void wsp_add_bias_f64(double *Y x0, const wsp_mat_t *B x1, const void *base x2,
//                       uint64_t n_tok x3, uint64_t y_stride x4)
// Adds dense FP64 bias vector B[0..n_cols-1] to every row of Y.
// Fast-skips immediately when B->nnz == 0 or B->n_cols == 0.
// ============================================================================
    .global wsp_add_bias_f64
wsp_add_bias_f64:
    ldr     w5, [x1, #MAT_NNZ]
    cbz     w5, .Lab_done
    ldr     w6, [x1, #MAT_N_COLS]
    cbz     w6, .Lab_done
    cbz     x3, .Lab_done

    ldr     x7, [x1, #MAT_VAL_OFF]
    add     x7, x2, x7              // const double *b
    lsl     x4, x4, #3              // y_stride_bytes

.Lab_row:
    mov     x9, x0                  // y_row
    mov     x10, x7                 // b_ptr
    lsr     w11, w6, #1
    cbz     w11, .Lab_tail
.Lab_vec:
    ldr     q0, [x9]
    ldr     q1, [x10], #16
    fadd    v0.2d, v0.2d, v1.2d
    str     q0, [x9], #16
    subs    w11, w11, #1
    b.ne    .Lab_vec
.Lab_tail:
    tbz     w6, #0, .Lab_next
    ldr     d0, [x9]
    ldr     d1, [x10]
    fadd    d0, d0, d1
    str     d0, [x9]
.Lab_next:
    add     x0, x0, x4
    subs    x3, x3, #1
    b.ne    .Lab_row

.Lab_done:
    ret

// ============================================================================
// void wsp_mlp_fused_f64(double *h_dst x0, const double *h_src x1,
//                        const wsp_layer_t *L x2, const void *base x3,
//                        uint64_t n_tok x4, uint64_t d_model x5)
// Zero-allocation, register-fused, ReLU-gated sparse MLP:
//   h_dst[i] = h_src[i] + b2 + sum_{u: a_u > 0} a_u * W2[u, :]
//   where a_u = b1[u] + dot(h_src[i], W1[:, u])
// Uses zero intermediate [n_tok, d_ff] RAM and skips all dead ReLU neurons.
// ============================================================================
    .global wsp_mlp_fused_f64
wsp_mlp_fused_f64:
    stp     x19, x20, [sp, #-96]!
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    stp     x25, x26, [sp, #48]
    stp     x27, x28, [sp, #64]
    str     x30,      [sp, #80]

    mov     x19, x0                 // h_dst
    mov     x20, x1                 // h_src
    mov     x21, x4                 // n_tok
    mov     x22, x5                 // d_model
    lsl     x23, x5, #3             // row_stride_bytes

    cbz     x21, .Lmlp_done

    ldr     w24, [x2, #LAY_D_FF]

    // Preload b2 info into stack frame? Even simpler: keep L in x25, base in x26,
    // and hoist W1/b1/W2 pointers into x27, x28, and a small local stack block!
    sub     sp, sp, #64
    // [sp+0]  = w1_ptr, [sp+8]  = w1_idx, [sp+16] = w1_val
    // [sp+24] = b1_val, [sp+32] = w2_ptr, [sp+40] = w2_idx
    // [sp+48] = w2_val, [sp+56] = b2_val (0 if b2_nnz == 0)

    ldr     w9, [x2, #(LAY_B2 + MAT_NNZ)]
    cbz     w9, .Lmlp_b2_zero
    ldr     x10, [x2, #(LAY_B2 + MAT_VAL_OFF)]
    add     x10, x3, x10
    b       .Lmlp_b2_st
.Lmlp_b2_zero:
    mov     x10, #0
.Lmlp_b2_st:
    str     x10, [sp, #56]

    cbz     w24, .Lmlp_tok_init

    ldr     x9, [x2, #(LAY_W1 + MAT_PTR_OFF)]
    add     x9, x3, x9
    str     x9, [sp, #0]
    ldr     x9, [x2, #(LAY_W1 + MAT_IDX_OFF)]
    add     x9, x3, x9
    str     x9, [sp, #8]
    ldr     x9, [x2, #(LAY_W1 + MAT_VAL_OFF)]
    add     x9, x3, x9
    str     x9, [sp, #16]
    ldr     x9, [x2, #(LAY_B1 + MAT_VAL_OFF)]
    add     x9, x3, x9
    str     x9, [sp, #24]
    ldr     x9, [x2, #(LAY_W2 + MAT_PTR_OFF)]
    add     x9, x3, x9
    str     x9, [sp, #32]
    ldr     x9, [x2, #(LAY_W2 + MAT_IDX_OFF)]
    add     x9, x3, x9
    str     x9, [sp, #40]
    ldr     x9, [x2, #(LAY_W2 + MAT_VAL_OFF)]
    add     x9, x3, x9
    str     x9, [sp, #48]

.Lmlp_tok_init:
    mov     x25, #0                 // token index i = 0 .. n_tok - 1
.Lmlp_tok_lp:
    cmp     x25, x21
    b.hs    .Lmlp_epilogue

    madd    x26, x25, x23, x20      // h_src_i
    madd    x27, x25, x23, x19      // h_dst_i

    // Step 1: h_dst_i = h_src_i (+ b2 if b2_val != NULL)
    ldr     x10, [sp, #56]          // b2_val
    mov     x11, x26
    mov     x12, x27
    lsr     x13, x22, #1
    cbnz    x10, .Lmlp_cp_b2

    cbz     x13, .Lmlp_cp_tail
.Lmlp_cp_vec:
    ldr     q0, [x11], #16
    str     q0, [x12], #16
    subs    x13, x13, #1
    b.ne    .Lmlp_cp_vec
.Lmlp_cp_tail:
    tbz     x22, #0, .Lmlp_units_chk
    ldr     d0, [x11]
    str     d0, [x12]
    b       .Lmlp_units_chk

.Lmlp_cp_b2:
    cbz     x13, .Lmlp_cpb2_tail
.Lmlp_cpb2_vec:
    ldr     q0, [x11], #16
    ldr     q1, [x10], #16
    fadd    v0.2d, v0.2d, v1.2d
    str     q0, [x12], #16
    subs    x13, x13, #1
    b.ne    .Lmlp_cpb2_vec
.Lmlp_cpb2_tail:
    tbz     x22, #0, .Lmlp_units_chk
    ldr     d0, [x11]
    ldr     d1, [x10]
    fadd    d0, d0, d1
    str     d0, [x12]

.Lmlp_units_chk:
    cbz     w24, .Lmlp_tok_next

    // Load sparse table bases into registers for hot neuron loop
    ldp     x0, x1, [sp, #0]        // x0 = w1_ptr, x1 = w1_idx
    ldp     x2, x3, [sp, #16]       // x2 = w1_val, x3 = b1_val
    ldp     x4, x5, [sp, #32]       // x4 = w2_ptr, x5 = w2_idx
    ldr     x6,     [sp, #48]       // x6 = w2_val

    mov     w28, #0                 // u = 0 .. d_ff - 1
.Lmlp_u_lp:
    cmp     w28, w24
    b.hs    .Lmlp_tok_next

    uxtw    x9, w28
    ldr     d0, [x3, x9, lsl #3]    // acc = b1[u]
    ldr     w10, [x0, x9, lsl #2]   // k = w1_ptr[u]
    add     x11, x9, #1
    ldr     w11, [x0, x11, lsl #2]  // k_end = w1_ptr[u + 1]
    cmp     w10, w11
    b.hs    .Lmlp_relu

.Lmlp_w1_lp:
    uxtw    x12, w10
    ldr     w13, [x1, x12, lsl #2]  // r = w1_idx[k]
    ldr     d1, [x2, x12, lsl #3]   // w1 = w1_val[k]
    ldr     d2, [x26, w13, uxtw #3] // h_src_i[r]
    fmadd   d0, d2, d1, d0
    add     w10, w10, #1
    cmp     w10, w11
    b.lo    .Lmlp_w1_lp

.Lmlp_relu:
    fcmp    d0, #0.0
    b.le    .Lmlp_u_next            // ReLU gate: skip W2 row u completely!

    ldr     w10, [x4, x9, lsl #2]   // m = w2_ptr[u]
    add     x11, x9, #1
    ldr     w11, [x4, x11, lsl #2]  // m_end = w2_ptr[u + 1]
    cmp     w10, w11
    b.hs    .Lmlp_u_next

.Lmlp_w2_lp:
    uxtw    x12, w10
    ldr     w13, [x5, x12, lsl #2]  // c = w2_idx[m]
    ldr     d1, [x6, x12, lsl #3]   // w2 = w2_val[m]
    ldr     d2, [x27, w13, uxtw #3] // h_dst_i[c]
    fmadd   d2, d0, d1, d2
    str     d2, [x27, w13, uxtw #3]
    add     w10, w10, #1
    cmp     w10, w11
    b.lo    .Lmlp_w2_lp

.Lmlp_u_next:
    add     w28, w28, #1
    b       .Lmlp_u_lp

.Lmlp_tok_next:
    add     x25, x25, #1
    b       .Lmlp_tok_lp

.Lmlp_epilogue:
    add     sp, sp, #64
.Lmlp_done:
    ldr     x30,      [sp, #80]
    ldp     x27, x28, [sp, #64]
    ldp     x25, x26, [sp, #48]
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #96
    ret
