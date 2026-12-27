// Freestanding Linux AArch64 entry point (_start), CLI parser, workspace & KV-cache
// allocator, generic Looped Weight-Space Programming forward & decode engine,
// per-loop state trace writer, and JSON telemetry emitter.
// Strictly ARMv8.2-A, zero libc, zero dynamic dependencies.

.include "constants.inc"

    .text

// ============================================================================
// void copy_f64(double *dst x0, const double *src x1, uint64_t count x2)
// ============================================================================
copy_f64:
    lsr     x3, x2, #1
    cbz     x3, .Lcf_tail
.Lcf_vec:
    ldr     q0, [x1], #16
    str     q0, [x0], #16
    subs    x3, x3, #1
    b.ne    .Lcf_vec
.Lcf_tail:
    tbz     x2, #0, .Lcf_done
    ldr     d0, [x1]
    str     d0, [x0]
.Lcf_done:
    ret

// ============================================================================
// void wsp_trace_write_frame(wsp_ctx_t *ctx x0, uint64_t loop_idx x1,
//                            const double *h x2, uint64_t n_tok x3)
// Writes: [u32 loop_idx, f64[n_tok * min(d_model, 16)]]
// ============================================================================
wsp_trace_write_frame:
    stp     x19, x20, [sp, #-64]!
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    str     x30,      [sp, #48]

    ldr     x19, [x0, #CTX_TRACE_FD]
    cmp     x19, #0
    b.lt    .Ltwf_done

    mov     x20, x0
    mov     x21, x2
    mov     x22, x3

    sub     sp, sp, #16
    str     w1, [sp]
    mov     x0, x19
    mov     x1, sp
    mov     x2, #4
    bl      sys_write_all
    add     sp, sp, #16

    ldr     w23, [x20, #CTX_D_MODEL]
    mov     w9, #16
    cmp     w23, w9
    csel    w24, w9, w23, hi
    uxtw    x23, w23
    lsl     x23, x23, #3
    uxtw    x24, w24
    lsl     x24, x24, #3

    cmp     x23, x24
    b.ne    .Ltwf_row_lp
    mov     x0, x19
    mov     x1, x21
    mul     x2, x22, x24
    bl      sys_write_all
    b       .Ltwf_done

.Ltwf_row_lp:
    cbz     x22, .Ltwf_done
    mov     x0, x19
    mov     x1, x21
    mov     x2, x24
    bl      sys_write_all
    add     x21, x21, x23
    sub     x22, x22, #1
    b       .Ltwf_row_lp

.Ltwf_done:
    ldr     x30,      [sp, #48]
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #64
    ret

// ============================================================================
// int64_t wsp_forward_call(wsp_ctx_t *ctx x0, const uint32_t *toks x1,
//                          uint64_t n_tok x2, uint64_t p0 x3,
//                          uint64_t R x4, uint64_t use_kv x5)
// Runs R loops of the shared block + final linear readout into CTX_LOGITS_BUF.
// ============================================================================
    .global wsp_forward_call
wsp_forward_call:
    stp     x19, x20, [sp, #-96]!
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    stp     x25, x26, [sp, #48]
    stp     x27, x28, [sp, #64]
    stp     x29, x30, [sp, #80]

    // Local frame (144 B):
    // [sp + 0   .. 63]: wsp_attn_args_t
    // [sp + 64]:  uint64_t t
    // [sp + 72]:  uint64_t l
    // [sp + 80]:  uint64_t kv_prev_len
    // [sp + 88]:  uint64_t kv_new_len
    // [sp + 96]:  double *h_cur
    // [sp + 104]: double *h_alt
    // [sp + 112]: double *k_base
    // [sp + 120]: double *v_base
    // [sp + 128]: uint64_t n_k
    sub     sp, sp, #144

    mov     x19, x0                 // ctx
    mov     x9,  x1                 // toks
    mov     x20, x2                 // n_tok
    mov     x21, x4                 // R
    mov     x22, x5                 // use_kv

    // Initialize h_cur / h_alt ping-pong pointers
    ldr     x23, [x19, #CTX_H_CUR]
    ldr     x24, [x19, #CTX_H_ALT]
    str     x23, [sp, #96]
    str     x24, [sp, #104]

    // Step 1: Embed tokens into h_cur
    mov     x0, x23                 // h_cur
    mov     x1, x19                 // ctx
    mov     x2, x9                  // toks
    mov     x4, x3                  // p0
    mov     x3, x20                 // n_tok
    bl      wsp_embed_tokens_f64
    cmp     x0, #0
    b.lt    .Lwfc_ret

    // Optional trace frame 0 (initial embedding)
    ldr     x9, [x19, #CTX_TRACE_FD]
    cmp     x9, #0
    b.lt    .Lwfc_kv_init
    mov     x0, x19
    mov     x1, #0
    ldr     x2, [sp, #96]
    mov     x3, x20
    bl      wsp_trace_write_frame

.Lwfc_kv_init:
    ldr     x9, [x19, #CTX_KV_LEN]
    str     x9, [sp, #80]           // kv_prev_len
    add     x10, x9, x20
    str     x10, [sp, #88]          // kv_new_len

    // Loop t = 0 .. R - 1
    str     xzr, [sp, #64]
.Lwfc_t_lp:
    ldr     x9, [sp, #64]
    cmp     x9, x21
    b.hs    .Lwfc_t_done

    // Save h_cur -> CTX_H_LOOP_PREV if early_stop && !use_kv
    cbnz    x22, .Lwfc_l_init
    ldr     w10, [x19, #CTX_EARLY_STOP]
    cbz     w10, .Lwfc_l_init
    ldr     x0, [x19, #CTX_H_LOOP_PREV]
    ldr     x1, [sp, #96]
    ldr     w2, [x19, #CTX_D_MODEL]
    uxtw    x2, w2
    mul     x2, x2, x20
    bl      copy_f64

.Lwfc_l_init:
    str     xzr, [sp, #72]          // l = 0
.Lwfc_l_lp:
    ldr     x9, [sp, #72]
    ldr     w10, [x19, #CTX_N_LAYERS]
    cmp     x9, w10, uxtw
    b.hs    .Lwfc_l_done

    // x25 = layer descriptor L = layers_tbl + l * LAY_SIZEOF
    ldr     x11, [x19, #CTX_LAYERS_TBL]
    mov     x12, #LAY_SIZEOF
    madd    x25, x9, x12, x11
    ldr     x26, [x19, #CTX_BASE_PTR]

    // ---- Attention sublayer (if L->n_heads > 0) ----
    ldr     w27, [x25, #LAY_N_HEADS]
    cbz     w27, .Lwfc_mlp

    ldr     w28, [x25, #LAY_SK]     // sk
    ldr     w29, [x25, #LAY_SV]     // sv

    // Compute Q = h_cur @ Wq
    ldr     x0, [x19, #CTX_Q_BUF]
    ldr     x1, [sp, #96]           // h_cur
    add     x2, x25, #LAY_WQ
    mov     x3, x26
    mov     x4, x20
    ldr     w5, [x19, #CTX_D_MODEL]
    uxtw    x5, w5
    uxtw    x6, w28                 // sk
    mov     w7, #0
    bl      wsp_spmm_csc_f64

    // Determine K_base, K_dst, V_base, V_dst, n_k
    cbnz    x22, .Lwfc_kv_ptrs
    ldr     x10, [x19, #CTX_K_BUF]
    ldr     x11, [x19, #CTX_V_BUF]
    str     x10, [sp, #112]         // k_base
    str     x11, [sp, #120]         // v_base
    str     x20, [sp, #128]         // n_k = n_tok
    mov     x23, x10                // k_dst
    mov     x24, x11                // v_dst
    b       .Lwfc_kv_proj

.Lwfc_kv_ptrs:
    ldr     x9,  [sp, #64]          // t
    ldr     x10, [sp, #72]          // l
    ldr     x11, [x19, #CTX_KV_BASE]
    ldr     x12, [x19, #CTX_KV_LOOP_STRIDE]
    ldr     x13, [x19, #CTX_KV_LAYER_STRIDE]
    madd    x11, x9, x12, x11
    madd    x11, x10, x13, x11      // slot_base = K_base
    str     x11, [sp, #112]

    // V_base = K_base + kv_cap * max_sk * 8
    ldr     x12, [x19, #CTX_KV_CAP]
    ldr     w13, [x19, #CTX_MAX_SK]
    uxtw    x13, w13
    mul     x12, x12, x13
    add     x14, x11, x12, lsl #3   // V_base
    str     x14, [sp, #120]

    ldr     x15, [sp, #80]          // kv_prev_len
    uxtw    x16, w28                // sk
    mul     x16, x15, x16
    add     x23, x11, x16, lsl #3   // K_dst
    uxtw    x16, w29                // sv
    mul     x16, x15, x16
    add     x24, x14, x16, lsl #3   // V_dst
    ldr     x15, [sp, #88]          // kv_new_len
    str     x15, [sp, #128]

.Lwfc_kv_proj:
    // K_dst = h_cur @ Wk
    mov     x0, x23
    ldr     x1, [sp, #96]
    add     x2, x25, #LAY_WK
    mov     x3, x26
    mov     x4, x20
    ldr     w5, [x19, #CTX_D_MODEL]
    uxtw    x5, w5
    uxtw    x6, w28
    mov     w7, #0
    bl      wsp_spmm_csc_f64

    // V_dst = h_cur @ Wv
    mov     x0, x24
    ldr     x1, [sp, #96]
    add     x2, x25, #LAY_WV
    mov     x3, x26
    mov     x4, x20
    ldr     w5, [x19, #CTX_D_MODEL]
    uxtw    x5, w5
    uxtw    x6, w29
    mov     w7, #0
    bl      wsp_spmm_csc_f64

    // Loop over attention heads hi = 0 .. n_heads - 1
    ldr     w23, [x25, #LAY_HEAD_START]
    mov     w24, #0                 // hi
.Lwfc_hd_lp:
    cmp     w24, w27
    b.hs    .Lwfc_wo

    add     w9, w23, w24
    ldr     x10, [x19, #CTX_HEADS_TBL]
    uxtw    x9, w9
    add     x10, x10, x9, lsl #5    // wsp_head_t *hd (32 B)

    // Populate wsp_attn_args_t at [sp + 0]
    str     x20, [sp, #AARG_N_Q]
    ldr     x11, [sp, #128]
    str     x11, [sp, #AARG_N_K]
    uxtw    x11, w28
    str     x11, [sp, #AARG_Q_STRIDE]
    uxtw    x11, w29
    str     x11, [sp, #AARG_V_STRIDE]
    ldr     w11, [x10, #HD_DK]
    uxtw    x11, w11
    str     x11, [sp, #AARG_DK]
    ldr     w11, [x10, #HD_DV]
    uxtw    x11, w11
    str     x11, [sp, #AARG_DV]
    ldr     w12, [x10, #HD_IS_CAUSAL]
    uxtw    x11, w12
    str     x11, [sp, #AARG_IS_CAUSAL]
    ldr     d0,  [x10, #HD_INV_SQRT]
    str     d0,  [sp, #AARG_INV_SQRT]

    ldr     w13, [x10, #HD_Q_OFF]
    ldr     w14, [x10, #HD_V_OFF]
    ldr     x0, [x19, #CTX_ATTN_OUT]
    add     x0, x0, w14, uxtw #3    // O_h
    ldr     x1, [x19, #CTX_Q_BUF]
    add     x1, x1, w13, uxtw #3    // Q_h
    ldr     x2, [sp, #112]
    add     x2, x2, w13, uxtw #3    // K_h
    ldr     x3, [sp, #120]
    add     x3, x3, w14, uxtw #3    // V_h

    // Check exact 5x5 local grid path: grid_side > 0 && !use_kv && !is_causal
    cbnz    x22, .Lwfc_attn_full
    cbnz    w12, .Lwfc_attn_full
    ldr     w15, [x19, #CTX_GRID_SIDE]
    cbz     w15, .Lwfc_attn_full

    mov     x4, sp
    uxtw    x5, w15
    bl      wsp_attn_grid5x5_f64
    b       .Lwfc_hd_next

.Lwfc_attn_full:
    ldr     x4, [x19, #CTX_SCORES_BUF]
    mov     x5, sp
    bl      wsp_attn_head_f64

.Lwfc_hd_next:
    add     w24, w24, #1
    b       .Lwfc_hd_lp

.Lwfc_wo:
    // Residual h_cur += attn_out @ Wo
    ldr     x0, [sp, #96]           // h_cur
    ldr     x1, [x19, #CTX_ATTN_OUT]
    add     x2, x25, #LAY_WO
    mov     x3, x26
    mov     x4, x20
    uxtw    x5, w29                 // sv
    ldr     w6, [x19, #CTX_D_MODEL]
    uxtw    x6, w6
    mov     w7, #1                  // residual accum!
    bl      wsp_spmm_csc_f64

.Lwfc_mlp:
    // Fused ReLU-gated sparse MLP: h_alt = h_cur + ReLU(h_cur W1 + b1) W2 + b2
    ldr     x0, [sp, #104]          // h_alt
    ldr     x1, [sp, #96]           // h_cur
    mov     x2, x25                 // L
    mov     x3, x26                 // base
    mov     x4, x20                 // n_tok
    ldr     w5, [x19, #CTX_D_MODEL]
    uxtw    x5, w5
    bl      wsp_mlp_fused_f64

    // Swap h_cur <-> h_alt
    ldp     x9, x10, [sp, #96]
    stp     x10, x9, [sp, #96]

    ldr     x9, [sp, #72]
    add     x9, x9, #1
    str     x9, [sp, #72]
    b       .Lwfc_l_lp

.Lwfc_l_done:
    // Completed loop t (count = t + 1)
    ldr     x9, [sp, #64]
    add     x9, x9, #1
    str     x9, [sp, #64]
    str     x9, [x19, #CTX_LOOPS_EXECUTED]

    // Check bit-exact fixed-point convergence when early_stop && !use_kv
    mov     x23, #0                 // converged flag
    cbnz    x22, .Lwfc_trace_chk
    ldr     w10, [x19, #CTX_EARLY_STOP]
    cbz     w10, .Lwfc_trace_chk
    ldr     x0, [sp, #96]
    ldr     x1, [x19, #CTX_H_LOOP_PREV]
    ldr     w2, [x19, #CTX_D_MODEL]
    uxtw    x2, w2
    mul     x2, x2, x20
    lsl     x2, x2, #3
    bl      wsp_memeq_u64
    mov     x23, x0

.Lwfc_trace_chk:
    ldr     x10, [x19, #CTX_TRACE_FD]
    cmp     x10, #0
    b.lt    .Lwfc_conv_chk
    // Write trace frame if converged, final loop, or (loop_idx % trace_stride == 0)
    ldr     x9, [sp, #64]
    cbnz    x23, .Lwfc_do_trace
    cmp     x9, x21
    b.eq    .Lwfc_do_trace
    ldr     x11, [x19, #CTX_TRACE_STRIDE]
    udiv    x12, x9, x11
    msub    x12, x12, x11, x9
    cbnz    x12, .Lwfc_conv_chk
.Lwfc_do_trace:
    mov     x0, x19
    mov     x1, x9
    ldr     x2, [sp, #96]
    mov     x3, x20
    bl      wsp_trace_write_frame

.Lwfc_conv_chk:
    cbz     x23, .Lwfc_t_lp
    mov     x10, #1
    str     x10, [x19, #CTX_EARLY_STOPPED]

.Lwfc_t_done:
    // Update CTX_KV_LEN if use_kv != 0
    cbz     x22, .Lwfc_readout
    ldr     x9, [sp, #88]
    str     x9, [x19, #CTX_KV_LEN]

.Lwfc_readout:
    ldr     x23, [sp, #96]          // final h_cur
    ldr     w9, [x19, #CTX_READOUT_MODE]
    ldr     w10, [x19, #CTX_D_MODEL]
    uxtw    x10, w10
    cbz     w9, .Lwfc_ro_all

    // readout_mode == 1 ("last"): single final row
    sub     x11, x20, #1
    mul     x11, x11, x10
    add     x1, x23, x11, lsl #3    // src = &h_cur[n_tok - 1]
    mov     x4, #1                  // ro_rows = 1
    b       .Lwfc_ro_run

.Lwfc_ro_all:
    mov     x1, x23
    mov     x4, x20                 // ro_rows = n_tok

.Lwfc_ro_run:
    str     x4, [x19, #CTX_LAST_LOGITS_ROWS]
    ldr     x0, [x19, #CTX_LOGITS_BUF]
    ldr     x2, [x19, #CTX_WOUT_DESC]
    ldr     x3, [x19, #CTX_BASE_PTR]
    mov     x5, x10                 // d_model
    ldr     w6, [x19, #CTX_VOCAB_OUT]
    uxtw    x6, w6
    mov     w7, #0
    mov     x24, x4                 // preserve ro_rows
    bl      wsp_spmm_csc_f64

    ldr     x0, [x19, #CTX_LOGITS_BUF]
    ldr     x1, [x19, #CTX_BOUT_DESC]
    ldr     x2, [x19, #CTX_BASE_PTR]
    mov     x3, x24
    ldr     w4, [x19, #CTX_VOCAB_OUT]
    uxtw    x4, w4
    bl      wsp_add_bias_f64

    mov     x0, #0
.Lwfc_ret:
    add     sp, sp, #144
    ldp     x29, x30, [sp, #80]
    ldp     x27, x28, [sp, #64]
    ldp     x25, x26, [sp, #48]
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #96
    ret

// ============================================================================
// int64_t wsp_alloc_workspace(wsp_ctx_t *ctx x0, uint64_t max_call_tok x1,
//                             uint64_t kv_cap x2, uint64_t R_kv x3, uint64_t out_cap x4)
// Allocates 64B-aligned activation arena, optional KV cache, and out_ids buffer.
// ============================================================================
wsp_alloc_workspace:
    stp     x19, x20, [sp, #-80]!
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    stp     x25, x26, [sp, #48]
    str     x30,      [sp, #64]

    mov     x19, x0                 // ctx
    mov     x20, x1                 // max_call_tok
    mov     x21, x2                 // kv_cap
    mov     x22, x3                 // R_kv
    mov     x23, x4                 // out_cap

    ldr     w9,  [x19, #CTX_D_MODEL]
    ldr     w10, [x19, #CTX_MAX_SK]
    ldr     w11, [x19, #CTX_MAX_SV]
    ldr     w12, [x19, #CTX_VOCAB_OUT]

    // Helper sizing (all 64B-aligned byte chunks):
    // h_sz = align64(max_call_tok * d_model * 8)  (x3: h_cur, h_alt, h_loop_prev)
    uxtw    x13, w9
    mul     x13, x13, x20
    lsl     x13, x13, #3
    add     x13, x13, #63
    bic     x13, x13, #63

    // q_sz = align64(max_call_tok * max_sk * 8)  (x2: Q, K)
    uxtw    x14, w10
    mul     x14, x14, x20
    lsl     x14, x14, #3
    add     x14, x14, #63
    bic     x14, x14, #63

    // v_sz = align64(max_call_tok * max_sv * 8)  (x2: V, attn_out)
    uxtw    x15, w11
    mul     x15, x15, x20
    lsl     x15, x15, #3
    add     x15, x15, #63
    bic     x15, x15, #63

    // scores_sz = align64(max(max_call_tok, kv_cap) * 8)
    cmp     x20, x21
    csel    x16, x20, x21, hs
    lsl     x16, x16, #3
    add     x16, x16, #63
    bic     x16, x16, #63

    // logits_rows = (readout_mode == 0) ? max_call_tok : 1
    ldr     w24, [x19, #CTX_READOUT_MODE]
    mov     x17, #1
    cmp     w24, #0
    csel    x17, x20, x17, eq
    uxtw    x24, w12
    mul     x17, x17, x24
    lsl     x17, x17, #3
    add     x17, x17, #63
    bic     x17, x17, #63

    // Total work bytes = 3*h_sz + 2*q_sz + 2*v_sz + scores_sz + logits_sz, page-aligned
    add     x24, x13, x13, lsl #1   // 3*h_sz
    add     x24, x24, x14, lsl #1   // + 2*q_sz
    add     x24, x24, x15, lsl #1   // + 2*v_sz
    add     x24, x24, x16           // + scores_sz
    add     x24, x24, x17           // + logits_sz
    add     x24, x24, #4095
    bic     x24, x24, #4095
    str     x24, [x19, #CTX_WORK_BYTES]

    // Save chunk sizes across sys_mmap_anon
    stp     x13, x14, [sp, #-32]!
    stp     x15, x16, [sp, #16]

    mov     x0, x24
    bl      sys_mmap_anon
    ldp     x15, x16, [sp, #16]
    ldp     x13, x14, [sp], #32
    cmn     x0, #4095
    b.hi    .Lwaw_err

    str     x0, [x19, #CTX_WORK_PTR]
    mov     x9, x0
    str     x9, [x19, #CTX_H_CUR]
    add     x9, x9, x13
    str     x9, [x19, #CTX_H_ALT]
    add     x9, x9, x13
    str     x9, [x19, #CTX_H_LOOP_PREV]
    add     x9, x9, x13
    str     x9, [x19, #CTX_Q_BUF]
    add     x9, x9, x14
    str     x9, [x19, #CTX_K_BUF]
    add     x9, x9, x14
    str     x9, [x19, #CTX_V_BUF]
    add     x9, x9, x15
    str     x9, [x19, #CTX_ATTN_OUT]
    add     x9, x9, x15
    str     x9, [x19, #CTX_SCORES_BUF]
    add     x9, x9, x16
    str     x9, [x19, #CTX_LOGITS_BUF]

    // Allocate out_ids buffer (out_cap * 4 B, page aligned)
    lsl     x24, x23, #2
    add     x24, x24, #4095
    bic     x24, x24, #4095
    str     x23, [x19, #CTX_OUT_IDS_CAP]
    str     x24, [x19, #CTX_OUT_IDS_BYTES]
    mov     x0, x24
    bl      sys_mmap_anon
    cmn     x0, #4095
    b.hi    .Lwaw_err
    str     x0, [x19, #CTX_OUT_IDS_BUF]

    // Allocate optional KV cache if CTX_USE_KV_CACHE != 0
    ldr     w9, [x19, #CTX_USE_KV_CACHE]
    cbz     w9, .Lwaw_ok
    str     x21, [x19, #CTX_KV_CAP]
    str     xzr, [x19, #CTX_KV_LEN]

    // layer_stride = kv_cap * (max_sk + max_sv) * 8, 64B aligned
    ldr     w10, [x19, #CTX_MAX_SK]
    ldr     w11, [x19, #CTX_MAX_SV]
    add     w10, w10, w11
    uxtw    x10, w10
    mul     x10, x10, x21
    lsl     x10, x10, #3
    add     x10, x10, #63
    bic     x10, x10, #63
    str     x10, [x19, #CTX_KV_LAYER_STRIDE]

    ldr     w11, [x19, #CTX_N_LAYERS]
    uxtw    x11, w11
    mul     x12, x10, x11           // loop_stride
    str     x12, [x19, #CTX_KV_LOOP_STRIDE]

    mul     x24, x12, x22           // R_kv * loop_stride
    add     x24, x24, #4095
    bic     x24, x24, #4095
    str     x24, [x19, #CTX_KV_BYTES]
    mov     x0, x24
    bl      sys_mmap_anon
    cmn     x0, #4095
    b.hi    .Lwaw_err
    str     x0, [x19, #CTX_KV_BASE]

.Lwaw_ok:
    mov     x0, #0
    b       .Lwaw_ret
.Lwaw_err:
    mov     x0, #-12                // -ENOMEM
.Lwaw_ret:
    ldr     x30,      [sp, #64]
    ldp     x25, x26, [sp, #48]
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #80
    ret

// ============================================================================
// int64_t load_tokens_file(wsp_ctx_t *ctx x0, const char *path x1, uint64_t seq_cap_min x2)
// Reads binary uint32[n_tok * n_in_fields] file into newly mmapped CTX_SEQ_BUF.
// ============================================================================
load_tokens_file:
    stp     x19, x20, [sp, #-64]!
    stp     x21, x22, [sp, #16]
    stp     x23, x30, [sp, #32]

    mov     x19, x0
    mov     x23, x2                 // extra_cap

    mov     x0, x1
    bl      sys_open_ro
    cmp     x0, #0
    b.lt    .Lltf_ret
    mov     x20, x0                 // fd

    bl      sys_fstat_size
    cmp     x0, #0
    b.le    .Lltf_close_err
    mov     x21, x0                 // file_bytes

    // Verify file_bytes is exact multiple of (n_in_fields * 4)
    ldr     w9, [x19, #CTX_N_IN_FIELDS]
    uxtw    x9, w9
    lsl     x10, x9, #2             // row_bytes
    udiv    x22, x21, x10           // n_tok
    msub    x11, x22, x10, x21
    cbnz    x11, .Lltf_close_err
    cbz     x22, .Lltf_close_err

    str     x22, [x19, #CTX_N_INPUT_TOK]

    // Allocate seq_buf for max(n_tok + extra_cap, max_tokens) rows
    add     x11, x22, x23
    ldr     w12, [x19, #CTX_MAX_TOKENS]
    cmp     x11, w12, uxtw
    csel    x11, x12, x11, lo
    str     x11, [x19, #CTX_SEQ_CAP]
    mul     x12, x11, x10
    add     x12, x12, #4095
    bic     x12, x12, #4095
    str     x12, [x19, #CTX_SEQ_BYTES]

    mov     x0, x12
    bl      sys_mmap_anon
    cmn     x0, #4095
    b.hi    .Lltf_close_err
    str     x0, [x19, #CTX_SEQ_BUF]

    mov     x1, x0
    mov     x0, x20
    mov     x2, x21
    bl      sys_read_exact
    cbnz    x0, .Lltf_close_err

    mov     x0, x20
    bl      sys_close
    mov     x0, #0
    b       .Lltf_ret

.Lltf_close_err:
    mov     x0, x20
    bl      sys_close
    mov     x0, #-22
.Lltf_ret:
    ldp     x23, x30, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #64
    ret

// ============================================================================
// int64_t load_tokens_csv(wsp_ctx_t *ctx x0, const char *csv x1, uint64_t extra_cap x2)
// Parses comma-separated uint32 integers (flattened [n_tok * n_in_fields]).
// ============================================================================
load_tokens_csv:
    stp     x19, x20, [sp, #-64]!
    stp     x21, x22, [sp, #16]
    stp     x23, x30, [sp, #32]

    mov     x19, x0
    mov     x20, x1                 // csv ptr
    mov     x23, x2                 // extra_cap

    // Count commas + 1 = total ints
    mov     x21, #1
    mov     x9, x20
    ldrb    w10, [x9]
    cbz     w10, .Lltc_err
.Lltc_cnt:
    ldrb    w10, [x9], #1
    cbz     w10, .Lltc_alloc
    cmp     w10, #','
    b.ne    .Lltc_cnt
    add     x21, x21, #1
    b       .Lltc_cnt

.Lltc_alloc:
    ldr     w9, [x19, #CTX_N_IN_FIELDS]
    uxtw    x9, w9
    udiv    x22, x21, x9            // n_tok
    msub    x10, x22, x9, x21
    cbnz    x10, .Lltc_err
    cbz     x22, .Lltc_err
    str     x22, [x19, #CTX_N_INPUT_TOK]

    add     x10, x22, x23
    ldr     w11, [x19, #CTX_MAX_TOKENS]
    cmp     x10, w11, uxtw
    csel    x10, x11, x10, lo
    str     x10, [x19, #CTX_SEQ_CAP]
    mul     x11, x10, x9
    lsl     x11, x11, #2
    add     x11, x11, #4095
    bic     x11, x11, #4095
    str     x11, [x19, #CTX_SEQ_BYTES]

    mov     x0, x11
    bl      sys_mmap_anon
    cmn     x0, #4095
    b.hi    .Lltc_err
    str     x0, [x19, #CTX_SEQ_BUF]

    // Parse uint32s sequentially
    mov     x11, x0                 // out u32 ptr
    mov     x9, x20                 // str cursor
    mov     x12, #0                 // val
    mov     x13, #0                 // digits
    mov     x14, #10
.Lltc_parse:
    ldrb    w15, [x9], #1
    cmp     w15, #','
    b.eq    .Lltc_emit
    cbz     w15, .Lltc_emit_end
    sub     w15, w15, #'0'
    cmp     w15, #9
    b.hi    .Lltc_err
    mul     x12, x12, x14
    add     x12, x12, w15, uxtw
    add     x13, x13, #1
    b       .Lltc_parse
.Lltc_emit:
    cbz     x13, .Lltc_err
    str     w12, [x11], #4
    mov     x12, #0
    mov     x13, #0
    b       .Lltc_parse
.Lltc_emit_end:
    cbz     x13, .Lltc_err
    str     w12, [x11], #4
    mov     x0, #0
    b       .Lltc_ret
.Lltc_err:
    mov     x0, #-22
.Lltc_ret:
    ldp     x23, x30, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #64
    ret

// ============================================================================
// void emit_json_result(const wsp_ctx_t *ctx x0)
// Emits compact machine-readable JSON on stdout (fd=1).
// ============================================================================
emit_json_result:
    stp     x19, x20, [sp, #-48]!
    stp     x21, x22, [sp, #16]
    str     x30,      [sp, #32]

    mov     x19, x0

    mov     x0, #1
    adrp    x1, .Ljs_open
    add     x1, x1, :lo12:.Ljs_open
    bl      write_cstr

    mov     x0, #1
    ldr     x1, [x19, #CTX_N_INPUT_TOK]
    bl      write_u64_dec

    mov     x0, #1
    adrp    x1, .Ljs_lb
    add     x1, x1, :lo12:.Ljs_lb
    bl      write_cstr
    mov     x0, #1
    ldr     x1, [x19, #CTX_LOOPS_BUDGET]
    bl      write_u64_dec

    mov     x0, #1
    adrp    x1, .Ljs_le
    add     x1, x1, :lo12:.Ljs_le
    bl      write_cstr
    mov     x0, #1
    ldr     x1, [x19, #CTX_LOOPS_EXECUTED]
    bl      write_u64_dec

    mov     x0, #1
    adrp    x1, .Ljs_es
    add     x1, x1, :lo12:.Ljs_es
    bl      write_cstr
    mov     x0, #1
    ldr     x1, [x19, #CTX_EARLY_STOPPED]
    bl      write_u64_dec

    mov     x0, #1
    adrp    x1, .Ljs_gs
    add     x1, x1, :lo12:.Ljs_gs
    bl      write_cstr
    mov     x0, #1
    ldr     w1, [x19, #CTX_GRID_SIDE]
    uxtw    x1, w1
    bl      write_u64_dec

    mov     x0, #1
    adrp    x1, .Ljs_kv
    add     x1, x1, :lo12:.Ljs_kv
    bl      write_cstr
    mov     x0, #1
    ldr     w1, [x19, #CTX_USE_KV_CACHE]
    uxtw    x1, w1
    bl      write_u64_dec

    mov     x0, #1
    adrp    x1, .Ljs_gc
    add     x1, x1, :lo12:.Ljs_gc
    bl      write_cstr
    mov     x0, #1
    ldr     x1, [x19, #CTX_GEN_COUNT]
    bl      write_u64_dec

    mov     x0, #1
    adrp    x1, .Ljs_ns
    add     x1, x1, :lo12:.Ljs_ns
    bl      write_cstr
    mov     x0, #1
    ldr     x1, [x19, #CTX_ELAPSED_NS]
    bl      write_u64_dec

    // If --out-ids-file was set, omit inline array (for 1M-move Hanoi / 128x128 maze)
    ldr     x9, [x19, #CTX_OUT_IDS_PATH]
    cbnz    x9, .Ljs_close_only

    mov     x0, #1
    adrp    x1, .Ljs_ids
    add     x1, x1, :lo12:.Ljs_ids
    bl      write_cstr

    ldr     x20, [x19, #CTX_OUT_IDS_BUF]
    ldr     x21, [x19, #CTX_GEN_COUNT]
    mov     x22, #0
.Ljs_id_lp:
    cmp     x22, x21
    b.hs    .Ljs_ids_end
    cbz     x22, .Ljs_id_num
    mov     x0, #1
    adrp    x1, .Ljs_comma
    add     x1, x1, :lo12:.Ljs_comma
    bl      write_cstr
.Ljs_id_num:
    mov     x0, #1
    ldr     w1, [x20, x22, lsl #2]
    uxtw    x1, w1
    bl      write_u64_dec
    add     x22, x22, #1
    b       .Ljs_id_lp

.Ljs_ids_end:
    mov     x0, #1
    adrp    x1, .Ljs_end_arr
    add     x1, x1, :lo12:.Ljs_end_arr
    bl      write_cstr
    b       .Ljs_ret

.Ljs_close_only:
    mov     x0, #1
    adrp    x1, .Ljs_end_obj
    add     x1, x1, :lo12:.Ljs_end_obj
    bl      write_cstr

.Ljs_ret:
    ldr     x30,      [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #48
    ret

// ============================================================================
// Freestanding _start(argc = [sp], argv = sp + 8)
// ============================================================================
    .global _start
_start:
    ldr     x19, [sp]               // argc
    add     x20, sp, #8             // argv

    adrp    x21, g_ctx
    add     x21, x21, :lo12:g_ctx

    // Defaults: early_stop=1, trace_fd=-1, trace_stride=1
    mov     w9, #1
    str     w9, [x21, #CTX_EARLY_STOP]
    mov     x9, #-1
    str     x9, [x21, #CTX_TRACE_FD]
    mov     x9, #1
    str     x9, [x21, #CTX_TRACE_STRIDE]

    // CLI state pointers in x22..x24
    mov     x22, #0                 // store_path
    mov     x23, #0                 // tokens_file_path
    mov     x24, #0                 // tokens_csv

    mov     x25, #1                 // arg index i = 1
.Lcli_lp:
    cmp     x25, x19
    b.hs    .Lcli_done

    ldr     x26, [x20, x25, lsl #3] // argv[i]

    // --store <path>
    mov     x0, x26
    adrp    x1, .Lopt_store
    add     x1, x1, :lo12:.Lopt_store
    bl      str_eq
    cbz     x0, .Lcli_c2
    add     x25, x25, #1
    cmp     x25, x19
    b.hs    .Lerr_args
    ldr     x22, [x20, x25, lsl #3]
    b       .Lcli_next

.Lcli_c2:
    // --tokens-file <path>
    mov     x0, x26
    adrp    x1, .Lopt_tokfile
    add     x1, x1, :lo12:.Lopt_tokfile
    bl      str_eq
    cbz     x0, .Lcli_c3
    add     x25, x25, #1
    cmp     x25, x19
    b.hs    .Lerr_args
    ldr     x23, [x20, x25, lsl #3]
    b       .Lcli_next

.Lcli_c3:
    // --tokens <csv>
    mov     x0, x26
    adrp    x1, .Lopt_tokens
    add     x1, x1, :lo12:.Lopt_tokens
    bl      str_eq
    cbz     x0, .Lcli_c4
    add     x25, x25, #1
    cmp     x25, x19
    b.hs    .Lerr_args
    ldr     x24, [x20, x25, lsl #3]
    b       .Lcli_next

.Lcli_c4:
    // --grid-side <S>
    mov     x0, x26
    adrp    x1, .Lopt_grid
    add     x1, x1, :lo12:.Lopt_grid
    bl      str_eq
    cbz     x0, .Lcli_c5
    add     x25, x25, #1
    cmp     x25, x19
    b.hs    .Lerr_args
    ldr     x0, [x20, x25, lsl #3]
    bl      parse_u64
    cbnz    x1, .Lerr_args
    str     w0, [x21, #CTX_GRID_SIDE]
    b       .Lcli_next

.Lcli_c5:
    // --loops <R>
    mov     x0, x26
    adrp    x1, .Lopt_loops
    add     x1, x1, :lo12:.Lopt_loops
    bl      str_eq
    cbz     x0, .Lcli_c6
    add     x25, x25, #1
    cmp     x25, x19
    b.hs    .Lerr_args
    ldr     x0, [x20, x25, lsl #3]
    bl      parse_u64
    cbnz    x1, .Lerr_args
    str     w0, [x21, #CTX_LOOPS_OVERRIDE]
    b       .Lcli_next

.Lcli_c6:
    // --max-new <M>
    mov     x0, x26
    adrp    x1, .Lopt_maxnew
    add     x1, x1, :lo12:.Lopt_maxnew
    bl      str_eq
    cbz     x0, .Lcli_c7
    add     x25, x25, #1
    cmp     x25, x19
    b.hs    .Lerr_args
    ldr     x0, [x20, x25, lsl #3]
    bl      parse_u64
    cbnz    x1, .Lerr_args
    str     w0, [x21, #CTX_MAX_NEW_OVR]
    b       .Lcli_next

.Lcli_c7:
    // --no-early-stop
    mov     x0, x26
    adrp    x1, .Lopt_noearly
    add     x1, x1, :lo12:.Lopt_noearly
    bl      str_eq
    cbz     x0, .Lcli_c8
    str     wzr, [x21, #CTX_EARLY_STOP]
    b       .Lcli_next

.Lcli_c8:
    // --dump-logits <path>
    mov     x0, x26
    adrp    x1, .Lopt_logits
    add     x1, x1, :lo12:.Lopt_logits
    bl      str_eq
    cbz     x0, .Lcli_c9
    add     x25, x25, #1
    cmp     x25, x19
    b.hs    .Lerr_args
    ldr     x9, [x20, x25, lsl #3]
    str     x9, [x21, #CTX_DUMP_LOGITS_PATH]
    b       .Lcli_next

.Lcli_c9:
    // --trace-frames <path>
    mov     x0, x26
    adrp    x1, .Lopt_trace
    add     x1, x1, :lo12:.Lopt_trace
    bl      str_eq
    cbz     x0, .Lcli_c10
    add     x25, x25, #1
    cmp     x25, x19
    b.hs    .Lerr_args
    ldr     x9, [x20, x25, lsl #3]
    str     x9, [x21, #CTX_TRACE_FRAMES_PATH]
    b       .Lcli_next

.Lcli_c10:
    // --trace-stride <K>
    mov     x0, x26
    adrp    x1, .Lopt_tstride
    add     x1, x1, :lo12:.Lopt_tstride
    bl      str_eq
    cbz     x0, .Lcli_c11
    add     x25, x25, #1
    cmp     x25, x19
    b.hs    .Lerr_args
    ldr     x0, [x20, x25, lsl #3]
    bl      parse_u64
    cbnz    x1, .Lerr_args
    cbz     x0, .Lerr_args
    str     x0, [x21, #CTX_TRACE_STRIDE]
    b       .Lcli_next

.Lcli_c11:
    // --out-ids-file <path>
    mov     x0, x26
    adrp    x1, .Lopt_outids
    add     x1, x1, :lo12:.Lopt_outids
    bl      str_eq
    cbz     x0, .Lerr_args
    add     x25, x25, #1
    cmp     x25, x19
    b.hs    .Lerr_args
    ldr     x9, [x20, x25, lsl #3]
    str     x9, [x21, #CTX_OUT_IDS_PATH]

.Lcli_next:
    add     x25, x25, #1
    b       .Lcli_lp

.Lcli_done:
    cbz     x22, .Lerr_args
    orr     x9, x23, x24
    cbz     x9, .Lerr_args

    // Open & validate SUBWSP1 store
    mov     x0, x21
    mov     x1, x22
    bl      wsp_store_open
    cmp     x0, #0
    b.lt    .Lerr_store

    // Determine effective max_new
    ldr     w25, [x21, #CTX_MAX_NEW_OVR]
    cbnz    w25, .Lgot_maxnew
    ldr     w25, [x21, #CTX_MAX_NEW]
.Lgot_maxnew:
    // extra_cap for seq_buf: if readout_mode == 1, allow eff_max_new (or 65536 if unlimited & max_tokens==0)
    ldr     w9, [x21, #CTX_READOUT_MODE]
    mov     x26, #0
    cbz     w9, .Lload_toks
    cbnz    w25, .Lext_use_mn
    ldr     w10, [x21, #CTX_MAX_TOKENS]
    cbnz    w10, .Lext_use_mt
    mov     x26, #65536
    b       .Lload_toks
.Lext_use_mt:
    uxtw    x26, w10
    b       .Lload_toks
.Lext_use_mn:
    uxtw    x26, w25

.Lload_toks:
    cbz     x23, .Lload_csv
    mov     x0, x21
    mov     x1, x23
    mov     x2, x26
    bl      load_tokens_file
    b       .Lchk_toks
.Lload_csv:
    mov     x0, x21
    mov     x1, x24
    mov     x2, x26
    bl      load_tokens_csv
.Lchk_toks:
    cmp     x0, #0
    b.lt    .Lerr_tokens

    ldr     x22, [x21, #CTX_N_INPUT_TOK]    // n_in
    // Check max_tokens cap
    ldr     w9, [x21, #CTX_MAX_TOKENS]
    cbz     w9, .Lchk_grid
    cmp     x22, w9, uxtw
    b.hi    .Lerr_tokens

.Lchk_grid:
    // If grid_side > 0, verify grid_side * grid_side == n_in
    ldr     w9, [x21, #CTX_GRID_SIDE]
    cbz     w9, .Lcalc_R
    uxtw    x9, w9
    mul     x10, x9, x9
    cmp     x10, x22
    b.ne    .Lerr_args

.Lcalc_R:
    ldr     w23, [x21, #CTX_LOOPS_OVERRIDE]
    cbnz    w23, .Lgot_R
    mov     x0, x21
    mov     x1, x22
    bl      wsp_compute_loops
    mov     x23, x0
    b       .Lstore_R
.Lgot_R:
    uxtw    x23, w23
.Lstore_R:
    str     x23, [x21, #CTX_LOOPS_BUDGET]

    // Determine use_kv: readout_mode == 1 && mask_mode != 0 && eff_max_new != 1
    mov     w24, #0
    ldr     w9, [x21, #CTX_READOUT_MODE]
    cbz     w9, .Lset_use_kv
    ldr     w9, [x21, #CTX_MASK_MODE]
    cbz     w9, .Lset_use_kv
    cmp     w25, #1
    b.eq    .Lset_use_kv
    mov     w24, #1
.Lset_use_kv:
    str     w24, [x21, #CTX_USE_KV_CACHE]

    // Compute workspace capacities:
    // max_call_tok, kv_cap, out_cap
    ldr     x26, [x21, #CTX_SEQ_CAP]
    ldr     w9, [x21, #CTX_READOUT_MODE]
    cbnz    w9, .Lcap_last
    // readout_mode == 0: single forward on n_in tokens, out_cap = n_in
    mov     x1, x22                 // max_call_tok
    mov     x2, #0                  // kv_cap
    mov     x3, #0                  // R_kv
    mov     x4, x22                 // out_cap
    b       .Ldo_alloc

.Lcap_last:
    cbnz    w24, .Lcap_kv
    // readout_mode == 1, no KV cache: seq grows up to seq_cap (or n_in if max_new==1)
    cmp     w25, #1
    csel    x1, x22, x26, eq        // max_call_tok
    mov     x2, #0
    mov     x3, #0
    cmp     w25, #1
    mov     x4, #1
    csel    x4, x4, x26, eq         // out_cap
    b       .Ldo_alloc

.Lcap_kv:
    // readout_mode == 1, KV-cached: prefill uses n_in rows, decode uses 1 row; kv_cap = seq_cap
    mov     x1, x22                 // max_call_tok
    mov     x2, x26                 // kv_cap
    mov     x3, x23                 // R_kv = R0
    mov     x4, x26                 // out_cap
.Ldo_alloc:
    mov     x0, x21
    bl      wsp_alloc_workspace
    cmp     x0, #0
    b.lt    .Lerr_mem

    // Open optional --trace-frames file and write 16B header: "WSPT", n_in, min(d,16), vocab_out
    ldr     x0, [x21, #CTX_TRACE_FRAMES_PATH]
    cbz     x0, .Lstart_clock
    bl      sys_open_trunc_w
    cmp     x0, #0
    b.lt    .Lerr_io
    str     x0, [x21, #CTX_TRACE_FD]
    sub     sp, sp, #16
    movz    w9, #0x5357             // "WS"
    movk    w9, #0x5450, lsl #16    // "PT"
    str     w9, [sp, #0]
    str     w22, [sp, #4]           // n_in
    ldr     w9, [x21, #CTX_D_MODEL]
    mov     w10, #16
    cmp     w9, w10
    csel    w9, w10, w9, hi
    str     w9, [sp, #8]            // cap_d
    ldr     w9, [x21, #CTX_VOCAB_OUT]
    str     w9, [sp, #12]           // vocab_out
    mov     x1, sp
    mov     x2, #16
    bl      sys_write_all
    add     sp, sp, #16

.Lstart_clock:
    bl      sys_clock_ns
    mov     x27, x0                 // t_start_ns

    // Dispatch execution: readout_mode == 0 vs 1
    ldr     w9, [x21, #CTX_READOUT_MODE]
    cbnz    w9, .Lexec_last

    // ---- Mode 0: readout == "all" / "emit" ----
    mov     x0, x21
    ldr     x1, [x21, #CTX_SEQ_BUF]
    mov     x2, x22                 // n_in
    mov     x3, #0                  // p0 = 0
    mov     x4, x23                 // R0
    mov     x5, #0                  // use_kv = 0
    bl      wsp_forward_call
    cmp     x0, #0
    b.lt    .Lerr_run

    // Argmax every token row i = 0 .. n_in - 1
    ldr     x26, [x21, #CTX_LOGITS_BUF]
    ldr     x28, [x21, #CTX_OUT_IDS_BUF]
    ldr     w19, [x21, #CTX_VOCAB_OUT]
    uxtw    x19, w19
    lsl     x20, x19, #3            // row bytes
    mov     x24, #0
.Lro_all_lp:
    cmp     x24, x22
    b.hs    .Lro_all_done
    madd    x0, x24, x20, x26
    mov     x1, x19
    bl      wsp_argmax_f64
    str     w0, [x28, x24, lsl #2]
    add     x24, x24, #1
    b       .Lro_all_lp
.Lro_all_done:
    str     x22, [x21, #CTX_GEN_COUNT]
    b       .Lstop_clock

.Lexec_last:
    // ---- Mode 1: readout == "last" (single-shot or autoregressive decode) ----
    // x22 = n_in, x23 = R0, w24 = use_kv, w25 = eff_max_new
    mov     x0, x21
    ldr     x1, [x21, #CTX_SEQ_BUF]
    mov     x2, x22
    mov     x3, #0
    mov     x4, x23
    uxtw    x5, w24
    bl      wsp_forward_call
    cmp     x0, #0
    b.lt    .Lerr_run

    mov     x26, x22                // seq_len = n_in
    mov     x28, #0                 // gen_count = 0

.Ldec_lp:
    ldr     x0, [x21, #CTX_LOGITS_BUF]
    ldr     w1, [x21, #CTX_VOCAB_OUT]
    uxtw    x1, w1
    bl      wsp_argmax_f64          // x0 = predicted id o

    // Check end_id
    ldrsw   x9, [x21, #CTX_END_ID]
    cmp     x9, #0
    b.lt    .Ldec_keep
    cmp     x0, x9
    b.eq    .Ldec_done

.Ldec_keep:
    ldr     x10, [x21, #CTX_OUT_IDS_BUF]
    str     w0, [x10, x28, lsl #2]
    add     x28, x28, #1

    // Stop if eff_max_new > 0 && gen_count == eff_max_new
    cbz     w25, .Ldec_chk_ctx
    cmp     x28, w25, uxtw
    b.hs    .Ldec_done

.Ldec_chk_ctx:
    ldr     w9, [x21, #CTX_MAX_TOKENS]
    cbz     w9, .Ldec_chk_cap
    cmp     x26, w9, uxtw
    b.hs    .Ldec_done
.Ldec_chk_cap:
    ldr     x9, [x21, #CTX_SEQ_CAP]
    cmp     x26, x9
    b.hs    .Ldec_done

    // Append new token row to seq_buf[seq_len] from out_tok_template + predicted id o
    ldr     w9, [x21, #CTX_N_IN_FIELDS]
    uxtw    x9, w9
    ldr     x10, [x21, #CTX_SEQ_BUF]
    mul     x11, x26, x9
    add     x10, x10, x11, lsl #2   // dst_tok_row = &seq_buf[seq_len * n_in_fields]

    ldr     x12, [x21, #CTX_BASE_PTR]
    add     x12, x12, #WSP_HDR_OUT_TOK_TMPL
    mov     x13, #0
.Ldec_tmpl_cp:
    cmp     x13, x9
    b.hs    .Ldec_set_slot
    ldr     w14, [x12, x13, lsl #2]
    str     w14, [x10, x13, lsl #2]
    add     x13, x13, #1
    b       .Ldec_tmpl_cp

.Ldec_set_slot:
    ldr     w13, [x21, #CTX_OUT_TOK_SLOT]
    str     w0, [x10, w13, uxtw #2]

    add     x26, x26, #1            // seq_len++

    // Next forward call
    cbz     w24, .Ldec_nokv

    // KV-cached: forward 1 token at p0 = seq_len - 1
    mov     x0, x21
    mov     x1, x10                 // &seq_buf[seq_len - 1]
    mov     x2, #1
    sub     x3, x26, #1
    mov     x4, x23                 // R0
    mov     x5, #1                  // use_kv = 1
    bl      wsp_forward_call
    cmp     x0, #0
    b.lt    .Lerr_run
    b       .Ldec_lp

.Ldec_nokv:
    // Non-cached: recompute R_step if loop_n_mode == 1 ("call") and no override
    ldr     w9, [x21, #CTX_LOOPS_OVERRIDE]
    cbnz    w9, .Ldec_nk_R0
    ldr     w9, [x21, #CTX_LOOP_N_MODE]
    cbz     w9, .Ldec_nk_R0
    mov     x0, x21
    mov     x1, x26                 // seq_len
    bl      wsp_compute_loops
    mov     x4, x0
    b       .Ldec_nk_go
.Ldec_nk_R0:
    mov     x4, x23
.Ldec_nk_go:
    mov     x0, x21
    ldr     x1, [x21, #CTX_SEQ_BUF]
    mov     x2, x26
    mov     x3, #0
    mov     x5, #0
    bl      wsp_forward_call
    cmp     x0, #0
    b.lt    .Lerr_run
    b       .Ldec_lp

.Ldec_done:
    str     x28, [x21, #CTX_GEN_COUNT]

.Lstop_clock:
    bl      sys_clock_ns
    sub     x0, x0, x27
    str     x0, [x21, #CTX_ELAPSED_NS]

    // Close trace fd if open
    ldr     x0, [x21, #CTX_TRACE_FD]
    cmp     x0, #0
    b.lt    .Ldump_logits_chk
    bl      sys_close

.Ldump_logits_chk:
    ldr     x0, [x21, #CTX_DUMP_LOGITS_PATH]
    cbz     x0, .Ldump_outids_chk
    bl      sys_open_trunc_w
    cmp     x0, #0
    b.lt    .Lerr_io
    mov     x22, x0
    ldr     x1, [x21, #CTX_LOGITS_BUF]
    ldr     x2, [x21, #CTX_LAST_LOGITS_ROWS]
    ldr     w9, [x21, #CTX_VOCAB_OUT]
    uxtw    x9, w9
    mul     x2, x2, x9
    lsl     x2, x2, #3
    bl      sys_write_all
    mov     x0, x22
    bl      sys_close

.Ldump_outids_chk:
    ldr     x0, [x21, #CTX_OUT_IDS_PATH]
    cbz     x0, .Lemit_out
    bl      sys_open_trunc_w
    cmp     x0, #0
    b.lt    .Lerr_io
    mov     x22, x0
    ldr     x1, [x21, #CTX_OUT_IDS_BUF]
    ldr     x2, [x21, #CTX_GEN_COUNT]
    lsl     x2, x2, #2
    bl      sys_write_all
    mov     x0, x22
    bl      sys_close

.Lemit_out:
    mov     x0, x21
    bl      emit_json_result

    mov     x0, #0
    bl      sys_exit

.Lerr_args:
    mov     x0, #2
    adrp    x1, .Lmsg_args
    add     x1, x1, :lo12:.Lmsg_args
    bl      write_cstr
    mov     x0, #2
    bl      sys_exit

.Lerr_store:
    mov     x0, #2
    adrp    x1, .Lmsg_store
    add     x1, x1, :lo12:.Lmsg_store
    bl      write_cstr
    mov     x0, #2
    bl      sys_exit

.Lerr_tokens:
    mov     x0, #2
    adrp    x1, .Lmsg_tokens
    add     x1, x1, :lo12:.Lmsg_tokens
    bl      write_cstr
    mov     x0, #2
    bl      sys_exit

.Lerr_mem:
    mov     x0, #2
    adrp    x1, .Lmsg_mem
    add     x1, x1, :lo12:.Lmsg_mem
    bl      write_cstr
    mov     x0, #3
    bl      sys_exit

.Lerr_io:
    mov     x0, #2
    adrp    x1, .Lmsg_io
    add     x1, x1, :lo12:.Lmsg_io
    bl      write_cstr
    mov     x0, #4
    bl      sys_exit

.Lerr_run:
    mov     x0, #2
    adrp    x1, .Lmsg_run
    add     x1, x1, :lo12:.Lmsg_run
    bl      write_cstr
    mov     x0, #5
    bl      sys_exit

    .section .rodata
.Lopt_store:    .asciz "--store"
.Lopt_tokfile:  .asciz "--tokens-file"
.Lopt_tokens:   .asciz "--tokens"
.Lopt_grid:     .asciz "--grid-side"
.Lopt_loops:    .asciz "--loops"
.Lopt_maxnew:   .asciz "--max-new"
.Lopt_noearly:  .asciz "--no-early-stop"
.Lopt_logits:   .asciz "--dump-logits"
.Lopt_trace:    .asciz "--trace-frames"
.Lopt_tstride:  .asciz "--trace-stride"
.Lopt_outids:   .asciz "--out-ids-file"

.Ljs_open:      .asciz "{\"status\":\"ok\",\"engine\":\"substrate-wsp-arm64\",\"n_input_tokens\":"
.Ljs_lb:        .asciz ",\"loops_budget\":"
.Ljs_le:        .asciz ",\"loops_executed\":"
.Ljs_es:        .asciz ",\"early_stopped\":"
.Ljs_gs:        .asciz ",\"grid_side\":"
.Ljs_kv:        .asciz ",\"use_kv_cache\":"
.Ljs_gc:        .asciz ",\"generated_count\":"
.Ljs_ns:        .asciz ",\"elapsed_ns\":"
.Ljs_ids:       .asciz ",\"out_ids\":["
.Ljs_comma:     .asciz ","
.Ljs_end_arr:   .asciz "]}\n"
.Ljs_end_obj:   .asciz "}\n"

.Lmsg_args:     .asciz "error: usage: wsp-pi5 --store <file.wsp> (--tokens-file <u32.bin> | --tokens <csv>) [--grid-side S] [--loops R] [--max-new M] [--no-early-stop] [--dump-logits f64] [--trace-frames bin] [--trace-stride K] [--out-ids-file u32]\n"
.Lmsg_store:    .asciz "error: failed to open or validate SUBWSP1 store\n"
.Lmsg_tokens:   .asciz "error: failed to load or validate input tokens\n"
.Lmsg_mem:      .asciz "error: workspace allocation failed\n"
.Lmsg_io:       .asciz "error: failed to open output file\n"
.Lmsg_run:      .asciz "error: runtime execution failed (index out of range)\n"

    .bss
    .balign 64
    .global g_ctx
g_ctx:
    .skip   CTX_SIZEOF
