// Freestanding Linux AArch64 entry point (_start), workspace allocator, 43-layer
// INTELLECT-4 transformer forward loop, CLI one-shot runner, and persistent
// Unix domain socket / stdin-stdout pipe token-ID server.

.include "constants.inc"

    .text

// ============================================================================
// int64_t engine_alloc_workspace(void *ctx x0, uint32_t max_seq w1, uint32_t kv_is_f16 w2)
// ============================================================================
    .global engine_alloc_workspace
engine_alloc_workspace:
    stp     x19, x20, [sp, #-64]!
    stp     x21, x22, [sp, #16]
    stp     x23, x30, [sp, #32]
    str     d8,       [sp, #48]

    mov     x19, x0                 // ctx
    // Round max_seq up to multiple of 128, minimum 256
    cmp     w1, #256
    mov     w3, #256
    csel    w1, w3, w1, lo
    add     w1, w1, #127
    bic     w20, w1, #127           // max_seq
    str     w20, [x19, #CTX_MAX_SEQ]
    str     wzr, [x19, #CTX_CUR_POS]
    str     w2,  [x19, #CTX_KV_IS_F16]

    // elem_bytes = kv_is_f16 ? 2 : 4
    cmp     w2, #0
    mov     x21, #2
    mov     x3, #4
    csel    x21, x21, x3, ne        // elem_bytes

    ldr     w4, [x19, #CTX_N_LAYERS]
    ldr     w5, [x19, #CTX_SLIDING_WIN]
    ldr     w6, [x19, #CTX_HEAD_DIM]
    ldr     w7, [x19, #CTX_IDX_HEAD_DIM]
    lsr     w8, w20, #2             // max_csa = max_seq / 4
    lsr     w9, w20, #7             // max_hca = max_seq / 128 (>= 2)

    // Compute 64B-aligned offsets inside KV + compressor state blob
    mov     x10, #0
    str     x10, [x19, #CTX_KV_RAW_OFF]
    umull   x11, w4, w5
    mul     x11, x11, x6
    mul     x11, x11, x21
    add     x10, x10, x11
    add     x10, x10, #63
    bic     x10, x10, #63

    str     x10, [x19, #CTX_KV_CSA_OFF]
    umull   x11, w4, w8
    mul     x11, x11, x6
    mul     x11, x11, x21
    add     x10, x10, x11
    add     x10, x10, #63
    bic     x10, x10, #63

    str     x10, [x19, #CTX_KV_HCA_OFF]
    umull   x11, w4, w9
    mul     x11, x11, x6
    mul     x11, x11, x21
    add     x10, x10, x11
    add     x10, x10, #63
    bic     x10, x10, #63

    str     x10, [x19, #CTX_KV_LID_OFF]
    umull   x11, w4, w8
    mul     x11, x11, x7
    mul     x11, x11, x21
    add     x10, x10, x11
    add     x10, x10, #63
    bic     x10, x10, #63

    // F32 staging buffers:
    // st_csa_{kv,sc}: n_layers * 8 * (2 * head_dim) * 4 = n_layers * head_dim * 64
    uxtw    x11, w4
    mul     x11, x11, x6
    lsl     x11, x11, #6
    str     x10, [x19, #CTX_ST_CSA_KV_OFF]
    add     x10, x10, x11
    str     x10, [x19, #CTX_ST_CSA_SC_OFF]
    add     x10, x10, x11

    // st_lid_{kv,sc}: n_layers * 8 * (2 * idx_dim) * 4 = n_layers * idx_dim * 64
    uxtw    x11, w4
    mul     x11, x11, x7
    lsl     x11, x11, #6
    str     x10, [x19, #CTX_ST_LID_KV_OFF]
    add     x10, x10, x11
    str     x10, [x19, #CTX_ST_LID_SC_OFF]
    add     x10, x10, x11

    // st_hca_{kv,sc}: n_layers * 128 * head_dim * 4 = n_layers * head_dim * 512
    uxtw    x11, w4
    mul     x11, x11, x6
    lsl     x11, x11, #9
    str     x10, [x19, #CTX_ST_HCA_KV_OFF]
    add     x10, x10, x11
    str     x10, [x19, #CTX_ST_HCA_SC_OFF]
    add     x10, x10, x11

    add     x10, x10, #4095
    bic     x10, x10, #4095
    str     x10, [x19, #CTX_KV_BLOB_BYTES]

    mov     x0, x10
    bl      sys_mmap_anon
    cmn     x0, #4095
    b.hi    .Leaw_err
    str     x0, [x19, #CTX_KV_BLOB_PTR]

    // Compute activation workspace arena size generously (all 64B aligned)
    ldr     w4, [x19, #CTX_N_EMBD]
    ldr     w5, [x19, #CTX_N_HEADS]
    ldr     w6, [x19, #CTX_HEAD_DIM]
    ldr     w7, [x19, #CTX_VOCAB_SIZE]
    ldr     w8, [x19, #CTX_MOE_INTER]
    ldr     w9, [x19, #CTX_N_SHARED_EXP]
    cmp     w9, #1
    csel    w9, w9, wzr, hi
    cbnz    w9, .Leaw_sh
    mov     w9, #1
.Leaw_sh:
    mul     w8, w8, w9              // max_moe_inter

    lsl     w10, w4, #2             // 4 * n_embd
    mul     w11, w5, w6             // n_heads * head_dim
    cmp     w10, w11
    csel    w12, w10, w11, hi
    cmp     w12, w8
    csel    w12, w12, w8, hi        // max_act_dim for Q8_0 / Q8_K scratch
    uxtw    x22, w12

    // Sum sub-buffer sizes:
    // One 4-stream slot per position + shared cur, sub_out and norm (16*n_embd each)
    // + hc_post (64) + hc_comb (64) + q8_0_scratch + q8_K_scratch + logits (4*vocab)
    // + rope_main (256) + rope_comp (256) + attn_scratch + moe_scratch
    lsl     x10, x4, #4             // 4 * n_embd * sizeof(float)
    add     x10, x10, #63
    bic     x10, x10, #63
    add     x13, x10, x10, lsl #1   // cur, sub_out and norm
    ldr     w11, [x19, #CTX_PREFILL_BATCH]
    cmp     w11, #1
    b.eq    .Leaw_stride
    // Reserve space after each position's streams to transpose observed
    // expert IDs back into the public token-major route order.
    ldr     w12, [x19, #CTX_N_LAYERS]
    ldr     w14, [x19, #CTX_N_EXP_USED]
    umull   x12, w12, w14
    add     x10, x10, x12, lsl #2
    add     x10, x10, #63
    bic     x10, x10, #63
.Leaw_stride:
    str     x10, [x19, #CTX_PREFILL_STRIDE]
    madd    x13, x10, x11, x13
    add     x13, x13, #1024         // hc_post + hc_comb + rope_main + rope_comp + padding
    add     x14, x22, #256
    lsl     x14, x14, #2            // > q8_0 + q8_K scratch combined
    add     x13, x13, x14
    uxtw    x14, w7
    add     x13, x13, x14, lsl #2   // logits

    // attn_scratch: (q_lora + 2*n_heads*head_dim + 2*head_dim + (sliding_win + max_seq)*head_dim
    //                + idx_heads*idx_dim + max_seq*4 + 4096) * 4
    ldr     w14, [x19, #CTX_SLIDING_WIN]
    add     w14, w14, w20           // sliding_win + max_seq
    add     w14, w14, w5, lsl #1
    add     w14, w14, #16
    umull   x14, w14, w6            // * head_dim
    ldr     w15, [x19, #CTX_IDX_N_HEADS]
    ldr     w16, [x19, #CTX_IDX_HEAD_DIM]
    umaddl  x14, w15, w16, x14
    add     x14, x14, x20, lsl #2
    add     x14, x14, #8192
    lsl     x23, x14, #2            // attn_scratch_bytes

    // moe_scratch: (2*n_routed_exp + 4*max_moe_inter + 2*n_embd + 1024) * 4
    ldr     w15, [x19, #CTX_N_ROUTED_EXP]
    lsl     w15, w15, #1
    add     w15, w15, w8, lsl #2
    add     w15, w15, w4, lsl #1
    add     w15, w15, #1024
    uxtw    x15, w15
    lsl     x15, x15, #2            // moe_scratch_bytes

    add     x0, x13, x23
    add     x0, x0, x15
    add     x0, x0, #4095
    bic     x0, x0, #4095
    str     x0, [x19, #CTX_WORK_BYTES]
    bl      sys_mmap_anon
    cmn     x0, #4095
    b.hi    .Leaw_err
    str     x0, [x19, #CTX_WORK_PTR]

    // Carve pointers sequentially (64-byte aligned)
    mov     x9, x0
    ldr     w4, [x19, #CTX_N_EMBD]
    uxtw    x10, w4
    lsl     x10, x10, #4            // 16 * n_embd (4 streams * n_embd * 4 B)
    add     x10, x10, #63
    bic     x10, x10, #63

    str     x9, [x19, #CTX_STREAMS_PTR]
    ldr     x11, [x19, #CTX_PREFILL_STRIDE]
    ldr     w12, [x19, #CTX_PREFILL_BATCH]
    madd    x9, x11, x12, x9
    str     x9, [x19, #CTX_CUR_PTR]
    add x9, x9, x10
    str     x9, [x19, #CTX_SUB_OUT_PTR]
    add x9, x9, x10
    str     x9, [x19, #CTX_NORM_PTR]
    add x9, x9, x10
    str     x9, [x19, #CTX_HC_POST_PTR]
    add x9, x9, #64
    str     x9, [x19, #CTX_HC_COMB_PTR]
    add x9, x9, #64

    // q8_0_scratch: ((max_act_dim + 31)/32) * 34, aligned to 64
    add     x11, x22, #31
    lsr     x11, x11, #5
    mov     x12, #34
    mul     x11, x11, x12
    add     x11, x11, #63
    bic     x11, x11, #63
    str     x9, [x19, #CTX_Q8_0_SCRATCH_PTR]
    add x9, x9, x11

    // q8_K_scratch: ((max_act_dim + 255)/256 + 1) * 292, aligned to 64
    add     x11, x22, #255
    lsr     x11, x11, #8
    add     x11, x11, #1
    mov     x12, #292
    mul     x11, x11, x12
    add     x11, x11, #63
    bic     x11, x11, #63
    str     x9, [x19, #CTX_Q8_K_SCRATCH_PTR]
    add x9, x9, x11

    ldr     w7, [x19, #CTX_VOCAB_SIZE]
    uxtw    x11, w7
    lsl     x11, x11, #2
    add     x11, x11, #63
    bic     x11, x11, #63
    str     x9, [x19, #CTX_LOGITS_PTR]
    add x9, x9, x11

    str     x9, [x19, #CTX_ROPE_MAIN_PTR]
    add x9, x9, #256
    str     x9, [x19, #CTX_ROPE_COMP_PTR]
    add x9, x9, #256
    str     x9, [x19, #CTX_ATTN_SCRATCH_PTR]
    add     x23, x23, #63
    bic     x23, x23, #63
    add     x9, x9, x23
    str     x9, [x19, #CTX_MOE_SCRATCH_PTR]

    // Prepare main and compressed RoPE recurrence parameters
    ldr     x20, [x19, #CTX_RESIDENT_BASE]
    ldr     x0,  [x19, #CTX_ROPE_MAIN_PTR]
    ldr     w1,  [x19, #CTX_ROPE_DIM]
    ldr     w2,  [x19, #CTX_N_CTX_ORIG]
    ldr     s0,  [x20, #ST_HDR_ROPE_BASE]
    fmov    s1,  #1.0
    fmov    s2,  wzr
    fmov    s3,  wzr
    fmov    s4,  wzr
    bl      init_yarn_params

    ldr     x20, [x19, #CTX_RESIDENT_BASE]
    ldr     x0,  [x19, #CTX_ROPE_COMP_PTR]
    ldr     w1,  [x19, #CTX_ROPE_DIM]
    ldr     w2,  [x19, #CTX_N_CTX_ORIG]
    ldr     s0,  [x20, #ST_HDR_COMP_ROPE_BASE]
    ldr     s1,  [x20, #ST_HDR_ROPE_SCALE]
    ldr     s2,  [x20, #ST_HDR_YARN_BETA_FAST]
    ldr     s3,  [x20, #ST_HDR_YARN_BETA_SLOW]
    ldr     s4,  [x20, #ST_HDR_YARN_EXT_FAC]
    bl      init_yarn_params

    mov     x0, #0
    b       .Leaw_ret
.Leaw_err:
    mov     x0, #-12
.Leaw_ret:
    ldr     d8,       [sp, #48]
    ldp     x23, x30, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #64
    ret

// ============================================================================
// void engine_reset_kv(void *ctx x0)
// ============================================================================
    .global engine_reset_kv
engine_reset_kv:
    str     wzr, [x0, #CTX_CUR_POS]
    ldr     x1,  [x0, #CTX_KV_BLOB_BYTES]
    ldr     x0,  [x0, #CTX_KV_BLOB_PTR]
    b       mem_zero

// ============================================================================
// int64_t engine_forward_token(void *ctx x0, uint32_t token_id w1, uint32_t batch_n w2,
//                              uint32_t tok_off w3, uint32_t compute_logits w4)
// ============================================================================
    .global engine_forward_token
engine_forward_token:
    // Keep the scalar entry point for autoregressive decode.
    stp     x1, x30, [sp, #-16]!
    mov     x1, sp
    mov     w5, #1
    bl      engine_forward_chunk
    ldp     x1, x30, [sp], #16
    ret

// x1 = first token ID pointer, w2 = full prompt length, w3 = prompt offset,
// w4 = compute last logits, w5 = number of positions (1..CTX_PREFILL_BATCH).
// Each layer sees positions in causal order. Only the four residual streams
// must survive between layers. Attention and FFN scratch can still be reused.
engine_forward_chunk:
    stp     x19, x20, [sp, #-96]!
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    stp     x25, x26, [sp, #48]
    stp     x27, x28, [sp, #64]
    str     x30,      [sp, #80]

    mov     x19, x0                 // ctx
    mov     x20, x1                 // first token ID in chunk
    mov     w21, w2                 // batch_n
    mov     w22, w3                 // tok_off
    mov     w23, w4                 // compute_logits

    str     w5, [x19, #CTX_CHUNK_LEN]
    ldr     w24, [x19, #CTX_CUR_POS]
    ldr     w9,  [x19, #CTX_MAX_SEQ]
    add     x10, x24, w5, uxtw
    cmp     x10, x9
    b.hi    .Left_err_seq

    // Validate and embed the complete chunk before touching any KV state.
    mov     w28, #0
.Left_embed:
    ldr     w9, [x19, #CTX_VOCAB_SIZE]
    ldr     w10, [x20, x28, lsl #2]
    cmp     w10, w9
    b.hs    .Left_err_tok
    ldr     x9, [x19, #CTX_WORK_PTR]
    ldr     x10, [x19, #CTX_PREFILL_STRIDE]
    madd    x9, x28, x10, x9
    str     x9, [x19, #CTX_STREAMS_PTR]

    // 1. Token embedding lookup -> stream[0], then broadcast to streams[1..3]
    mov     x0, x19
    mov     w1, #GSLOT_TOKEN_EMBD
    bl      store_get_global_ptr
    mov     w12, w1                 // embd_dtype
    ldr     w9, [x19, #CTX_VOCAB_SIZE]
    uxtw    x9, w9
    udiv    x10, x2, x9
    ldr     w11, [x20, x28, lsl #2]
    madd    x1, x11, x10, x0
    mov     w2, w12
    ldr     x0, [x19, #CTX_STREAMS_PTR]
    ldr     w3, [x19, #CTX_N_EMBD]
    bl      dequant_row_any

    // Broadcast stream[0] into stream[1], stream[2], stream[3]
    ldr     x25, [x19, #CTX_STREAMS_PTR]
    ldr     w9,  [x19, #CTX_N_EMBD]
    uxtw    x26, w9
    lsl     x26, x26, #2            // stream_bytes = n_embd * 4

    add     x0, x25, x26
    mov     x1, x25
    mov     x2, x26
    bl      mem_copy

    add     x0, x25, x26, lsl #1
    mov     x1, x25
    mov     x2, x26
    bl      mem_copy

    add     x0, x25, x26, lsl #1
    add     x0, x0, x26
    mov     x1, x25
    mov     x2, x26
    bl      mem_copy

    add     w28, w28, #1
    ldr     w9, [x19, #CTX_CHUNK_LEN]
    cmp     w28, w9
    b.lo    .Left_embed

    // 2. Keep this layer's experts hot in the LRU across adjacent positions.
    mov     w25, #0                 // il = 0
.Left_layer_lp:
    ldr     w9, [x19, #CTX_N_LAYERS]
    cmp     w25, w9
    b.hs    .Left_after_layers
    mov     w28, #0
.Left_position:
    ldr     x9, [x19, #CTX_WORK_PTR]
    ldr     x10, [x19, #CTX_PREFILL_STRIDE]
    madd    x9, x28, x10, x9
    str     x9, [x19, #CTX_STREAMS_PTR]

    // ---- Attention sub-layer: hc_pre -> attention_layer_forward -> hc_post ----
    mov     x0, x19
    mov     w1, w25
    mov     w2, #LSLOT_HC_ATTN_FN
    bl      store_get_layer_ptr
    mov     x26, x0                 // fn_w
    mov     w27, w1                 // fn_dtype

    mov     x0, x19
    mov     w1, w25
    mov     w2, #LSLOT_HC_ATTN_BASE
    bl      store_get_layer_ptr
    sub     sp, sp, #16
    str     x0, [sp]                // save base_f32

    mov     x0, x19
    mov     w1, w25
    mov     w2, #LSLOT_HC_ATTN_SCALE
    bl      store_get_layer_ptr
    mov     x7, x0                  // scale_f32
    ldr     x6, [sp], #16           // base_f32

    sub     sp, sp, #48
    ldr     w9, [x19, #CTX_N_EMBD]
    str x9, [sp, #0]
    ldr     w9, [x19, #CTX_HC_SINKHORN]
    str x9, [sp, #8]
    ldr     x9, [x19, #CTX_NORM_PTR]
    str x9, [sp, #16]
    ldr     x9, [x19, #CTX_Q8_0_SCRATCH_PTR]
    str x9, [sp, #24]
    ldr     x9, [x19, #CTX_Q8_K_SCRATCH_PTR]
    str x9, [sp, #32]

    ldr     x0, [x19, #CTX_CUR_PTR]
    ldr     x1, [x19, #CTX_HC_POST_PTR]
    ldr     x2, [x19, #CTX_HC_COMB_PTR]
    ldr     x3, [x19, #CTX_STREAMS_PTR]
    mov     x4, x26
    mov     w5, w27
    ldr     s0, [x19, #CTX_RMS_EPS]
    ldr     s1, [x19, #CTX_HC_EPS]
    bl      hc_pre_4_f32
    add     sp, sp, #48

    mov     x0, x19
    mov     w1, w25
    add     w2, w24, w28            // absolute KV position, including restored prefix
    bl      attention_layer_forward
    cmp     x0, #0
    b.lt    .Left_ret

    ldr     x0, [x19, #CTX_STREAMS_PTR]
    ldr     x1, [x19, #CTX_SUB_OUT_PTR]
    ldr     x2, [x19, #CTX_HC_POST_PTR]
    ldr     x3, [x19, #CTX_HC_COMB_PTR]
    ldr     w4, [x19, #CTX_N_EMBD]
    bl      hc_post_4_f32

    // ---- MoE FFN sub-layer: hc_pre -> ffn_moe_layer_forward -> hc_post ----
    mov     x0, x19
    mov     w1, w25
    mov     w2, #LSLOT_HC_FFN_FN
    bl      store_get_layer_ptr
    mov     x26, x0
    mov     w27, w1

    mov     x0, x19
    mov     w1, w25
    mov     w2, #LSLOT_HC_FFN_BASE
    bl      store_get_layer_ptr
    sub     sp, sp, #16
    str     x0, [sp]

    mov     x0, x19
    mov     w1, w25
    mov     w2, #LSLOT_HC_FFN_SCALE
    bl      store_get_layer_ptr
    mov     x7, x0
    ldr     x6, [sp], #16

    sub     sp, sp, #48
    ldr     w9, [x19, #CTX_N_EMBD]
    str x9, [sp, #0]
    ldr     w9, [x19, #CTX_HC_SINKHORN]
    str x9, [sp, #8]
    ldr     x9, [x19, #CTX_NORM_PTR]
    str x9, [sp, #16]
    ldr     x9, [x19, #CTX_Q8_0_SCRATCH_PTR]
    str x9, [sp, #24]
    ldr     x9, [x19, #CTX_Q8_K_SCRATCH_PTR]
    str x9, [sp, #32]

    ldr     x0, [x19, #CTX_CUR_PTR]
    ldr     x1, [x19, #CTX_HC_POST_PTR]
    ldr     x2, [x19, #CTX_HC_COMB_PTR]
    ldr     x3, [x19, #CTX_STREAMS_PTR]
    mov     x4, x26
    mov     w5, w27
    ldr     s0, [x19, #CTX_RMS_EPS]
    ldr     s1, [x19, #CTX_HC_EPS]
    bl      hc_pre_4_f32
    add     sp, sp, #48

    mov     x0, x19
    mov     w1, w25
    ldr     w2, [x20, x28, lsl #2]  // token_id
    mov     w3, w21                 // batch_n
    add     w4, w22, w28            // tok_off
    bl      ffn_moe_layer_forward
    cmp     x0, #0
    b.lt    .Left_ret

    ldr     x0, [x19, #CTX_STREAMS_PTR]
    ldr     x1, [x19, #CTX_SUB_OUT_PTR]
    ldr     x2, [x19, #CTX_HC_POST_PTR]
    ldr     x3, [x19, #CTX_HC_COMB_PTR]
    ldr     w4, [x19, #CTX_N_EMBD]
    bl      hc_post_4_f32

    add     w28, w28, #1
    ldr     w9, [x19, #CTX_CHUNK_LEN]
    cmp     w28, w9
    b.lo    .Left_position
    add     w25, w25, #1
    b       .Left_layer_lp

.Left_after_layers:
    // CTX_STREAMS_PTR still names the final position for the output head.
    mov     x0, x19
    mov     w1, w21
    mov     w2, w22
    bl      router_flush_chunk
    ldr     w9, [x19, #CTX_CHUNK_LEN]
    add     w24, w24, w9
    str     w24, [x19, #CTX_CUR_POS]

    cbz     w23, .Left_ok

    // 3. Final output head: hc_head_4_f32 -> output_norm -> output @ cur -> CTX_LOGITS_PTR
    mov     x0, x19
    mov     w1, #GSLOT_OUT_HC_FN
    bl      store_get_global_ptr
    mov     x26, x0
    mov     w27, w1

    mov     x0, x19
    mov     w1, #GSLOT_OUT_HC_BASE
    bl      store_get_global_ptr
    mov     x25, x0

    mov     x0, x19
    mov     w1, #GSLOT_OUT_HC_SCALE
    bl      store_get_global_ptr
    mov     x5, x0

    sub     sp, sp, #16
    ldr     x9, [x19, #CTX_Q8_0_SCRATCH_PTR]
    str x9, [sp, #0]
    ldr     x9, [x19, #CTX_Q8_K_SCRATCH_PTR]
    str x9, [sp, #8]
    ldr     x0, [x19, #CTX_CUR_PTR]
    ldr     x1, [x19, #CTX_STREAMS_PTR]
    mov     x2, x26
    mov     w3, w27
    mov     x4, x25
    ldr     w6, [x19, #CTX_N_EMBD]
    ldr     x7, [x19, #CTX_NORM_PTR]
    ldr     s0, [x19, #CTX_RMS_EPS]
    ldr     s1, [x19, #CTX_HC_EPS]
    bl      hc_head_4_f32
    add     sp, sp, #16

    mov     x0, x19
    mov     w1, #GSLOT_OUTPUT_NORM
    bl      store_get_global_ptr
    mov     x2, x0
    ldr     x0, [x19, #CTX_NORM_PTR]
    ldr     x1, [x19, #CTX_CUR_PTR]
    ldr     w3, [x19, #CTX_N_EMBD]
    ldr     s0, [x19, #CTX_RMS_EPS]
    bl      rmsnorm_f32

    mov     x0, x19
    mov     w1, #GSLOT_OUTPUT
    bl      store_get_global_ptr
    mov     w2, w1
    mov     x1, x0
    ldr     x0, [x19, #CTX_LOGITS_PTR]
    ldr     x3, [x19, #CTX_NORM_PTR]
    ldr     x4, [x19, #CTX_Q8_0_SCRATCH_PTR]
    ldr     x5, [x19, #CTX_Q8_K_SCRATCH_PTR]
    ldr     w6, [x19, #CTX_N_EMBD]
    ldr     w7, [x19, #CTX_VOCAB_SIZE]
    bl      gemv_dispatch

.Left_ok:
    mov     x0, #0
    b       .Left_ret
.Left_err_seq:
    mov     x0, #-75                // -EOVERFLOW
    b       .Left_ret
.Left_err_tok:
    mov     x0, #-22                // -EINVAL
.Left_ret:
    ldr     x9, [x19, #CTX_WORK_PTR]
    str     x9, [x19, #CTX_STREAMS_PTR]
    ldr     x30,      [sp, #80]
    ldp     x27, x28, [sp, #64]
    ldp     x25, x26, [sp, #48]
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #96
    ret

// ============================================================================
// int64_t engine_generate(
//     void *ctx x0,
//     const int32_t *prompt_ids x1,
//     uint32_t n_prompt w2,
//     uint32_t n_predict w3,
//     int32_t *gen_out x4,
//     const char *dump_logits_path_or_null x5,
//     uint64_t *timings_ns_out x6  // [2]: [0]=prompt_ns, [1]=gen_ns (may be NULL)
// ) -> returns n_generated (>= 0) or negative error
// ============================================================================
    .global engine_generate
engine_generate:
    cbz     w2, .Legen_einval
    stp     x19, x20, [sp, #-96]!
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    stp     x25, x26, [sp, #48]
    stp     x27, x28, [sp, #64]
    str     x30,      [sp, #80]

    mov     x19, x0                 // ctx
    mov     x20, x1                 // prompt_ids
    mov     w21, w2                 // n_prompt
    mov     w22, w3                 // n_predict
    mov     x23, x4                 // gen_out
    mov     x24, x5                 // dump_logits_path
    mov     x25, x6                 // timings_ns_out

    bl      sys_clock_monotonic_ns
    mov     x26, x0                 // t0

    mov     w27, #0                 // i = 0..n_prompt-1
.Legen_prefill:
    cmp     w27, w21
    b.hs    .Legen_prefill_done

    ldr     w28, [x19, #CTX_PREFILL_BATCH]
    sub     w9, w21, w27
    cmp     w28, w9
    csel    w28, w28, w9, lo        // chunk = min(configured, remaining)
    add     w9, w27, w28
    cmp     w9, w21
    cset    w4, eq                  // output head only for the final prompt chunk
    mov     w10, #-1
    b.eq    .Legen_do_pf
    // Serial prefill retains its hash lookahead. With layer-major chunks
    // adjacent tokens already follow each other at the same layer.
    cmp     w28, #1
    b.ne    .Legen_do_pf
    ldr     w10, [x20, w9, uxtw #2]
.Legen_do_pf:
    str     w10, [x19, #CTX_NEXT_TOKEN_HINT]
    mov     x0, x19
    add     x1, x20, x27, lsl #2
    mov     w2, w21
    mov     w3, w27
    mov     w5, w28
    bl      engine_forward_chunk
    cmp     x0, #0
    b.lt    .Legen_ret

    add     w27, w27, w28
    b       .Legen_prefill

.Legen_prefill_done:
    bl      sys_clock_monotonic_ns
    sub     x9, x0, x26             // prompt_ns
    mov     x26, x0                 // t1
    cbz     x25, .Legen_dump_check
    str     x9, [x25, #0]

.Legen_dump_check:
    cbz     x24, .Legen_decode_init
    mov     x0, x24
    bl      sys_open_trunc_rw
    cmp     x0, #0
    b.lt    .Legen_ret
    mov     x27, x0
    ldr     x1, [x19, #CTX_LOGITS_PTR]
    ldr     w2, [x19, #CTX_VOCAB_SIZE]
    lsl     x2, x2, #2
    bl      sys_write_all
    mov     x28, x0
    mov     x0, x27
    bl      sys_close
    cmp     x28, #0
    mov     x0, x28
    b.lt    .Legen_ret

.Legen_decode_init:
    mov     w27, #0                 // n_gen = 0
    cbz     w22, .Legen_finish

    ldr     x0, [x19, #CTX_LOGITS_PTR]
    ldr     w1, [x19, #CTX_VOCAB_SIZE]
    bl      argmax_f32
    mov     w28, w0                 // cur sampled token
    str     w28, [x23, #0]
    mov     w27, #1

.Legen_decode_lp:
    cmp     w27, w22
    b.hs    .Legen_finish

    ldr     w9, [x19, #CTX_STOP_ON_EOS]
    cbz     w9, .Legen_step
    mov     x0, x19
    mov     w1, w28
    bl      is_eos_token
    cbnz    w0, .Legen_finish

.Legen_step:
    mov     w9, #-1
    str     w9, [x19, #CTX_NEXT_TOKEN_HINT]
    mov     x0, x19
    mov     w1, w28
    mov     w2, #1
    mov     w3, #0
    mov     w4, #1
    bl      engine_forward_token
    cmp     x0, #0
    b.lt    .Legen_ret

    ldr     x0, [x19, #CTX_LOGITS_PTR]
    ldr     w1, [x19, #CTX_VOCAB_SIZE]
    bl      argmax_f32
    mov     w28, w0
    str     w28, [x23, w27, uxtw #2]
    add     w27, w27, #1

    ldr     w9, [x19, #CTX_STOP_ON_EOS]
    cbz     w9, .Legen_decode_lp
    mov     x0, x19
    mov     w1, w28
    bl      is_eos_token
    cbnz    w0, .Legen_finish
    b       .Legen_decode_lp

.Legen_finish:
    bl      sys_clock_monotonic_ns
    sub     x9, x0, x26             // gen_ns
    cbz     x25, .Legen_ok
    str     x9, [x25, #8]

.Legen_ok:
    uxtw    x0, w27
.Legen_ret:
    ldr     x30,      [sp, #80]
    ldp     x27, x28, [sp, #64]
    ldp     x25, x26, [sp, #48]
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #96
    ret
.Legen_einval:
    mov     x0, #-22
    ret

// ============================================================================
// Output formatting helpers for JSON and line protocol
// ============================================================================
write_cstr:
    // x0 = fd, x1 = NUL-terminated string
    stp     x19, x20, [sp, #-32]!
    str     x30, [sp, #16]
    mov     x19, x0
    mov     x20, x1
    mov     x0, x1
    bl      str_len
    mov     x2, x0
    mov     x0, x19
    mov     x1, x20
    bl      sys_write_all
    ldr     x30, [sp, #16]
    ldp     x19, x20, [sp], #32
    ret

write_u64_fd:
    // x0 = fd, x1 = uint64 val
    stp     x19, x30, [sp, #-48]!
    mov     x19, x0
    mov     x0, x1
    add     x1, sp, #16
    bl      u64_to_dec
    mov     x2, x0
    mov     x0, x19
    add     x1, sp, #16
    bl      sys_write_all
    ldp     x19, x30, [sp], #48
    ret

write_i32_array_fd:
    // x0 = fd, x1 = const int32 *arr, w2 = count, w3 = sep_char (e.g. ',' or ' ')
    stp     x19, x20, [sp, #-64]!
    stp     x21, x22, [sp, #16]
    stp     x23, x30, [sp, #32]
    mov     x19, x0
    mov     x20, x1
    mov     w21, w2
    mov     w22, w3
    mov     w23, #0
.Lwia_lp:
    cmp     w23, w21
    b.hs    .Lwia_done
    cbz     w23, .Lwia_num
    strb    w22, [sp, #48]
    mov     x0, x19
    add     x1, sp, #48
    mov     x2, #1
    bl      sys_write_all
.Lwia_num:
    ldrsw   x0, [x20, w23, uxtw #2]
    add     x1, sp, #48
    bl      i64_to_dec
    mov     x2, x0
    mov     x0, x19
    add     x1, sp, #48
    bl      sys_write_all
    add     w23, w23, #1
    b       .Lwia_lp
.Lwia_done:
    ldp     x23, x30, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #64
    ret

// ============================================================================
// Persistent session command loop on (in_fd x0, out_fd x1)
// Returns: 0 on EOF (client closed), 1 on explicit QUIT command
// Commands:
//   GEN <max_new> <id0,id1,...>         -> "OK <g0,g1,...>\n"
//   WARM <l0>:<e0>[,<l1>:<e1>...]       -> "OK <loaded_count>\n"
//   PIN <l0>:<e0>[,<l1>:<e1>...]        -> "OK <pinned_count>\n"
//   UNPIN_ALL                           -> "OK 0\n"
//   DUMP_LOGITS <path>                  -> "OK\n"
//   RESET                               -> "OK\n"
//   SAVE_KV <path>                      -> "OK\n"
//   LOAD_KV <path>                      -> "OK <cur_pos>\n"
//   STATS                               -> "OK hits=... misses=... evictions=... bytes_read=... prefetches=... pos=... io_mode=... pinned=... warmed=...\n"
//   QUIT                                -> "OK\n" (terminates server)
// ============================================================================
serve_stream_session:
    stp     x19, x20, [sp, #-48]!
    stp     x21, x22, [sp, #16]
    str     x30,      [sp, #32]
    mov     x19, x0                 // in_fd
    mov     x20, x1                 // out_fd
    adrp    x21, g_ctx
    add     x21, x21, :lo12:g_ctx

.Lsss_next_cmd:
    mov     x0, x19
    adrp    x1, g_line_buf
    add     x1, x1, :lo12:g_line_buf
    mov     x2, #32768
    bl      sys_read_line
    cmp     x0, #0
    b.lt    .Lsss_eof
    cbz     x0, .Lsss_next_cmd      // ignore blank lines

    adrp    x22, g_line_buf
    add     x22, x22, :lo12:g_line_buf

    // QUIT
    mov     x0, x22
    adrp    x1, .Ls_cmd_quit
    add     x1, x1, :lo12:.Ls_cmd_quit
    bl      str_eq
    cbnz    x0, .Lsss_do_quit

    // RESET
    mov     x0, x22
    adrp    x1, .Ls_cmd_reset
    add     x1, x1, :lo12:.Ls_cmd_reset
    bl      str_eq
    cbnz    x0, .Lsss_do_reset

    // STATS
    mov     x0, x22
    adrp    x1, .Ls_cmd_stats
    add     x1, x1, :lo12:.Ls_cmd_stats
    bl      str_eq
    cbnz    x0, .Lsss_do_stats

    // UNPIN_ALL
    mov     x0, x22
    adrp    x1, .Ls_cmd_unpin_all
    add     x1, x1, :lo12:.Ls_cmd_unpin_all
    bl      str_eq
    cbnz    x0, .Lsss_do_unpin_all

    // WARM <l>:<e>[,...]
    mov     x0, x22
    adrp    x1, .Ls_cmd_warm
    add     x1, x1, :lo12:.Ls_cmd_warm
    bl      str_starts_with
    cbnz    x0, .Lsss_do_warm

    // PIN <l>:<e>[,...]
    mov     x0, x22
    adrp    x1, .Ls_cmd_pin
    add     x1, x1, :lo12:.Ls_cmd_pin
    bl      str_starts_with
    cbnz    x0, .Lsss_do_pin

    // DUMP_LOGITS <path>
    mov     x0, x22
    adrp    x1, .Ls_cmd_dump_log
    add     x1, x1, :lo12:.Ls_cmd_dump_log
    bl      str_starts_with
    cbnz    x0, .Lsss_do_dump_logits

    // SAVE_KV <path>
    mov     x0, x22
    adrp    x1, .Ls_cmd_save_kv
    add     x1, x1, :lo12:.Ls_cmd_save_kv
    bl      str_starts_with
    cbnz    x0, .Lsss_do_save_kv

    // LOAD_KV <path>
    mov     x0, x22
    adrp    x1, .Ls_cmd_load_kv
    add     x1, x1, :lo12:.Ls_cmd_load_kv
    bl      str_starts_with
    cbnz    x0, .Lsss_do_load_kv

    // LOAD_PATCH <path>
    mov     x0, x22
    adrp    x1, .Ls_cmd_load_patch
    add     x1, x1, :lo12:.Ls_cmd_load_patch
    bl      str_starts_with
    cbnz    x0, .Lsss_do_load_patch

    // CLEAR_PATCHES
    mov     x0, x22
    adrp    x1, .Ls_cmd_clear_patch
    add     x1, x1, :lo12:.Ls_cmd_clear_patch
    bl      str_eq
    cbnz    x0, .Lsss_do_clear_patch

    // GEN <max_new> <id0,id1,...>
    mov     x0, x22
    adrp    x1, .Ls_cmd_gen
    add     x1, x1, :lo12:.Ls_cmd_gen
    bl      str_starts_with
    cbnz    x0, .Lsss_do_gen

    mov     x0, x20
    adrp    x1, .Ls_err_unknown
    add     x1, x1, :lo12:.Ls_err_unknown
    bl      write_cstr
    b       .Lsss_next_cmd

.Lsss_do_quit:
    mov     x0, x20
    adrp    x1, .Ls_ok_nl
    add     x1, x1, :lo12:.Ls_ok_nl
    bl      write_cstr
    mov     x0, #1
    b       .Lsss_ret

.Lsss_do_reset:
    mov     x0, x21
    bl      engine_reset_kv
    mov     x0, x20
    adrp    x1, .Ls_ok_nl
    add     x1, x1, :lo12:.Ls_ok_nl
    bl      write_cstr
    b       .Lsss_next_cmd

.Lsss_do_unpin_all:
    mov     x0, x21
    bl      cache_unpin_all
    mov     x0, x20
    adrp    x1, .Ls_ok_sp
    add     x1, x1, :lo12:.Ls_ok_sp
    bl      write_cstr
    mov     x0, x20
    mov     x1, #0
    bl      write_u64_fd
    mov     x0, x20
    adrp    x1, .Ls_nl
    add     x1, x1, :lo12:.Ls_nl
    bl      write_cstr
    b       .Lsss_next_cmd

.Lsss_do_warm:
    mov     x0, x21
    add     x1, x22, #5             // skip "WARM "
    mov     w2, #0
    bl      cache_steer_bricks
    cmp     x0, #0
    b.lt    .Lsss_io_err
    sub     sp, sp, #16
    str     x0, [sp]
    mov     x0, x20
    adrp    x1, .Ls_ok_sp
    add     x1, x1, :lo12:.Ls_ok_sp
    bl      write_cstr
    ldr     x1, [sp], #16
    mov     x0, x20
    bl      write_u64_fd
    mov     x0, x20
    adrp    x1, .Ls_nl
    add     x1, x1, :lo12:.Ls_nl
    bl      write_cstr
    b       .Lsss_next_cmd

.Lsss_do_pin:
    mov     x0, x21
    add     x1, x22, #4             // skip "PIN "
    mov     w2, #1
    bl      cache_steer_bricks
    cmp     x0, #0
    b.lt    .Lsss_io_err
    sub     sp, sp, #16
    str     x0, [sp]
    mov     x0, x20
    adrp    x1, .Ls_ok_sp
    add     x1, x1, :lo12:.Ls_ok_sp
    bl      write_cstr
    ldr     x1, [sp], #16
    mov     x0, x20
    bl      write_u64_fd
    mov     x0, x20
    adrp    x1, .Ls_nl
    add     x1, x1, :lo12:.Ls_nl
    bl      write_cstr
    b       .Lsss_next_cmd

.Lsss_do_dump_logits:
    add     x0, x22, #12            // skip "DUMP_LOGITS "
    bl      sys_open_trunc_rw
    cmp     x0, #0
    b.lt    .Lsss_io_err
    sub     sp, sp, #16
    str     x0, [sp]
    ldr     x1, [x21, #CTX_LOGITS_PTR]
    ldr     w2, [x21, #CTX_VOCAB_SIZE]
    lsl     x2, x2, #2
    bl      sys_write_all
    ldr     x9, [sp]
    str     x0, [sp]
    mov     x0, x9
    bl      sys_close
    ldr     x0, [sp], #16
    cmp     x0, #0
    b.lt    .Lsss_io_err
    mov     x0, x20
    adrp    x1, .Ls_ok_nl
    add     x1, x1, :lo12:.Ls_ok_nl
    bl      write_cstr
    b       .Lsss_next_cmd

.Lsss_do_save_kv:
    mov     x0, x21
    add     x1, x22, #8             // skip "SAVE_KV "
    bl      kv_state_save
    cmp     x0, #0
    b.lt    .Lsss_io_err
    mov     x0, x20
    adrp    x1, .Ls_ok_nl
    add     x1, x1, :lo12:.Ls_ok_nl
    bl      write_cstr
    b       .Lsss_next_cmd

.Lsss_do_load_kv:
    mov     x0, x21
    add     x1, x22, #8             // skip "LOAD_KV "
    bl      kv_state_load
    cmp     x0, #0
    b.lt    .Lsss_io_err
    mov     x0, x20
    adrp    x1, .Ls_ok_sp
    add     x1, x1, :lo12:.Ls_ok_sp
    bl      write_cstr
    mov     x0, x20
    ldr     w1, [x21, #CTX_CUR_POS]
    bl      write_u64_fd
    mov     x0, x20
    adrp    x1, .Ls_nl
    add     x1, x1, :lo12:.Ls_nl
    bl      write_cstr
    b       .Lsss_next_cmd

.Lsss_do_load_patch:
    // Note: in pipe/socket sessions, path is read into g_line_buf which is reused per command.
    // patch_load_file opens/mmaps synchronously before returning, so transient path ptr is safe.
    mov     x0, x21
    add     x1, x22, #11            // skip "LOAD_PATCH "
    bl      patch_load_file
    cmp     x0, #0
    b.lt    .Lsss_patch_err
    sub     sp, sp, #16
    str     x0, [sp]
    mov     x0, x20
    adrp    x1, .Ls_ok_sp
    add     x1, x1, :lo12:.Ls_ok_sp
    bl      write_cstr
    ldr     x1, [sp], #16
    mov     x0, x20
    bl      write_u64_fd
    mov     x0, x20
    adrp    x1, .Ls_nl
    add     x1, x1, :lo12:.Ls_nl
    bl      write_cstr
    b       .Lsss_next_cmd

.Lsss_do_clear_patch:
    mov     x0, x21
    bl      patch_clear_all
    mov     x0, x20
    adrp    x1, .Ls_ok_sp
    add     x1, x1, :lo12:.Ls_ok_sp
    bl      write_cstr
    mov     x0, x20
    mov     x1, #0
    bl      write_u64_fd
    mov     x0, x20
    adrp    x1, .Ls_nl
    add     x1, x1, :lo12:.Ls_nl
    bl      write_cstr
    b       .Lsss_next_cmd

.Lsss_patch_err:
    mov     x0, x20
    adrp    x1, .Ls_err_patch_cmd
    add     x1, x1, :lo12:.Ls_err_patch_cmd
    bl      write_cstr
    b       .Lsss_next_cmd

.Lsss_do_stats:
    mov     x0, x20
    adrp    x1, .Ls_st_hits
    add x1, x1, :lo12:.Ls_st_hits
    bl write_cstr
    mov     x0, x20
    ldr x1, [x21, #CTX_CACHE_HITS]
    bl write_u64_fd
    mov     x0, x20
    adrp    x1, .Ls_st_miss
    add x1, x1, :lo12:.Ls_st_miss
    bl write_cstr
    mov     x0, x20
    ldr x1, [x21, #CTX_CACHE_MISSES]
    bl write_u64_fd
    mov     x0, x20
    adrp    x1, .Ls_st_evic
    add x1, x1, :lo12:.Ls_st_evic
    bl write_cstr
    mov     x0, x20
    ldr x1, [x21, #CTX_CACHE_EVICTIONS]
    bl write_u64_fd
    mov     x0, x20
    adrp    x1, .Ls_st_read
    add x1, x1, :lo12:.Ls_st_read
    bl write_cstr
    mov     x0, x20
    ldr x1, [x21, #CTX_CACHE_BYTES_READ]
    bl write_u64_fd
    mov     x0, x20
    adrp    x1, .Ls_st_pref
    add x1, x1, :lo12:.Ls_st_pref
    bl write_cstr
    mov     x0, x20
    ldr x1, [x21, #CTX_CACHE_PREFETCHES]
    bl write_u64_fd
    mov     x0, x20
    adrp    x1, .Ls_st_pos
    add x1, x1, :lo12:.Ls_st_pos
    bl write_cstr
    mov     x0, x20
    ldr w1, [x21, #CTX_CUR_POS]
    bl write_u64_fd
    mov     x0, x20
    adrp    x1, .Ls_st_iom
    add x1, x1, :lo12:.Ls_st_iom
    bl write_cstr
    mov     x0, x20
    ldr w1, [x21, #CTX_IO_MODE]
    bl write_u64_fd
    mov     x0, x20
    adrp    x1, .Ls_st_slots
    add     x1, x1, :lo12:.Ls_st_slots
    bl      write_cstr
    mov     x0, x20
    ldr     w1, [x21, #CTX_CACHE_SLOTS]
    bl      write_u64_fd
    mov     x0, x20
    adrp    x1, .Ls_st_pin
    add     x1, x1, :lo12:.Ls_st_pin
    bl      write_cstr
    mov     x0, x20
    ldr     w1, [x21, #CTX_CACHE_PINNED_CNT]
    bl      write_u64_fd
    mov     x0, x20
    adrp    x1, .Ls_st_warm
    add     x1, x1, :lo12:.Ls_st_warm
    bl      write_cstr
    mov     x0, x20
    ldr     x1, [x21, #CTX_CACHE_WARMED_TOT]
    bl      write_u64_fd
    mov     x0, x20
    adrp    x1, .Ls_st_batch
    add     x1, x1, :lo12:.Ls_st_batch
    bl      write_cstr
    mov     x0, x20
    ldr     w1, [x21, #CTX_PREFILL_BATCH]
    bl      write_u64_fd
    mov     x0, x20
    adrp    x1, .Ls_st_kv_bits
    add     x1, x1, :lo12:.Ls_st_kv_bits
    bl      write_cstr
    mov     x0, x20
    ldr     w2, [x21, #CTX_KV_IS_F16]
    mov     w1, #32
    lsr     w1, w1, w2             // 32 bits for F32, 16 for F16
    bl      write_u64_fd
    mov     x0, x20
    adrp    x1, .Ls_st_patches
    add     x1, x1, :lo12:.Ls_st_patches
    bl      write_cstr
    mov     x0, x20
    ldr     w1, [x21, #CTX_PATCH_N_RECS]
    bl      write_u64_fd
    mov     x0, x20
    adrp    x1, .Ls_st_phits
    add     x1, x1, :lo12:.Ls_st_phits
    bl      write_cstr
    mov     x0, x20
    ldr     x1, [x21, #CTX_PATCH_APPLIED_CNT]
    bl      write_u64_fd
    mov     x0, x20
    adrp    x1, .Ls_nl
    add x1, x1, :lo12:.Ls_nl
    bl write_cstr
    b       .Lsss_next_cmd

.Lsss_do_gen:
    add     x0, x22, #4             // skip "GEN "
    bl      parse_u64               // x0 = max_new, x1 = cursor
    sub     sp, sp, #16
    str     x0, [sp]                // save max_new
    mov     x0, x1
    adrp    x1, g_prompt_ids
    add     x1, x1, :lo12:g_prompt_ids
    mov     x2, #8192
    bl      parse_i32_csv           // x0 = n_prompt
    ldr     x3, [sp], #16           // w3 = max_new
    cbz     x0, .Lsss_io_err

    mov     w2, w0                  // n_prompt
    mov     x0, x21                 // ctx
    adrp    x1, g_prompt_ids
    add     x1, x1, :lo12:g_prompt_ids
    adrp    x4, g_gen_ids
    add     x4, x4, :lo12:g_gen_ids
    mov     x5, #0
    mov     x6, #0
    bl      engine_generate
    cmp     x0, #0
    b.lt    .Lsss_io_err

    cbz     x0, .Lsss_gen_empty
    sub     sp, sp, #16
    str     x0, [sp]
    mov     x0, x20
    adrp    x1, .Ls_ok_sp
    add x1, x1, :lo12:.Ls_ok_sp
    bl write_cstr
    ldr     x2, [sp], #16
    mov     x0, x20
    adrp    x1, g_gen_ids
    add x1, x1, :lo12:g_gen_ids
    mov     w3, #44                 // ','
    bl      write_i32_array_fd
    mov     x0, x20
    adrp    x1, .Ls_nl
    add x1, x1, :lo12:.Ls_nl
    bl write_cstr
    b       .Lsss_next_cmd

.Lsss_gen_empty:
    mov     x0, x20
    adrp    x1, .Ls_ok_nl
    add x1, x1, :lo12:.Ls_ok_nl
    bl write_cstr
    b       .Lsss_next_cmd

.Lsss_io_err:
    mov     x0, x20
    adrp    x1, .Ls_err_exec
    add x1, x1, :lo12:.Ls_err_exec
    bl write_cstr
    b       .Lsss_next_cmd

.Lsss_eof:
    mov     x0, #0
.Lsss_ret:
    ldr     x30,      [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #48
    ret

// ============================================================================
// Freestanding Linux AArch64 Entry Point: _start
// Stack at _start: [sp] = argc, [sp + 8] = argv[0], ..., NULL, envp[0], ...
// ============================================================================
    .global _start
_start:
    mov     x29, #0
    ldr     x19, [sp]               // argc
    add     x20, sp, #8             // argv

    // Scan envp for SUBSTRATE_ROUTES=<path> default
    add     x21, x20, x19, lsl #3
    add     x21, x21, #8            // envp
.Lenv_lp:
    ldr     x22, [x21], #8
    cbz     x22, .Lcli_init
    mov     x0, x22
    adrp    x1, .Ls_env_routes
    add     x1, x1, :lo12:.Ls_env_routes
    bl      str_starts_with
    cbz     x0, .Lenv_lp
    add     x22, x22, #17           // skip "SUBSTRATE_ROUTES="
    adrp    x9, g_opt_routes
    add     x9, x9, :lo12:g_opt_routes
    str     x22, [x9]
    b       .Lenv_lp

.Lcli_init:
    // Defaults
    adrp    x9, g_opt_cache_mib
    add x9, x9, :lo12:g_opt_cache_mib
    mov     x0, #256
    str     x0, [x9]
    adrp    x9, g_opt_max_seq
    add x9, x9, :lo12:g_opt_max_seq
    mov     w0, #512
    str     w0, [x9]
    adrp    x9, g_opt_n_predict
    add x9, x9, :lo12:g_opt_n_predict
    mov     w0, #8
    str     w0, [x9]
    adrp    x9, g_opt_kv_f16
    add x9, x9, :lo12:g_opt_kv_f16
    mov     w0, #1
    str     w0, [x9]
    adrp    x9, g_opt_stop_eos
    add x9, x9, :lo12:g_opt_stop_eos
    mov     w0, #1
    str     w0, [x9]

    mov     x21, #1                 // i = 1..argc-1
.Lcli_lp:
    cmp     x21, x19
    b.hs    .Lcli_done
    ldr     x22, [x20, x21, lsl #3] // argv[i]

    // --store <path>
    mov     x0, x22
    adrp x1, .Ls_arg_store
    add x1, x1, :lo12:.Ls_arg_store
    bl str_eq
    cbnz    x0, .Lcli_store
    // --tokens <csv>
    mov     x0, x22
    adrp x1, .Ls_arg_tokens
    add x1, x1, :lo12:.Ls_arg_tokens
    bl str_eq
    cbnz    x0, .Lcli_tokens
    // -n / --n-predict
    mov     x0, x22
    adrp x1, .Ls_arg_n
    add x1, x1, :lo12:.Ls_arg_n
    bl str_eq
    cbnz    x0, .Lcli_n
    mov     x0, x22
    adrp x1, .Ls_arg_npred
    add x1, x1, :lo12:.Ls_arg_npred
    bl str_eq
    cbnz    x0, .Lcli_n
    // --cache-mib <M>
    mov     x0, x22
    adrp x1, .Ls_arg_cache
    add x1, x1, :lo12:.Ls_arg_cache
    bl str_eq
    cbnz    x0, .Lcli_cache
    // --prefill-batch <N>
    mov     x0, x22
    adrp    x1, .Ls_arg_batch
    add     x1, x1, :lo12:.Ls_arg_batch
    bl      str_eq
    cbnz    x0, .Lcli_batch
    // --max-seq <S>
    mov     x0, x22
    adrp x1, .Ls_arg_maxseq
    add x1, x1, :lo12:.Ls_arg_maxseq
    bl str_eq
    cbnz    x0, .Lcli_maxseq
    // --io-mode <mode>
    mov     x0, x22
    adrp x1, .Ls_arg_iomode
    add x1, x1, :lo12:.Ls_arg_iomode
    bl str_eq
    cbnz    x0, .Lcli_iomode
    // --dump-logits <path>
    mov     x0, x22
    adrp x1, .Ls_arg_dumplog
    add x1, x1, :lo12:.Ls_arg_dumplog
    bl str_eq
    cbnz    x0, .Lcli_dumplog
    // --routes <path>
    mov     x0, x22
    adrp x1, .Ls_arg_routes
    add x1, x1, :lo12:.Ls_arg_routes
    bl str_eq
    cbnz    x0, .Lcli_routes
    // --save-kv <path>
    mov     x0, x22
    adrp x1, .Ls_arg_savekv
    add x1, x1, :lo12:.Ls_arg_savekv
    bl str_eq
    cbnz    x0, .Lcli_savekv
    // --load-kv <path>
    mov     x0, x22
    adrp x1, .Ls_arg_loadkv
    add x1, x1, :lo12:.Ls_arg_loadkv
    bl str_eq
    cbnz    x0, .Lcli_loadkv
    // --socket <path>
    mov     x0, x22
    adrp x1, .Ls_arg_socket
    add x1, x1, :lo12:.Ls_arg_socket
    bl str_eq
    cbnz    x0, .Lcli_socket
    // --pipe
    mov     x0, x22
    adrp x1, .Ls_arg_pipe
    add x1, x1, :lo12:.Ls_arg_pipe
    bl str_eq
    cbnz    x0, .Lcli_pipe
    // --kv-f32
    mov     x0, x22
    adrp x1, .Ls_arg_kvf32
    add x1, x1, :lo12:.Ls_arg_kvf32
    bl str_eq
    cbnz    x0, .Lcli_kvf32
    // --kv-f16
    mov     x0, x22
    adrp x1, .Ls_arg_kvf16
    add x1, x1, :lo12:.Ls_arg_kvf16
    bl str_eq
    cbnz    x0, .Lcli_kvf16
    // --ignore-eos
    mov     x0, x22
    adrp x1, .Ls_arg_igeos
    add x1, x1, :lo12:.Ls_arg_igeos
    bl str_eq
    cbnz    x0, .Lcli_igeos
    // --patch <file.subp> (repeatable up to MAX_PATCH_FILES)
    mov     x0, x22
    adrp    x1, .Ls_arg_patch
    add     x1, x1, :lo12:.Ls_arg_patch
    bl      str_eq
    cbnz    x0, .Lcli_patch

    b       .Lusage_exit

.macro NEED_NEXT_ARG
    add     x21, x21, #1
    cmp     x21, x19
    b.hs    .Lusage_exit
    ldr     x22, [x20, x21, lsl #3]
.endm

.Lcli_store:
    NEED_NEXT_ARG
    adrp    x9, g_opt_store
    add x9, x9, :lo12:g_opt_store
    str x22, [x9]
    add     x21, x21, #1
    b .Lcli_lp
.Lcli_tokens:
    NEED_NEXT_ARG
    adrp    x9, g_opt_tokens
    add x9, x9, :lo12:g_opt_tokens
    str x22, [x9]
    add     x21, x21, #1
    b .Lcli_lp
.Lcli_n:
    NEED_NEXT_ARG
    mov     x0, x22
    bl parse_u64
    adrp    x9, g_opt_n_predict
    add x9, x9, :lo12:g_opt_n_predict
    str w0, [x9]
    add     x21, x21, #1
    b .Lcli_lp
.Lcli_cache:
    NEED_NEXT_ARG
    mov     x0, x22
    bl parse_u64
    adrp    x9, g_opt_cache_mib
    add x9, x9, :lo12:g_opt_cache_mib
    str x0, [x9]
    add     x21, x21, #1
    b .Lcli_lp
.Lcli_batch:
    NEED_NEXT_ARG
    mov     x0, x22
    bl      parse_u64
    ldrb    w9, [x1]
    cbnz    w9, .Lusage_exit
    sub     x9, x1, x22
    cmp     x9, #2                  // at most two digits, reject numeric overflow
    b.hi    .Lusage_exit
    cbz     x0, .Lusage_exit
    cmp     x0, #MAX_PREFILL_BATCH
    b.hi    .Lusage_exit
    adrp    x9, g_opt_batch
    str     w0, [x9, :lo12:g_opt_batch]
    add     x21, x21, #1
    b       .Lcli_lp
.Lcli_maxseq:
    NEED_NEXT_ARG
    mov     x0, x22
    bl parse_u64
    adrp    x9, g_opt_max_seq
    add x9, x9, :lo12:g_opt_max_seq
    str w0, [x9]
    add     x21, x21, #1
    b .Lcli_lp
.Lcli_dumplog:
    NEED_NEXT_ARG
    adrp    x9, g_opt_dump_logits
    add x9, x9, :lo12:g_opt_dump_logits
    str x22, [x9]
    add     x21, x21, #1
    b .Lcli_lp
.Lcli_routes:
    NEED_NEXT_ARG
    adrp    x9, g_opt_routes
    add x9, x9, :lo12:g_opt_routes
    str x22, [x9]
    add     x21, x21, #1
    b .Lcli_lp
.Lcli_savekv:
    NEED_NEXT_ARG
    adrp    x9, g_opt_save_kv
    add x9, x9, :lo12:g_opt_save_kv
    str x22, [x9]
    add     x21, x21, #1
    b .Lcli_lp
.Lcli_loadkv:
    NEED_NEXT_ARG
    adrp    x9, g_opt_load_kv
    add x9, x9, :lo12:g_opt_load_kv
    str x22, [x9]
    add     x21, x21, #1
    b .Lcli_lp
.Lcli_socket:
    NEED_NEXT_ARG
    adrp    x9, g_opt_socket
    add x9, x9, :lo12:g_opt_socket
    str x22, [x9]
    add     x21, x21, #1
    b .Lcli_lp
.Lcli_pipe:
    adrp    x9, g_opt_pipe
    add x9, x9, :lo12:g_opt_pipe
    mov w0, #1
    str w0, [x9]
    add     x21, x21, #1
    b .Lcli_lp
.Lcli_kvf32:
    adrp    x9, g_opt_kv_f16
    add x9, x9, :lo12:g_opt_kv_f16
    str wzr, [x9]
    add     x21, x21, #1
    b .Lcli_lp
.Lcli_kvf16:
    adrp    x9, g_opt_kv_f16
    add x9, x9, :lo12:g_opt_kv_f16
    mov w0, #1
    str w0, [x9]
    add     x21, x21, #1
    b .Lcli_lp
.Lcli_igeos:
    adrp    x9, g_opt_stop_eos
    add x9, x9, :lo12:g_opt_stop_eos
    str wzr, [x9]
    add     x21, x21, #1
    b .Lcli_lp
.Lcli_patch:
    NEED_NEXT_ARG
    adrp    x9, g_opt_n_patches
    add     x9, x9, :lo12:g_opt_n_patches
    ldr     w10, [x9]
    cmp     w10, #MAX_PATCH_FILES
    b.hs    .Lusage_exit
    adrp    x11, g_opt_patches
    add     x11, x11, :lo12:g_opt_patches
    str     x22, [x11, w10, uxtw #3]
    add     w10, w10, #1
    str     w10, [x9]
    add     x21, x21, #1
    b       .Lcli_lp
.Lcli_iomode:
    NEED_NEXT_ARG
    mov     x0, x22
    adrp x1, .Ls_iom_uring
    add x1, x1, :lo12:.Ls_iom_uring
    bl str_eq
    cbnz    x0, .Liom_set_1
    mov     x0, x22
    adrp x1, .Ls_iom_mmap
    add x1, x1, :lo12:.Ls_iom_mmap
    bl str_eq
    cbnz    x0, .Liom_set_2
    mov     x0, x22
    adrp x1, .Ls_iom_pread
    add x1, x1, :lo12:.Ls_iom_pread
    bl str_eq
    cbnz    x0, .Liom_set_3
    mov     w0, #IO_MODE_AUTO
    b       .Liom_save
.Liom_set_1: mov w0, #IO_MODE_URING
    b .Liom_save
.Liom_set_2: mov w0, #IO_MODE_MMAP
    b .Liom_save
.Liom_set_3: mov w0, #IO_MODE_PREAD
.Liom_save:
    adrp    x9, g_opt_io_mode
    add x9, x9, :lo12:g_opt_io_mode
    str w0, [x9]
    add     x21, x21, #1
    b .Lcli_lp

.Lcli_done:
    adrp    x9, g_opt_store
    add x9, x9, :lo12:g_opt_store
    ldr     x22, [x9]
    cbz     x22, .Lusage_exit

    // Initialize g_ctx
    adrp    x19, g_ctx
    add     x19, x19, :lo12:g_ctx
    mov     x0, x19
    mov     x1, #CTX_SIZEOF
    bl      mem_zero

    mov     x0, #-1
    str     x0, [x19, #CTX_ROUTES_FD]
    mov     w0, #-1
    str     w0, [x19, #CTX_NEXT_TOKEN_HINT]
    adrp    x9, g_opt_stop_eos
    add x9, x9, :lo12:g_opt_stop_eos
    ldr     w0, [x9]
    str     w0, [x19, #CTX_STOP_ON_EOS]

    adrp    x9, g_opt_batch
    ldr     w0, [x9, :lo12:g_opt_batch]
    cmp     w0, #0
    csinc   w0, w0, wzr, ne         // default 1
    str     w0, [x19, #CTX_PREFILL_BATCH]

    // 1. Open and validate SUBI4ST v1 store
    mov     x0, x19
    mov     x1, x22
    bl      store_open
    cmp     x0, #0
    b.lt    .Lfatal_store

    // 1b. Load any --patch <file.subp> overlays and verify store binding
    adrp    x9, g_opt_n_patches
    add     x9, x9, :lo12:g_opt_n_patches
    ldr     w20, [x9]
    mov     w21, #0
.Lload_cli_patches:
    cmp     w21, w20
    b.hs    .Lcli_patches_done
    adrp    x10, g_opt_patches
    add     x10, x10, :lo12:g_opt_patches
    ldr     x1, [x10, w21, uxtw #3]
    mov     x0, x19
    bl      patch_load_file
    cmp     x0, #0
    b.lt    .Lfatal_patch
    add     w21, w21, #1
    b       .Lload_cli_patches
.Lcli_patches_done:

    // 2. Initialize io_uring (or mmap/pread fallback)
    adrp    x9, g_opt_io_mode
    add x9, x9, :lo12:g_opt_io_mode
    ldr     w1, [x9]
    mov     x0, x19
    bl      uring_init
    cmp     x0, #0
    b.lt    .Lfatal_io

    // 3. Initialize fixed-RAM-budget LRU expert cache
    adrp    x9, g_opt_cache_mib
    add x9, x9, :lo12:g_opt_cache_mib
    ldr     x1, [x9]
    mov     x0, x19
    bl      cache_init
    cmp     x0, #0
    b.lt    .Lfatal_mem

    // 4. Allocate KV/compressor state and activation scratch workspace
    adrp    x9, g_opt_max_seq
    add x9, x9, :lo12:g_opt_max_seq
    ldr     w1, [x9]
    adrp    x9, g_opt_kv_f16
    add x9, x9, :lo12:g_opt_kv_f16
    ldr     w2, [x9]
    mov     x0, x19
    bl      engine_alloc_workspace
    cmp     x0, #0
    b.lt    .Lfatal_mem

    // 5. Open route observer CSV if requested
    adrp    x9, g_opt_routes
    add x9, x9, :lo12:g_opt_routes
    ldr     x0, [x9]
    cbz     x0, .Lcheck_load_kv
    bl      sys_open_append_w
    cmp     x0, #0
    b.lt    .Lfatal_io
    str     x0, [x19, #CTX_ROUTES_FD]

.Lcheck_load_kv:
    adrp    x9, g_opt_load_kv
    add x9, x9, :lo12:g_opt_load_kv
    ldr     x1, [x9]
    cbz     x1, .Ldispatch_mode
    mov     x0, x19
    bl      kv_state_load
    cmp     x0, #0
    b.lt    .Lfatal_kv

.Ldispatch_mode:
    // Mode A: Persistent Unix domain socket server
    adrp    x9, g_opt_socket
    add x9, x9, :lo12:g_opt_socket
    ldr     x20, [x9]
    cbnz    x20, .Lrun_socket_server

    // Mode B: Persistent stdin/stdout pipe server
    adrp    x9, g_opt_pipe
    add x9, x9, :lo12:g_opt_pipe
    ldr     w0, [x9]
    cbnz    w0, .Lrun_pipe_server

    // Mode C: One-shot CLI (--tokens ...)
    adrp    x9, g_opt_tokens
    add x9, x9, :lo12:g_opt_tokens
    ldr     x0, [x9]
    cbz     x0, .Lusage_exit

    adrp    x1, g_prompt_ids
    add x1, x1, :lo12:g_prompt_ids
    mov     x2, #8192
    bl      parse_i32_csv
    cbz     x0, .Lusage_exit
    mov     w20, w0                 // n_prompt

    mov     x0, x19
    adrp    x1, g_prompt_ids
    add x1, x1, :lo12:g_prompt_ids
    mov     w2, w20
    adrp    x9, g_opt_n_predict
    add x9, x9, :lo12:g_opt_n_predict
    ldr     w3, [x9]
    adrp    x4, g_gen_ids
    add x4, x4, :lo12:g_gen_ids
    adrp    x9, g_opt_dump_logits
    add x9, x9, :lo12:g_opt_dump_logits
    ldr     x5, [x9]
    adrp    x6, g_timings_ns
    add x6, x6, :lo12:g_timings_ns
    bl      engine_generate
    cmp     x0, #0
    b.lt    .Lfatal_io
    mov     w21, w0                 // n_generated

    // Optional --save-kv after one-shot run
    adrp    x9, g_opt_save_kv
    add x9, x9, :lo12:g_opt_save_kv
    ldr     x1, [x9]
    cbz     x1, .Lprint_oneshot_json
    mov     x0, x19
    bl      kv_state_save
    cmp     x0, #0
    b.lt    .Lfatal_kv

.Lprint_oneshot_json:
    mov     x0, #1
    adrp    x1, .Ls_js_p1
    add x1, x1, :lo12:.Ls_js_p1
    bl write_cstr
    mov     x0, #1
    adrp    x1, g_prompt_ids
    add x1, x1, :lo12:g_prompt_ids
    mov     w2, w20
    mov     w3, #44
    bl      write_i32_array_fd

    mov     x0, #1
    adrp    x1, .Ls_js_p2
    add x1, x1, :lo12:.Ls_js_p2
    bl write_cstr
    mov     x0, #1
    adrp    x1, g_gen_ids
    add x1, x1, :lo12:g_gen_ids
    mov     w2, w21
    mov     w3, #44
    bl      write_i32_array_fd

    adrp    x22, g_timings_ns
    add x22, x22, :lo12:g_timings_ns
    mov     x0, #1
    adrp x1, .Ls_js_p3
    add x1, x1, :lo12:.Ls_js_p3
    bl write_cstr
    mov     x0, #1
    ldr x1, [x22, #0]
    bl write_u64_fd
    mov     x0, #1
    adrp x1, .Ls_js_p4
    add x1, x1, :lo12:.Ls_js_p4
    bl write_cstr
    mov     x0, #1
    ldr x1, [x22, #8]
    bl write_u64_fd
    mov     x0, #1
    adrp x1, .Ls_js_p5
    add x1, x1, :lo12:.Ls_js_p5
    bl write_cstr
    mov     x0, #1
    ldr x1, [x19, #CTX_CACHE_HITS]
    bl write_u64_fd
    mov     x0, #1
    adrp x1, .Ls_js_p6
    add x1, x1, :lo12:.Ls_js_p6
    bl write_cstr
    mov     x0, #1
    ldr x1, [x19, #CTX_CACHE_MISSES]
    bl write_u64_fd
    mov     x0, #1
    adrp x1, .Ls_js_p7
    add x1, x1, :lo12:.Ls_js_p7
    bl write_cstr
    mov     x0, #1
    ldr x1, [x19, #CTX_CACHE_EVICTIONS]
    bl write_u64_fd
    mov     x0, #1
    adrp x1, .Ls_js_p8
    add x1, x1, :lo12:.Ls_js_p8
    bl write_cstr
    mov     x0, #1
    ldr x1, [x19, #CTX_CACHE_BYTES_READ]
    bl write_u64_fd
    mov     x0, #1
    adrp x1, .Ls_js_p9
    add x1, x1, :lo12:.Ls_js_p9
    bl write_cstr
    mov     x0, #1
    ldr x1, [x19, #CTX_CACHE_PREFETCHES]
    bl write_u64_fd
    mov     x0, #1
    adrp x1, .Ls_js_p10
    add x1, x1, :lo12:.Ls_js_p10
    bl write_cstr
    mov     x0, #1
    ldr w1, [x19, #CTX_CACHE_SLOTS]
    bl write_u64_fd
    mov     x0, #1
    adrp x1, .Ls_js_p11
    add x1, x1, :lo12:.Ls_js_p11
    bl write_cstr
    mov     x0, #1
    ldr w1, [x19, #CTX_IO_MODE]
    bl write_u64_fd
    mov     x0, #1
    adrp    x1, .Ls_js_batch
    add     x1, x1, :lo12:.Ls_js_batch
    bl      write_cstr
    mov     x0, #1
    ldr     w1, [x19, #CTX_PREFILL_BATCH]
    bl      write_u64_fd
    mov     x0, #1
    adrp    x1, .Ls_js_precs
    add     x1, x1, :lo12:.Ls_js_precs
    bl      write_cstr
    mov     x0, #1
    ldr     w1, [x19, #CTX_PATCH_N_RECS]
    bl      write_u64_fd
    mov     x0, #1
    adrp    x1, .Ls_js_phits
    add     x1, x1, :lo12:.Ls_js_phits
    bl      write_cstr
    mov     x0, #1
    ldr     x1, [x19, #CTX_PATCH_APPLIED_CNT]
    bl      write_u64_fd
    mov     x0, #1
    adrp x1, .Ls_js_p12
    add x1, x1, :lo12:.Ls_js_p12
    bl write_cstr
    mov     x0, #1
    ldr w1, [x19, #CTX_CUR_POS]
    bl write_u64_fd
    mov     x0, #1
    adrp x1, .Ls_js_end
    add x1, x1, :lo12:.Ls_js_end
    bl write_cstr

    b       .Lclean_exit

.Lrun_pipe_server:
    mov     x0, #0                  // stdin
    mov     x1, #1                  // stdout
    bl      serve_stream_session
    b       .Lclean_exit

.Lrun_socket_server:
    mov     x0, x20
    bl      sys_unix_listen
    cmp     x0, #0
    b.lt    .Lfatal_io
    mov     x21, x0                 // listen_fd
.Lsock_accept_lp:
    mov     x0, x21
    bl      sys_accept
    cmp     x0, #0
    b.lt    .Lsock_close
    mov     x22, x0                 // client_fd
    mov     x1, x22
    bl      serve_stream_session
    mov     x23, x0                 // 1 if QUIT
    mov     x0, x22
    bl      sys_close
    cbz     x23, .Lsock_accept_lp
.Lsock_close:
    mov     x0, x21
    bl      sys_close
    mov     x0, x20
    bl      sys_unlink

.Lclean_exit:
    ldr     x0, [x19, #CTX_ROUTES_FD]
    cmp     x0, #0
    b.lt    .Lexit_0
    bl      sys_close
.Lexit_0:
    mov     x0, #0
    bl      sys_exit

.Lusage_exit:
    mov     x0, #2
    adrp    x1, .Ls_usage
    add x1, x1, :lo12:.Ls_usage
    bl write_cstr
    mov     x0, #2
    bl      sys_exit

.Lfatal_store:
    mov     x0, #2
    adrp    x1, .Ls_err_store
    add x1, x1, :lo12:.Ls_err_store
    bl write_cstr
    mov     x0, #1
    bl sys_exit
.Lfatal_io:
    mov     x0, #2
    adrp    x1, .Ls_err_io
    add x1, x1, :lo12:.Ls_err_io
    bl write_cstr
    mov     x0, #1
    bl sys_exit
.Lfatal_mem:
    mov     x0, #2
    adrp    x1, .Ls_err_mem
    add x1, x1, :lo12:.Ls_err_mem
    bl write_cstr
    mov     x0, #1
    bl sys_exit
.Lfatal_kv:
    mov     x0, #2
    adrp    x1, .Ls_err_kv
    add x1, x1, :lo12:.Ls_err_kv
    bl write_cstr
    mov     x0, #1
    bl sys_exit
.Lfatal_patch:
    mov     x0, #2
    adrp    x1, .Ls_err_patch
    add     x1, x1, :lo12:.Ls_err_patch
    bl      write_cstr
    mov     x0, #1
    bl      sys_exit

    .section .rodata
.Ls_env_routes:   .asciz "SUBSTRATE_ROUTES="
.Ls_arg_store:    .asciz "--store"
.Ls_arg_tokens:   .asciz "--tokens"
.Ls_arg_n:        .asciz "-n"
.Ls_arg_npred:    .asciz "--n-predict"
.Ls_arg_cache:    .asciz "--cache-mib"
.Ls_arg_batch:    .asciz "--prefill-batch"
.Ls_arg_maxseq:   .asciz "--max-seq"
.Ls_arg_iomode:   .asciz "--io-mode"
.Ls_arg_dumplog:  .asciz "--dump-logits"
.Ls_arg_routes:   .asciz "--routes"
.Ls_arg_savekv:   .asciz "--save-kv"
.Ls_arg_loadkv:   .asciz "--load-kv"
.Ls_arg_socket:   .asciz "--socket"
.Ls_arg_pipe:     .asciz "--pipe"
.Ls_arg_kvf32:    .asciz "--kv-f32"
.Ls_arg_kvf16:    .asciz "--kv-f16"
.Ls_arg_igeos:    .asciz "--ignore-eos"
.Ls_arg_patch:    .asciz "--patch"

.Ls_iom_uring:    .asciz "uring"
.Ls_iom_mmap:     .asciz "mmap"
.Ls_iom_pread:    .asciz "pread"

.Ls_cmd_quit:     .asciz "QUIT"
.Ls_cmd_reset:    .asciz "RESET"
.Ls_cmd_stats:    .asciz "STATS"
.Ls_cmd_unpin_all:.asciz "UNPIN_ALL"
.Ls_cmd_warm:     .asciz "WARM "
.Ls_cmd_pin:      .asciz "PIN "
.Ls_cmd_dump_log: .asciz "DUMP_LOGITS "
.Ls_cmd_save_kv:  .asciz "SAVE_KV "
.Ls_cmd_load_kv:  .asciz "LOAD_KV "
.Ls_cmd_load_patch: .asciz "LOAD_PATCH "
.Ls_cmd_clear_patch: .asciz "CLEAR_PATCHES"
.Ls_cmd_gen:      .asciz "GEN "

.Ls_ok_nl:        .asciz "OK\n"
.Ls_ok_sp:        .asciz "OK "
.Ls_nl:           .asciz "\n"
.Ls_err_unknown:  .asciz "ERR unknown_command\n"
.Ls_err_exec:     .asciz "ERR execution_failed\n"
.Ls_err_patch_cmd:.asciz "ERR patch_failed\n"

.Ls_st_hits:      .asciz "OK hits="
.Ls_st_miss:      .asciz " misses="
.Ls_st_evic:      .asciz " evictions="
.Ls_st_read:      .asciz " bytes_read="
.Ls_st_pref:      .asciz " prefetches="
.Ls_st_pos:       .asciz " pos="
.Ls_st_iom:       .asciz " io_mode="
.Ls_st_batch:     .asciz " prefill_batch="
.Ls_st_kv_bits:   .asciz " kv_bits="
.Ls_st_slots:     .asciz " slots="
.Ls_st_pin:       .asciz " pinned="
.Ls_st_warm:      .asciz " warmed="
.Ls_st_patches:   .asciz " patches="
.Ls_st_phits:     .asciz " patch_hits="

.Ls_js_p1:        .asciz "{\n  \"prompt_token_ids\": ["
.Ls_js_p2:        .asciz "],\n  \"generated_token_ids\": ["
.Ls_js_p3:        .asciz "],\n  \"prompt_ns\": "
.Ls_js_p4:        .asciz ",\n  \"generation_ns\": "
.Ls_js_p5:        .asciz ",\n  \"cache_hits\": "
.Ls_js_p6:        .asciz ",\n  \"cache_misses\": "
.Ls_js_p7:        .asciz ",\n  \"cache_evictions\": "
.Ls_js_p8:        .asciz ",\n  \"cache_bytes_read\": "
.Ls_js_p9:        .asciz ",\n  \"cache_prefetches\": "
.Ls_js_p10:       .asciz ",\n  \"cache_slots\": "
.Ls_js_p11:       .asciz ",\n  \"io_mode\": "
.Ls_js_batch:     .asciz ",\n  \"prefill_batch\": "
.Ls_js_precs:     .asciz ",\n  \"patch_records\": "
.Ls_js_phits:     .asciz ",\n  \"patch_hits\": "
.Ls_js_p12:       .asciz ",\n  \"final_pos\": "
.Ls_js_end:       .asciz "\n}\n"

.Ls_usage:        .asciz "usage: intellect4-pi5 --store <model.store> (--tokens id0,id1,... [-n N] | --pipe | --socket <unix.sock>) [--patch edit.subp ...] [--cache-mib M] [--prefill-batch 1..64] [--max-seq S] [--io-mode auto|uring|mmap|pread] [--kv-f16|--kv-f32] [--dump-logits out.f32] [--routes out.csv] [--save-kv kv.bin] [--load-kv kv.bin] [--ignore-eos]\n"
.Ls_err_store:    .asciz "intellect4-pi5: invalid or corrupt SUBI4ST store\n"
.Ls_err_io:       .asciz "intellect4-pi5: I/O or inference execution error\n"
.Ls_err_mem:      .asciz "intellect4-pi5: workspace or cache mmap allocation failed\n"
.Ls_err_kv:       .asciz "intellect4-pi5: KV state save/load failed\n"
.Ls_err_patch:    .asciz "intellect4-pi5: invalid or incompatible SUBPATCH1 file\n"

    .section .bss
    .balign 64
    .global g_ctx
g_ctx:              .skip CTX_SIZEOF
g_opt_store:        .skip 8
g_opt_tokens:       .skip 8
g_opt_dump_logits:  .skip 8
g_opt_routes:       .skip 8
g_opt_save_kv:      .skip 8
g_opt_load_kv:      .skip 8
g_opt_socket:       .skip 8
g_opt_cache_mib:    .skip 8
g_opt_batch:        .skip 4
g_opt_max_seq:      .skip 4
g_opt_n_predict:    .skip 4
g_opt_io_mode:      .skip 4
g_opt_kv_f16:       .skip 4
g_opt_stop_eos:     .skip 4
g_opt_pipe:         .skip 4
g_opt_n_patches:    .skip 4
    .balign 8
g_opt_patches:      .skip 256
g_timings_ns:       .skip 16
g_prompt_ids:       .skip 32768
g_gen_ids:          .skip 32768
g_line_buf:         .skip 32768
