// Hybrid INTELLECT-4 MoE router (hash tid2eid on layers 0..n_hash_layers-1,
// learned sqrtsoftplus + exp_probs_b on layers >= n_hash_layers), v1 CSV route observer,
// and full MoE + shared-expert FFN layer execution.

.include "constants.inc"

    .text

// ============================================================================
// void router_select_and_weigh(
//     int32_t *sel_out x0,             // [top_k]
//     float *weights_out x1,           // [top_k]
//     const float *ffn_norm x2,        // [n_embd]
//     const void *gate_inp_w x3,       // [n_embd, n_experts]
//     uint32_t gate_dtype w4,
//     const int32_t *tid2eid_or_null x5, // [top_k, vocab_size] if hash layer else NULL
//     const float *exp_bias_or_null x6,  // [n_experts] if learned layer else NULL
//     uint32_t token_id w7,
//     // stack args:
//     // [sp, #0]  = uint64_t n_embd
//     // [sp, #8]  = uint64_t n_experts
//     // [sp, #16] = uint64_t top_k
//     // [sp, #24] = float *probs_scratch ([2 * n_experts]: probs[n_experts] + scores[n_experts])
//     // [sp, #32] = void *q8_0_scratch
//     // [sp, #40] = void *q8_K_scratch
//     float routed_scale s0
// )
// ============================================================================
    .global router_select_and_weigh
router_select_and_weigh:
    stp     x19, x20, [sp, #-112]!
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    stp     x25, x26, [sp, #48]
    stp     x27, x28, [sp, #64]
    str     x30,      [sp, #80]
    stp     d8, d9,   [sp, #96]

    mov     x19, x0                 // sel_out
    mov     x20, x1                 // weights_out
    mov     x21, x2                 // ffn_norm
    mov     x22, x3                 // gate_inp_w
    mov     w23, w4                 // gate_dtype
    mov     x24, x5                 // tid2eid_or_null
    mov     x25, x6                 // exp_bias_or_null
    mov     w26, w7                 // token_id
    fmov    s8, s0                  // routed_scale

    ldr     x6,  [sp, #112]         // n_embd
    ldr     x27, [sp, #120]         // n_experts
    ldr     x28, [sp, #128]         // top_k
    ldr     x0,  [sp, #136]         // probs_scratch (logits -> probs)
    ldr     x4,  [sp, #144]         // q8_0_scratch
    ldr     x5,  [sp, #152]         // q8_K_scratch

    // 1. logits[0..n_experts-1] = gate_inp_w @ ffn_norm
    mov     x1, x22
    mov     w2, w23
    mov     x3, x21
    mov     x7, x27
    bl      gemv_dispatch

    // 2. probs[i] = sqrtf(logf(1.0f + expf(logits[i])))
    ldr     x21, [sp, #136]         // probs_ptr
    mov     x22, #0
.Lrsw_prob_lp:
    cmp     x22, x27
    b.hs    .Lrsw_select
    ldr     s0, [x21, x22, lsl #2]
    bl      i4_sqrt_softplusf
    str     s0, [x21, x22, lsl #2]
    add     x22, x22, #1
    b       .Lrsw_prob_lp

.Lrsw_select:
    cbz     x24, .Lrsw_learned

    // Hash-routed layer: sel_out[0..top_k-1] = tid2eid[token_id * top_k + j]
    umull   x9, w26, w28
    add     x9, x24, x9, lsl #2
    mov     x10, #0
.Lrsw_hash_cp:
    cmp     x10, x28
    b.hs    .Lrsw_norm_weights
    ldr     w11, [x9, x10, lsl #2]
    str     w11, [x19, x10, lsl #2]
    add     x10, x10, #1
    b       .Lrsw_hash_cp

.Lrsw_learned:
    // scores[i] = probs[i] + (exp_bias ? exp_bias[i] : 0)
    add     x22, x21, x27, lsl #2   // scores_ptr = probs_ptr + n_experts
    mov     x10, #0
.Lrsw_score_init:
    cmp     x10, x27
    b.hs    .Lrsw_topk_outer_init
    ldr     s0, [x21, x10, lsl #2]
    cbz     x25, .Lrsw_score_st
    ldr     s1, [x25, x10, lsl #2]
    fadd    s0, s0, s1
.Lrsw_score_st:
    str     s0, [x22, x10, lsl #2]
    add     x10, x10, #1
    b       .Lrsw_score_init

.Lrsw_topk_outer_init:
    adrp    x9, .Lrouter_consts
    add     x9, x9, :lo12:.Lrouter_consts
    ldr     s2, [x9, #0]            // -INFINITY (0xff800000)
    mov     x10, #0                 // j = 0..top_k-1
.Lrsw_topk_outer:
    cmp     x10, x28
    b.hs    .Lrsw_norm_weights
    fmov    s3, s2                  // best_val = -INF
    mov     w11, #0                 // best_idx = 0
    mov     x12, #0                 // i = 0..n_experts-1
.Lrsw_topk_inner:
    cmp     x12, x27
    b.hs    .Lrsw_topk_pick
    ldr     s4, [x22, x12, lsl #2]
    fcmp    s4, s3
    b.ls    .Lrsw_topk_next
    fmov    s3, s4
    mov     w11, w12
.Lrsw_topk_next:
    add     x12, x12, #1
    b       .Lrsw_topk_inner
.Lrsw_topk_pick:
    str     w11, [x19, x10, lsl #2]
    str     s2,  [x22, w11, uxtw #2] // mask selected score to -INF
    add     x10, x10, #1
    b       .Lrsw_topk_outer

.Lrsw_norm_weights:
    // Gather unbiased probs[sel[j]], clamp sum >= 6.103515625e-5f (2^-14), scale by routed_scale
    fmov    d1, xzr                 // w_sum = 0.0f
    mov     x10, #0
.Lrsw_gather:
    cmp     x10, x28
    b.hs    .Lrsw_scale
    ldr     w11, [x19, x10, lsl #2]
    ldr     s0, [x21, w11, uxtw #2]
    str     s0, [x20, x10, lsl #2]
    fcvt    d0, s0
    fadd    d1, d1, d0
    add     x10, x10, #1
    b       .Lrsw_gather

.Lrsw_scale:
    adrp    x9, .Lrouter_consts
    add     x9, x9, :lo12:.Lrouter_consts
    ldr     s2, [x9, #4]            // 6.103515625e-5f (0x38800000)
    fcvt    s1, d1
    fmax    s1, s1, s2
    mov     x10, #0
.Lrsw_mul:
    cmp     x10, x28
    b.hs    .Lrsw_done
    ldr     s0, [x20, x10, lsl #2]
    fdiv    s0, s0, s1              // normalize before applying the scale
    fmul    s0, s0, s8
    str     s0, [x20, x10, lsl #2]
    add     x10, x10, #1
    b       .Lrsw_mul

.Lrsw_done:
    ldp     d8, d9,   [sp, #96]
    ldr     x30,      [sp, #80]
    ldp     x27, x28, [sp, #64]
    ldp     x25, x26, [sp, #48]
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #112
    ret

// ============================================================================
// void router_log_csv(const void *ctx x0, uint32_t layer w1, uint32_t batch_n w2,
//                     uint32_t tok_off w3, const int32_t *eids x4, uint32_t top_k w5)
// Writes "layer,batch,tok_off,e0,...,e_{k-1}\n" matching v1 SUBSTRATE_ROUTES format.
// ============================================================================
    .global router_log_csv
router_log_csv:
    ldr     x6, [x0, #CTX_ROUTES_FD]
    cmp     x6, #0
    b.lt    .Lrlc_ret

    stp     x19, x20, [sp, #-320]!
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    str     x30,      [sp, #48]
    // [sp, #64..319] = 256-byte line formatting buffer

    mov     x19, x6                 // routes_fd
    mov     w20, w1                 // layer
    mov     w21, w2                 // batch_n
    mov     w22, w3                 // tok_off
    mov     x23, x4                 // eids
    mov     w24, w5                 // top_k

    add     x1, sp, #64
    uxtw    x0, w20
    bl      u64_to_dec
    add     x1, sp, #64
    add     x1, x1, x0
    mov     w2, #44                 // ','
    strb    w2, [x1], #1

    sub     sp, sp, #16
    str     x1, [sp]
    uxtw    x0, w21
    bl      u64_to_dec
    ldr     x1, [sp], #16
    add     x1, x1, x0
    mov     w2, #44
    strb    w2, [x1], #1

    sub     sp, sp, #16
    str     x1, [sp]
    uxtw    x0, w22
    bl      u64_to_dec
    ldr     x1, [sp], #16
    add     x1, x1, x0

    mov     w20, #0                 // j = 0..top_k-1
.Lrlc_exp_lp:
    cmp     w20, w24
    b.hs    .Lrlc_write
    mov     w2, #44
    strb    w2, [x1], #1
    ldr     w0, [x23, w20, uxtw #2]
    uxtw    x0, w0
    sub     sp, sp, #16
    str     x1, [sp]
    bl      u64_to_dec
    ldr     x1, [sp], #16
    add     x1, x1, x0
    add     w20, w20, #1
    b       .Lrlc_exp_lp

.Lrlc_write:
    mov     w2, #10                 // '\n'
    strb    w2, [x1], #1
    add     x2, sp, #64
    sub     x2, x1, x2              // len
    mov     x0, x19
    add     x1, sp, #64
    bl      sys_write_all

    ldr     x30,      [sp, #48]
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #320
.Lrlc_ret:
    ret

// Layer-major prefill stages top-k IDs beside each token's four streams.
// Emit the original token-major CSV once the chunk is complete. A scalar
// forward logs immediately, including a one-position tail and all decode.
    .global router_flush_chunk
router_flush_chunk:
    ldr     w9, [x0, #CTX_CHUNK_LEN]
    cmp     w9, #1
    b.ls    .Lrfc_done
    ldr     x9, [x0, #CTX_ROUTES_FD]
    tbnz    x9, #63, .Lrfc_done
    stp     x19, x20, [sp, #-64]!
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    stp     x25, x30, [sp, #48]
    mov     x19, x0
    mov     w20, w1                 // full prompt length
    mov     w21, w2                 // first offset within this prompt
    mov     w22, #0
    ldr     x23, [x19, #CTX_WORK_PTR]
    ldr     w9, [x19, #CTX_N_EMBD]
    add     x23, x23, x9, lsl #4    // IDs after 4 * n_embd floats
.Lrfc_token:
    mov     x24, x23
    mov     w25, #0
.Lrfc_layer:
    mov     x0, x19
    mov     w1, w25
    mov     w2, w20
    add     w3, w21, w22
    mov     x4, x24
    ldr     w5, [x19, #CTX_N_EXP_USED]
    add     x24, x24, x5, lsl #2
    bl      router_log_csv
    add     w25, w25, #1
    ldr     w9, [x19, #CTX_N_LAYERS]
    cmp     w25, w9
    b.lo    .Lrfc_layer
    ldr     x9, [x19, #CTX_PREFILL_STRIDE]
    add     x23, x23, x9
    add     w22, w22, #1
    ldr     w9, [x19, #CTX_CHUNK_LEN]
    cmp     w22, w9
    b.lo    .Lrfc_token
    ldp     x25, x30, [sp, #48]
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #64
.Lrfc_done:
    ret

// ============================================================================
// int64_t ffn_moe_layer_forward(void *ctx x0, uint32_t layer w1, uint32_t token_id w2,
//                               uint32_t batch_n w3, uint32_t tok_off w4)
// Input:  CTX_CUR_PTR  [n_embd] (collapsed HC pre-FFN activation)
// Output: CTX_SUB_OUT_PTR [n_embd] (sum of top-k routed experts + shared expert)
// ============================================================================
    .global ffn_moe_layer_forward
ffn_moe_layer_forward:
    // Stack frame: 112 B saved regs + 32*4 sel_eids (128 B) + 32*4 weights (128 B) + 32*8 slot_ptrs (256 B) = 624 B
    sub     sp, sp, #624
    stp     x19, x20, [sp, #0]
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    stp     x25, x26, [sp, #48]
    stp     x27, x28, [sp, #64]
    str     x30,      [sp, #80]
    str     d8,       [sp, #96]
    // [sp, #112 .. #239] = int32 sel_eids[32]
    // [sp, #240 .. #367] = float weights[32]
    // [sp, #368 .. #623] = void *slot_ptrs[32]

    mov     x19, x0                 // ctx
    mov     w20, w1                 // layer
    mov     w21, w2                 // token_id
    mov     w22, w3                 // batch_n
    mov     w23, w4                 // tok_off

    // 1. ffn_norm: CTX_NORM_PTR[0..n_embd-1] = rmsnorm(CTX_CUR_PTR, ffn_norm.weight)
    mov     x0, x19
    mov     w1, w20
    mov     w2, #LSLOT_FFN_NORM
    bl      store_get_layer_ptr
    mov     x2, x0                  // ffn_norm weight
    ldr     x0, [x19, #CTX_NORM_PTR]
    ldr     x1, [x19, #CTX_CUR_PTR]
    ldr     w3, [x19, #CTX_N_EMBD]
    ldr     s0, [x19, #CTX_RMS_EPS]
    bl      rmsnorm_f32

    // 2. Lookup router tensors
    mov     x0, x19
    mov     w1, w20
    mov     w2, #LSLOT_FFN_GATE_INP
    bl      store_get_layer_ptr
    mov     x24, x0                 // gate_inp_w
    mov     w25, w1                 // gate_dtype

    mov     x0, x19
    mov     w1, w20
    mov     w2, #LSLOT_FFN_TID2EID
    bl      store_get_layer_ptr
    mov     x26, x0                 // tid2eid_or_null

    mov     x0, x19
    mov     w1, w20
    mov     w2, #LSLOT_FFN_EXP_BIAS
    bl      store_get_layer_ptr
    mov     x27, x0                 // exp_bias_or_null

    // Scratch layout inside CTX_MOE_SCRATCH_PTR:
    // +0:                        probs_and_scores[2 * n_routed_experts]
    // +8*n_routed_experts:       gate_buf[moe_inter * n_shared_exp_max]
    // +... + 4*moe_inter_max:    up_buf[moe_inter * n_shared_exp_max]
    // +... + 4*moe_inter_max:    act_buf[moe_inter * n_shared_exp_max]
    // +... + 4*moe_inter_max:    exp_out[n_embd]
    ldr     x28, [x19, #CTX_MOE_SCRATCH_PTR]

    // Optional SUBPATCH1 SITE_ROUTER_BIAS overlay (stages patched bias into gate_buf before routing)
    ldr     x9, [x19, #CTX_PATCH_LMASK_PTR]
    cbz     x9, .Lmoe_no_rbpatch
    ldrb    w10, [x9, w20, uxtw]
    tbz     w10, #2, .Lmoe_no_rbpatch
    ldr     w9, [x19, #CTX_N_ROUTED_EXP]
    add     x3, x28, x9, lsl #3     // tmp_out = gate_buf (unused until step 6)
    mov     x0, x19
    mov     w1, w20
    mov     x2, x27
    bl      patch_prepare_router_bias
    mov     x27, x0
.Lmoe_no_rbpatch:

    // Call router_select_and_weigh (6 stack args = 48 B)
    sub     sp, sp, #48
    ldr     w9, [x19, #CTX_N_EMBD]
    str x9, [sp, #0]
    ldr     w9, [x19, #CTX_N_ROUTED_EXP]
    str x9, [sp, #8]
    ldr     w9, [x19, #CTX_N_EXP_USED]
    str x9, [sp, #16]
    str     x28, [sp, #24]
    ldr     x9, [x19, #CTX_Q8_0_SCRATCH_PTR]
    str x9, [sp, #32]
    ldr     x9, [x19, #CTX_Q8_K_SCRATCH_PTR]
    str x9, [sp, #40]

    add     x0, sp, #(48 + 112)     // sel_eids
    add     x1, sp, #(48 + 240)     // weights
    ldr     x2, [x19, #CTX_NORM_PTR]
    mov     x3, x24
    mov     w4, w25
    mov     x5, x26
    mov     x6, x27
    mov     w7, w21
    ldr     s0, [x19, #CTX_ROUTED_SCALE]
    bl      router_select_and_weigh
    add     sp, sp, #48

    // 3. Log selected routes if observer active
    ldr     x9, [x19, #CTX_ROUTES_FD]
    tbnz    x9, #63, .Lmoe_routes_done
    ldr     w9, [x19, #CTX_CHUNK_LEN]
    cmp     w9, #1
    b.ls    .Lmoe_log_now
    ldr     x0, [x19, #CTX_STREAMS_PTR]
    ldr     w9, [x19, #CTX_N_EMBD]
    add     x0, x0, x9, lsl #4
    ldr     w2, [x19, #CTX_N_EXP_USED]
    lsl     x2, x2, #2
    madd    x0, x20, x2, x0
    add     x1, sp, #112
    bl      mem_copy
    b       .Lmoe_routes_done
.Lmoe_log_now:
    mov     x0, x19
    mov     w1, w20
    mov     w2, w22
    mov     w3, w23
    add     x4, sp, #112
    ldr     w5, [x19, #CTX_N_EXP_USED]
    bl      router_log_csv
.Lmoe_routes_done:

    // 4. Ensure all top-k routed experts are loaded into LRU cache slab
    mov     x0, x19
    mov     w1, w20
    add     x2, sp, #112
    ldr     w3, [x19, #CTX_N_EXP_USED]
    add     x4, sp, #368
    mov     w5, #0                  // is_prefetch = 0
    bl      cache_ensure_experts
    cmp     x0, #0
    b.lt    .Lmoe_ret

    // 5. Zero CTX_SUB_OUT_PTR[0..n_embd-1]
    ldr     x0, [x19, #CTX_SUB_OUT_PTR]
    ldr     w1, [x19, #CTX_N_EMBD]
    lsl     x1, x1, #2
    bl      mem_zero

    // Compute scratch sub-pointers
    ldr     w9, [x19, #CTX_N_ROUTED_EXP]
    add     x22, x28, x9, lsl #3    // gate_buf
    ldr     w10, [x19, #CTX_MOE_INTER]
    ldr     w11, [x19, #CTX_N_SHARED_EXP]
    cmp     w11, #1
    csel    w11, w11, wzr, hi
    cbnz    w11, .Lmoe_have_shmult
    mov     w11, #1
.Lmoe_have_shmult:
    mul     w10, w10, w11           // max_inter
    add     x23, x22, w10, uxtw #2  // up_buf
    add     x24, x23, w10, uxtw #2  // swiglu_buf
    add     x25, x24, w10, uxtw #2  // exp_out_buf

    // 6. Loop j = 0 .. top_k - 1 over routed experts
    mov     w26, #0                 // j = 0
.Lmoe_exp_lp:
    ldr     w9, [x19, #CTX_N_EXP_USED]
    cmp     w26, w9
    b.hs    .Lmoe_shared

    add     x9, sp, #112
    ldr     w2, [x9, w26, uxtw #2]  // eid = sel_eids[j]
    add     x9, sp, #368
    ldr     x27, [x9, w26, uxtw #3] // slot_ptr = slot_ptrs[j]
    add     x9, sp, #240
    ldr     s8, [x9, w26, uxtw #2]  // weight = weights[j]

    mov     x0, x19
    mov     w1, w20
    bl      store_get_expert_desc
    mov     x28, x0                 // bindex_expert_t *

    // w1 (gate): [n_embd -> moe_inter]
    ldr     w9, [x28, #BIND_E_W1_OFF]
    add     x1, x27, x9
    ldr     w2, [x28, #BIND_E_W1_DTYPE]
    mov     x0, x22                 // gate_buf
    ldr     x3, [x19, #CTX_NORM_PTR]
    ldr     x4, [x19, #CTX_Q8_0_SCRATCH_PTR]
    ldr     x5, [x19, #CTX_Q8_K_SCRATCH_PTR]
    ldr     w6, [x19, #CTX_N_EMBD]
    ldr     w7, [x19, #CTX_MOE_INTER]
    bl      gemv_dispatch

    // w3 (up): [n_embd -> moe_inter]
    ldr     w9, [x28, #BIND_E_W3_OFF]
    add     x1, x27, x9
    ldr     w2, [x28, #BIND_E_W3_DTYPE]
    mov     x0, x23                 // up_buf
    ldr     x3, [x19, #CTX_NORM_PTR]
    ldr     x4, [x19, #CTX_Q8_0_SCRATCH_PTR]
    ldr     x5, [x19, #CTX_Q8_K_SCRATCH_PTR]
    ldr     w6, [x19, #CTX_N_EMBD]
    ldr     w7, [x19, #CTX_MOE_INTER]
    bl      gemv_dispatch

    // clamped SwiGLU
    mov     x0, x24                 // swiglu_buf
    mov     x1, x22                 // gate_buf
    mov     x2, x23                 // up_buf
    ldr     w3, [x19, #CTX_MOE_INTER]
    ldr     s0, [x19, #CTX_SWIGLU_LIMIT]
    bl      swiglu_clamp_f32

    // w2 (down): [moe_inter -> n_embd]
    ldr     w9, [x28, #BIND_E_W2_OFF]
    add     x1, x27, x9
    ldr     w2, [x28, #BIND_E_W2_DTYPE]
    mov     x0, x25                 // exp_out_buf
    mov     x3, x24                 // swiglu_buf
    ldr     x4, [x19, #CTX_Q8_0_SCRATCH_PTR]
    ldr     x5, [x19, #CTX_Q8_K_SCRATCH_PTR]
    ldr     w6, [x19, #CTX_MOE_INTER]
    ldr     w7, [x19, #CTX_N_EMBD]
    bl      gemv_dispatch

    // Optional SUBPATCH1 SITE_ROUTED_DOWN overlay prior to router weight scaling
    ldr     x9, [x19, #CTX_PATCH_LMASK_PTR]
    cbz     x9, .Lmoe_no_rpatch
    ldrb    w10, [x9, w20, uxtw]
    tbz     w10, #1, .Lmoe_no_rpatch
    add     x9, sp, #112
    ldr     w2, [x9, w26, uxtw #2]  // eid = sel_eids[j]
    mov     x0, x19
    mov     w1, w20
    mov     x3, x25                 // exp_out_buf
    mov     x4, x24                 // swiglu_buf
    bl      patch_apply_routed_down
.Lmoe_no_rpatch:

    // Accumulate sub_out += weight * exp_out_buf
    dup     v0.4s, v8.s[0]
    ldr     x9, [x19, #CTX_SUB_OUT_PTR]
    mov     x10, x25
    ldr     w11, [x19, #CTX_N_EMBD]
.Lmoe_acc4:
    cmp     w11, #4
    b.lo    .Lmoe_acc1
    ldr     q1, [x9]
    ldr     q2, [x10], #16
    fmul    v2.4s, v2.4s, v0.4s
    fadd    v1.4s, v1.4s, v2.4s
    str     q1, [x9], #16
    sub     w11, w11, #4
    b       .Lmoe_acc4
.Lmoe_acc1:
    cbz     w11, .Lmoe_next_exp
    ldr     s1, [x9]
    ldr     s2, [x10], #4
    fmul    s2, s2, s8
    fadd    s1, s1, s2
    str     s1, [x9], #4
    sub     w11, w11, #1
    b       .Lmoe_acc1

.Lmoe_next_exp:
    add     w26, w26, #1
    b       .Lmoe_exp_lp

.Lmoe_shared:
    // Optional hash-layer lookahead prefetch for next prompt token after current layer used its slots
    ldr     w2, [x19, #CTX_NEXT_TOKEN_HINT]
    mov     x0, x19
    mov     w1, w20
    bl      cache_prefetch_hash_token

    // 7. Always-on shared expert: gate_shexp, up_shexp, swiglu_clamp, down_shexp
    ldr     w9, [x19, #CTX_MOE_INTER]
    ldr     w10, [x19, #CTX_N_SHARED_EXP]
    mul     w27, w9, w10            // sh_inter = moe_inter * n_shared_experts
    cbz     w27, .Lmoe_ok

    mov     x0, x19
    mov     w1, w20
    mov     w2, #LSLOT_FFN_GATE_SHEXP
    bl      store_get_layer_ptr
    mov     x2, x1                  // dtype in w2 (move w1 -> w2!)
    mov     x1, x0
    mov     x0, x22                 // gate_buf
    ldr     x3, [x19, #CTX_NORM_PTR]
    ldr     x4, [x19, #CTX_Q8_0_SCRATCH_PTR]
    ldr     x5, [x19, #CTX_Q8_K_SCRATCH_PTR]
    ldr     w6, [x19, #CTX_N_EMBD]
    uxtw    x7, w27
    bl      gemv_dispatch

    mov     x0, x19
    mov     w1, w20
    mov     w2, #LSLOT_FFN_UP_SHEXP
    bl      store_get_layer_ptr
    mov     w2, w1
    mov     x1, x0
    mov     x0, x23                 // up_buf
    ldr     x3, [x19, #CTX_NORM_PTR]
    ldr     x4, [x19, #CTX_Q8_0_SCRATCH_PTR]
    ldr     x5, [x19, #CTX_Q8_K_SCRATCH_PTR]
    ldr     w6, [x19, #CTX_N_EMBD]
    uxtw    x7, w27
    bl      gemv_dispatch

    mov     x0, x24                 // swiglu_buf
    mov     x1, x22
    mov     x2, x23
    uxtw    x3, w27
    ldr     s0, [x19, #CTX_SWIGLU_LIMIT]
    bl      swiglu_clamp_f32

    mov     x0, x19
    mov     w1, w20
    mov     w2, #LSLOT_FFN_DOWN_SHEXP
    bl      store_get_layer_ptr
    mov     w2, w1
    mov     x1, x0
    mov     x0, x25                 // exp_out_buf
    mov     x3, x24
    ldr     x4, [x19, #CTX_Q8_0_SCRATCH_PTR]
    ldr     x5, [x19, #CTX_Q8_K_SCRATCH_PTR]
    uxtw    x6, w27
    ldr     w7, [x19, #CTX_N_EMBD]
    bl      gemv_dispatch

    // Optional SUBPATCH1 SITE_SHARED_DOWN overlay on dense shared expert output
    ldr     x9, [x19, #CTX_PATCH_LMASK_PTR]
    cbz     x9, .Lmoe_no_spatch
    ldrb    w10, [x9, w20, uxtw]
    tbz     w10, #0, .Lmoe_no_spatch
    mov     x0, x19
    mov     w1, w20
    mov     x2, x25                 // exp_out_buf
    mov     x3, x24                 // swiglu_buf
    bl      patch_apply_shared_down
.Lmoe_no_spatch:

    // sub_out += exp_out_buf
    ldr     x9, [x19, #CTX_SUB_OUT_PTR]
    mov     x10, x25
    ldr     w11, [x19, #CTX_N_EMBD]
.Lmoe_sh_add4:
    cmp     w11, #4
    b.lo    .Lmoe_sh_add1
    ldr     q1, [x9]
    ldr     q2, [x10], #16
    fadd    v1.4s, v1.4s, v2.4s
    str     q1, [x9], #16
    sub     w11, w11, #4
    b       .Lmoe_sh_add4
.Lmoe_sh_add1:
    cbz     w11, .Lmoe_ok
    ldr     s1, [x9]
    ldr     s2, [x10], #4
    fadd    s1, s1, s2
    str     s1, [x9], #4
    sub     w11, w11, #1
    b       .Lmoe_sh_add1

.Lmoe_ok:
    mov     x0, #0
.Lmoe_ret:
    ldr     d8,       [sp, #96]
    ldr     x30,      [sp, #80]
    ldp     x27, x28, [sp, #64]
    ldp     x25, x26, [sp, #48]
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp, #0]
    add     sp, sp, #624
    ret

    .section .rodata
    .balign 8
.Lrouter_consts:
    .word   0xff800000              // +0: -INFINITY
    .word   0x38800000              // +4: 6.103515625e-5f (FP16 min normal clamp in llama-graph.cpp:2590)
