// Freestanding ARMv8.2-A + dotprod kernel unit-test harness with AAPCS64 callee-saved
// register canary verification (x19-x28 and d8-d15) around every kernel invocation.
// Driven over stdin/stdout binary command frames by tests/test_kernels.py.

.include "constants.inc"

.equ ARENA_BYTES,       (4 * 1024 * 1024)
.equ STATUS_ABI_FAIL,   -999

    .text
    .global _start
_start:
    // Allocate 3 x 4 MiB anonymous arenas: in_buf, out_buf, scratch_buf
    mov     x0, #ARENA_BYTES
    bl      sys_mmap_anon
    cmn     x0, #4095
    b.hi    .Ltk_fatal
    adrp    x19, g_tk_in
    add     x19, x19, :lo12:g_tk_in
    str     x0, [x19, #0]

    mov     x0, #ARENA_BYTES
    bl      sys_mmap_anon
    cmn     x0, #4095
    b.hi    .Ltk_fatal
    str     x0, [x19, #8]

    mov     x0, #ARENA_BYTES
    bl      sys_mmap_anon
    cmn     x0, #4095
    b.hi    .Ltk_fatal
    str     x0, [x19, #16]

.Ltk_cmd_loop:
    // Read 8-byte request header: [uint32 op_id, uint32 payload_len]
    mov     x0, #0
    adrp    x1, g_req_hdr
    add     x1, x1, :lo12:g_req_hdr
    mov     x2, #8
    bl      sys_read_exact
    cmp     x0, #1
    b.eq    .Ltk_clean_exit
    cbnz    x0, .Ltk_fatal

    adrp    x9, g_req_hdr
    add     x9, x9, :lo12:g_req_hdr
    ldr     w20, [x9, #0]           // op_id
    ldr     w21, [x9, #4]           // payload_len

    cbz     w20, .Ltk_clean_exit
    cmp     w21, #ARENA_BYTES
    b.hi    .Ltk_fatal

    cbz     w21, .Ltk_dispatch
    mov     x0, #0
    ldr     x1, [x19, #0]           // in_buf
    uxtw    x2, w21
    bl      sys_read_exact
    cbnz    x0, .Ltk_fatal

.Ltk_dispatch:
    // Reset canary failure flag and stack argv
    str     wzr, [x19, #24]         // g_canary_failed = 0
    add     x9, x19, #32            // g_stack_argv[0..5]
    stp     xzr, xzr, [x9, #0]
    stp     xzr, xzr, [x9, #16]
    stp     xzr, xzr, [x9, #32]

    ldr     x22, [x19, #0]          // in_buf
    ldr     x23, [x19, #8]          // out_buf
    ldr     x24, [x19, #16]         // scr_buf
    mov     w25, #0                 // out_len
    mov     w26, #0                 // status

    cmp     w20, #1
    b.eq    .Lop_rmsnorm
    cmp     w20, #2
    b.eq    .Lop_q8_0_gemv
    cmp     w20, #3
    b.eq    .Lop_q4_0_gemv
    cmp     w20, #4
    b.eq    .Lop_iq1s_gemv
    cmp     w20, #5
    b.eq    .Lop_iq2xxs_gemv
    cmp     w20, #6
    b.eq    .Lop_swiglu
    cmp     w20, #7
    b.eq    .Lop_sinkhorn
    cmp     w20, #8
    b.eq    .Lop_hc_suite
    cmp     w20, #9
    b.eq    .Lop_hadamard
    cmp     w20, #10
    b.eq    .Lop_rope
    cmp     w20, #11
    b.eq    .Lop_router
    cmp     w20, #12
    b.eq    .Lop_attn_mha
    cmp     w20, #13
    b.eq    .Lop_comp_overlap4
    cmp     w20, #14
    b.eq    .Lop_comp_hca128
    cmp     w20, #15
    b.eq    .Lop_lid_topk
    cmp     w20, #16
    b.eq    .Lop_argmax
    cmp     w20, #17
    b.eq    .Lop_store_hdr
    cmp     w20, #18
    b.eq    .Lop_patch_lowrank
    cmp     w20, #19
    b.eq    .Lop_patch_hdr

    mov     w26, #-22               // -EINVAL
    b       .Ltk_send_resp

// ----------------------------------------------------------------------------
// op 1: rmsnorm_f32
// ----------------------------------------------------------------------------
.Lop_rmsnorm:
    ldr     w3, [x22, #0]           // n
    ldr     w4, [x22, #4]           // has_weight
    ldr     s0, [x22, #8]           // eps
    add     x1, x22, #12            // src
    add     x5, x1, w3, uxtw #2     // weight ptr
    cmp     w4, #0
    csel    x2, x5, xzr, ne
    mov     x0, x23                 // dst = out_buf
    uxtw    x3, w3
    lsl     w25, w3, #2             // out_len = 4 * n
    adrp    x16, rmsnorm_f32
    add     x16, x16, :lo12:rmsnorm_f32
    bl      invoke_with_canary
    b       .Ltk_send_resp

// ----------------------------------------------------------------------------
// op 2: quantize_row_q8_0 + gemv_q8_0_q8_0
// ----------------------------------------------------------------------------
.Lop_q8_0_gemv:
    ldr     w9,  [x22, #0]          // n_in
    ldr     w10, [x22, #4]          // n_out
    lsr     w11, w9, #5             // nb = n_in / 32
    mov     w12, #34
    mul     w11, w11, w12           // q8_row_bytes

    mov     x0, x23                 // x_q8_0 written directly to out_buf[0..q8_row_bytes-1]
    add     x1, x22, #8             // x_f32
    uxtw    x2, w9
    stp     w9, w10, [sp, #-32]!
    str     w11, [sp, #16]
    adrp    x16, quantize_row_q8_0
    add     x16, x16, :lo12:quantize_row_q8_0
    bl      invoke_with_canary

    ldp     w9, w10, [sp]
    ldr     w11, [sp, #16]
    add     sp, sp, #32

    add     x0, x23, w11, uxtw      // dst_f32 = out_buf + q8_row_bytes
    add     x1, x22, #8
    add     x1, x1, w9, uxtw #2     // w_q8_0
    mov     x2, x23                 // x_q8_0
    uxtw    x3, w9
    uxtw    x4, w10
    add     w25, w11, w10, lsl #2   // out_len
    adrp    x16, gemv_q8_0_q8_0
    add     x16, x16, :lo12:gemv_q8_0_q8_0
    bl      invoke_with_canary
    b       .Ltk_send_resp

// ----------------------------------------------------------------------------
// op 3: quantize_row_q8_0 + gemv_q4_0_q8_0
// ----------------------------------------------------------------------------
.Lop_q4_0_gemv:
    ldr     w9,  [x22, #0]          // n_in
    ldr     w10, [x22, #4]          // n_out
    mov     x0, x24                 // x_q8_0 in scr_buf
    add     x1, x22, #8
    uxtw    x2, w9
    stp     w9, w10, [sp, #-16]!
    adrp    x16, quantize_row_q8_0
    add     x16, x16, :lo12:quantize_row_q8_0
    bl      invoke_with_canary
    ldp     w9, w10, [sp], #16

    mov     x0, x23                 // dst_f32
    add     x1, x22, #8
    add     x1, x1, w9, uxtw #2     // w_q4_0
    mov     x2, x24                 // x_q8_0
    uxtw    x3, w9
    uxtw    x4, w10
    lsl     w25, w10, #2
    adrp    x16, gemv_q4_0_q8_0
    add     x16, x16, :lo12:gemv_q4_0_q8_0
    bl      invoke_with_canary
    b       .Ltk_send_resp

// ----------------------------------------------------------------------------
// op 4: quantize_row_q8_K + gemv_iq1_s_q8_K
// ----------------------------------------------------------------------------
.Lop_iq1s_gemv:
    ldr     w9,  [x22, #0]          // n_in
    ldr     w10, [x22, #4]          // n_out
    lsr     w11, w9, #8             // nb = n_in / 256
    mov     w12, #292
    mul     w11, w11, w12           // q8K_row_bytes

    mov     x0, x23                 // x_q8_K in out_buf
    add     x1, x22, #8
    uxtw    x2, w9
    stp     w9, w10, [sp, #-32]!
    str     w11, [sp, #16]
    adrp    x16, quantize_row_q8_K
    add     x16, x16, :lo12:quantize_row_q8_K
    bl      invoke_with_canary
    ldp     w9, w10, [sp]
    ldr     w11, [sp, #16]
    add     sp, sp, #32

    add     x0, x23, w11, uxtw      // dst_f32
    add     x1, x22, #8
    add     x1, x1, w9, uxtw #2     // w_iq1s
    mov     x2, x23                 // x_q8_K
    uxtw    x3, w9
    uxtw    x4, w10
    add     w25, w11, w10, lsl #2
    adrp    x16, gemv_iq1_s_q8_K
    add     x16, x16, :lo12:gemv_iq1_s_q8_K
    bl      invoke_with_canary
    b       .Ltk_send_resp

// ----------------------------------------------------------------------------
// op 5: quantize_row_q8_K + gemv_iq2_xxs_q8_K
// ----------------------------------------------------------------------------
.Lop_iq2xxs_gemv:
    ldr     w9,  [x22, #0]          // n_in
    ldr     w10, [x22, #4]          // n_out
    mov     x0, x24                 // x_q8_K in scr_buf
    add     x1, x22, #8
    uxtw    x2, w9
    stp     w9, w10, [sp, #-16]!
    adrp    x16, quantize_row_q8_K
    add     x16, x16, :lo12:quantize_row_q8_K
    bl      invoke_with_canary
    ldp     w9, w10, [sp], #16

    mov     x0, x23                 // dst_f32
    add     x1, x22, #8
    add     x1, x1, w9, uxtw #2     // w_iq2xxs
    mov     x2, x24                 // x_q8_K
    uxtw    x3, w9
    uxtw    x4, w10
    lsl     w25, w10, #2
    adrp    x16, gemv_iq2_xxs_q8_K
    add     x16, x16, :lo12:gemv_iq2_xxs_q8_K
    bl      invoke_with_canary
    b       .Ltk_send_resp

// ----------------------------------------------------------------------------
// op 6: swiglu_clamp_f32
// ----------------------------------------------------------------------------
.Lop_swiglu:
    ldr     w3, [x22, #0]           // n
    ldr     s0, [x22, #4]           // limit
    mov     x0, x23
    add     x1, x22, #8             // gate
    add     x2, x1, w3, uxtw #2     // up
    uxtw    x3, w3
    lsl     w25, w3, #2
    adrp    x16, swiglu_clamp_f32
    add     x16, x16, :lo12:swiglu_clamp_f32
    bl      invoke_with_canary
    b       .Ltk_send_resp

// ----------------------------------------------------------------------------
// op 7: sinkhorn_4x4_f32
// ----------------------------------------------------------------------------
.Lop_sinkhorn:
    mov     x0, x23
    add     x1, x22, #8
    mov     x2, #64
    bl      mem_copy

    mov     x0, x23
    ldr     w1, [x22, #0]           // iters
    ldr     s0, [x22, #4]           // eps
    mov     w25, #64
    adrp    x16, sinkhorn_4x4_f32
    add     x16, x16, :lo12:sinkhorn_4x4_f32
    bl      invoke_with_canary
    b       .Ltk_send_resp

// ----------------------------------------------------------------------------
// op 8: hc_pre_4_f32 + hc_post_4_f32 + hc_head_4_f32 (F32 weights)
// ----------------------------------------------------------------------------
.Lop_hc_suite:
    ldr     w9,  [x22, #0]          // n_embd
    ldr     w10, [x22, #4]          // iters
    // Input pointers:
    add     x11, x22, #16           // streams [4*n_embd]
    lsl     w12, w9, #4             // 16 * n_embd bytes
    add     x13, x11, w12, uxtw     // fn_w [24 * 4 * n_embd] (384 * n_embd B)
    mov     w14, #384
    umull   x14, w9, w14
    add     x14, x13, x14           // base [24] (96 B)
    add     x15, x14, #96           // scale [3] (12 B)
    // Output pointers in out_buf (x23):
    // cur_out [n_embd] (+0)
    // post_out [4] (+4*n_embd)
    // comb_out [16] (+4*n_embd + 16)
    // new_streams [4*n_embd] (+4*n_embd + 80)
    // head_out [n_embd] (+20*n_embd + 80)
    uxtw    x0, w9
    str     x0, [x19, #32]          // argv[0] = n_embd
    uxtw    x0, w10
    str     x0, [x19, #40]          // argv[1] = sinkhorn_iters
    str     x24, [x19, #48]         // argv[2] = norm_scratch (scr_buf)
    add     x0, x24, #65536
    str     x0, [x19, #56]          // argv[3] = q8_0_scratch
    add     x0, x24, #131072
    str     x0, [x19, #64]          // argv[4] = q8_K_scratch

    mov     x0, x23                 // cur_out
    add     x1, x23, w9, uxtw #2    // post_out
    add     x2, x1, #16             // comb_out
    mov     x3, x11                 // streams
    mov     x4, x13                 // fn_w
    mov     w5, #GGML_TYPE_F32
    mov     x6, x14                 // base
    mov     x7, x15                 // scale
    ldr     s0, [x22, #8]           // rms_eps
    ldr     s1, [x22, #12]          // hc_eps
    adrp    x16, hc_pre_4_f32
    add     x16, x16, :lo12:hc_pre_4_f32
    bl      invoke_with_canary

    // Copy streams -> new_streams slot in out_buf, then run hc_post_4_f32 in-place
    ldr     w9, [x22, #0]
    add     x10, x23, w9, uxtw #2
    add     x10, x10, #80           // new_streams dst
    mov     x0, x10
    add     x1, x22, #16            // orig streams
    lsl     x2, x9, #4              // 16 * n_embd bytes
    bl      mem_copy

    ldr     w9, [x22, #0]
    add     x11, x22, #16
    lsl     w12, w9, #4
    add     x13, x11, w12, uxtw
    mov     w14, #384
    umull   x14, w9, w14
    add     x14, x13, x14
    add     x15, x14, #108          // sub_out [n_embd] (after base 96B + scale 12B)

    add     x2, x23, w9, uxtw #2    // post_out
    add     x3, x2, #16             // comb_out
    add     x0, x2, #80             // new_streams
    mov     x1, x15                 // sub_out
    uxtw    x4, w9                  // n_embd
    adrp    x16, hc_post_4_f32
    add     x16, x16, :lo12:hc_post_4_f32
    bl      invoke_with_canary

    // Run hc_head_4_f32 on new_streams -> head_out
    ldr     w9, [x22, #0]
    add     x11, x22, #16
    lsl     w12, w9, #4
    add     x13, x11, w12, uxtw
    mov     w14, #384
    umull   x14, w9, w14
    add     x14, x13, x14
    add     x15, x14, #108          // sub_out
    add     x15, x15, w9, uxtw #2   // head_fn [4 * 4 * n_embd] = 64 * n_embd B
    lsl     w12, w9, #6
    add     x4, x15, w12, uxtw      // head_base [4] (16 B)
    add     x5, x4, #16             // head_scale [1]

    add     x9, x24, #65536
    str     x9, [x19, #32]          // argv[0] = q8_0_scratch
    add     x9, x24, #131072
    str     x9, [x19, #40]          // argv[1] = q8_K_scratch

    ldr     w9, [x22, #0]
    add     x1, x23, w9, uxtw #2
    add     x1, x1, #80             // new_streams
    lsl     w12, w9, #4
    add     x0, x1, w12, uxtw       // head_out
    mov     x2, x15                 // head_fn
    mov     w3, #GGML_TYPE_F32
    uxtw    x6, w9                  // n_embd
    mov     x7, x24                 // norm_scratch
    ldr     s0, [x22, #8]           // rms_eps
    ldr     s1, [x22, #12]          // hc_eps
    adrp    x16, hc_head_4_f32
    add     x16, x16, :lo12:hc_head_4_f32
    bl      invoke_with_canary

    ldr     w9, [x22, #0]
    mov     w10, #24
    mul     w25, w9, w10
    add     w25, w25, #80           // 24 * n_embd + 80 bytes
    b       .Ltk_send_resp

// ----------------------------------------------------------------------------
// op 9: hadamard_f32
// ----------------------------------------------------------------------------
.Lop_hadamard:
    ldr     w9, [x22, #0]           // n
    lsl     w25, w9, #2
    mov     x0, x23
    add     x1, x22, #4
    uxtw    x2, w25
    bl      mem_copy

    ldr     w9, [x22, #0]
    mov     x0, x23
    uxtw    x1, w9
    adrp    x16, hadamard_f32
    add     x16, x16, :lo12:hadamard_f32
    bl      invoke_with_canary
    b       .Ltk_send_resp

// ----------------------------------------------------------------------------
// op 10: init_yarn_inv_freq + apply_rope_norm_f32
// ----------------------------------------------------------------------------
.Lop_rope:
    ldr     w1, [x22, #8]           // rope_dim
    ldr     w2, [x22, #12]          // n_ctx_orig
    ldr     s0, [x22, #24]          // freq_base
    ldr     s1, [x22, #28]          // freq_scale
    ldr     s2, [x22, #32]          // beta_fast
    ldr     s3, [x22, #36]          // beta_slow
    ldr     s4, [x22, #40]          // ext_factor
    mov     x0, x23                 // inv_freq written at out_buf[0 .. rope_dim/2 - 1]
    adrp    x16, init_yarn_inv_freq
    add     x16, x16, :lo12:init_yarn_inv_freq
    bl      invoke_with_canary

    ldr     w1, [x22, #0]           // n_heads
    ldr     w2, [x22, #4]           // head_dim
    ldr     w3, [x22, #8]           // rope_dim
    lsr     w9, w3, #1              // n_pairs
    lsl     w9, w9, #2              // inv_freq_bytes
    mul     w10, w1, w2
    lsl     w10, w10, #2            // data_bytes
    add     w25, w9, w10            // total out_len

    add     x0, x23, w9, uxtw       // data_out
    add     x1, x22, #44            // data_in
    uxtw    x2, w10
    bl      mem_copy

    ldr     w1, [x22, #0]           // n_heads
    ldr     w2, [x22, #4]           // head_dim
    ldr     w3, [x22, #8]           // rope_dim
    ldr     w4, [x22, #16]          // pos
    ldr     s0, [x22, #20]          // sin_sign
    lsr     w9, w3, #1
    add     x0, x23, w9, uxtw #2    // data_out
    mov     x5, x23                 // inv_freq
    adrp    x16, apply_rope_norm_f32
    add     x16, x16, :lo12:apply_rope_norm_f32
    bl      invoke_with_canary
    b       .Ltk_send_resp

// ----------------------------------------------------------------------------
// op 11: router_select_and_weigh
// ----------------------------------------------------------------------------
.Lop_router:
    ldr     w9,  [x22, #0]          // n_embd
    ldr     w10, [x22, #4]          // n_experts
    ldr     w11, [x22, #8]          // top_k
    ldr     w7,  [x22, #12]         // token_id
    ldr     w12, [x22, #16]         // is_hash
    ldr     w13, [x22, #20]         // has_bias
    ldr     s0,  [x22, #24]         // routed_scale

    uxtw    x14, w9
    str     x14, [x19, #32]         // argv[0] = n_embd
    uxtw    x14, w10
    str     x14, [x19, #40]         // argv[1] = n_experts
    uxtw    x14, w11
    str     x14, [x19, #48]         // argv[2] = top_k
    str     x24, [x19, #56]         // argv[3] = probs_scratch
    add     x14, x24, #65536
    str     x14, [x19, #64]         // argv[4] = q8_0_scratch
    add     x14, x24, #131072
    str     x14, [x19, #72]         // argv[5] = q8_K_scratch

    add     x2, x22, #28            // ffn_norm
    add     x3, x2, w9, uxtw #2     // gate_inp
    umull   x14, w9, w10
    add     x15, x3, x14, lsl #2    // tid2eid buffer
    add     w14, w7, #1
    umull   x14, w14, w11
    add     x6, x15, x14, lsl #2    // exp_bias buffer

    cmp     w12, #0
    csel    x5, x15, xzr, ne        // tid2eid_or_null
    cmp     w13, #0
    csel    x6, x6, xzr, ne         // exp_bias_or_null

    mov     x0, x23                 // sel_out [top_k]
    add     x1, x23, w11, uxtw #2   // weights_out [top_k]
    mov     w4, #GGML_TYPE_F32
    lsl     w25, w11, #3            // 8 * top_k bytes
    adrp    x16, router_select_and_weigh
    add     x16, x16, :lo12:router_select_and_weigh
    bl      invoke_with_canary
    b       .Ltk_send_resp

// ----------------------------------------------------------------------------
// op 12: attn_sink_mha_f32
// ----------------------------------------------------------------------------
.Lop_attn_mha:
    ldr     w4, [x22, #0]           // n_heads
    ldr     w5, [x22, #4]           // head_dim
    ldr     w6, [x22, #8]           // n_keys
    add     x1, x22, #12            // q
    umull   x9, w4, w5
    add     x2, x1, x9, lsl #2      // keys
    umull   x10, w6, w5
    add     x3, x2, x10, lsl #2     // sinks
    mov     x0, x23                 // out
    mov     x7, x24                 // scores_scratch
    lsl     w25, w9, #2
    adrp    x16, attn_sink_mha_f32
    add     x16, x16, :lo12:attn_sink_mha_f32
    bl      invoke_with_canary
    b       .Ltk_send_resp

// ----------------------------------------------------------------------------
// op 13: compress_overlap4_block_f32
// ----------------------------------------------------------------------------
.Lop_comp_overlap4:
    ldr     w3,  [x22, #0]          // block_idx
    ldr     w4,  [x22, #4]          // dim
    ldr     w7,  [x22, #8]          // rope_dim
    ldr     w9,  [x22, #12]         // do_hadamard
    ldr     s0,  [x22, #16]         // rms_eps
    uxtw    x9, w9
    str     x9, [x19, #32]          // argv[0] = do_hadamard

    add     x1, x22, #20            // st_kv [8 * 2 * dim]
    lsl     w10, w4, #6             // 16 * dim * 4 = 64 * dim bytes
    add     x2, x1, w10, uxtw       // st_sc
    add     x5, x2, w10, uxtw       // norm_w [dim]
    add     x6, x5, w4, uxtw #2     // inv_freq [rope_dim / 2]
    mov     x0, x23                 // out_vec
    lsl     w25, w4, #2
    adrp    x16, compress_overlap4_block_f32
    add     x16, x16, :lo12:compress_overlap4_block_f32
    bl      invoke_with_canary
    b       .Ltk_send_resp

// ----------------------------------------------------------------------------
// op 14: compress_hca128_block_f32
// ----------------------------------------------------------------------------
.Lop_comp_hca128:
    ldr     w3, [x22, #0]           // block_idx
    ldr     w4, [x22, #4]           // head_dim
    ldr     w7, [x22, #8]           // rope_dim
    ldr     s0, [x22, #12]          // rms_eps
    add     x1, x22, #16            // st_kv [128 * head_dim]
    lsl     w10, w4, #9             // 512 * head_dim bytes
    add     x2, x1, w10, uxtw       // st_sc
    add     x5, x2, w10, uxtw       // norm_w
    add     x6, x5, w4, uxtw #2     // inv_freq
    mov     x0, x23
    lsl     w25, w4, #2
    adrp    x16, compress_hca128_block_f32
    add     x16, x16, :lo12:compress_hca128_block_f32
    bl      invoke_with_canary
    b       .Ltk_send_resp

// ----------------------------------------------------------------------------
// op 15: lid_select_topk_f32
// ----------------------------------------------------------------------------
.Lop_lid_topk:
    ldr     w4, [x22, #0]           // n_visible
    ldr     w5, [x22, #4]           // idx_heads
    ldr     w6, [x22, #8]           // idx_dim
    ldr     w7, [x22, #12]          // top_k
    ldr     w9, [x22, #16]          // kv_is_f16
    uxtw    x9, w9
    str     x9,  [x19, #32]         // argv[0] = kv_is_f16
    str     x24, [x19, #40]         // argv[1] = scratch

    add     x1, x22, #20            // lid_q
    umull   x10, w5, w6
    add     x2, x1, x10, lsl #2     // lid_w
    add     x3, x2, w5, uxtw #2     // lid_cache_base
    add     x0, x23, #4             // top_idxs_out at out_buf + 4
    adrp    x16, lid_select_topk_f32
    add     x16, x16, :lo12:lid_select_topk_f32
    bl      invoke_with_canary
    str     w0, [x23, #0]           // k_sel
    lsl     w25, w0, #2
    add     w25, w25, #4
    b       .Ltk_send_resp

// ----------------------------------------------------------------------------
// op 16: argmax_f32
// ----------------------------------------------------------------------------
.Lop_argmax:
    ldr     w1, [x22, #0]           // n_vocab
    add     x0, x22, #4             // logits
    adrp    x16, argmax_f32
    add     x16, x16, :lo12:argmax_f32
    bl      invoke_with_canary
    str     w0, [x23, #0]
    mov     w25, #4
    b       .Ltk_send_resp

// ----------------------------------------------------------------------------
// op 17: store_check_header
// ----------------------------------------------------------------------------
.Lop_store_hdr:
    ldr     x1, [x22, #0]           // actual_size
    add     x0, x22, #8             // hdr[4096]
    adrp    x16, store_check_header
    add     x16, x16, :lo12:store_check_header
    bl      invoke_with_canary
    str     x0, [x23, #0]
    mov     w25, #8
    b       .Ltk_send_resp

// ----------------------------------------------------------------------------
// op 18: patch_apply_lowrank_f32
// ----------------------------------------------------------------------------
.Lop_patch_lowrank:
    ldr     w4, [x22, #0]           // rank
    ldr     w5, [x22, #4]           // d_in
    ldr     w6, [x22, #8]           // d_out
    ldr     s0, [x22, #12]          // alpha
    add     x1, x22, #16            // y_init
    mov     x0, x23                 // out_buf
    uxtw    x2, w6
    lsl     x2, x2, #2              // 4 * d_out
    mov     w25, w2                 // out_len
    sub     sp, sp, #32
    stp     x4, x5, [sp, #0]
    str     x6,     [sp, #16]
    str     s0,     [sp, #24]
    bl      mem_copy
    ldp     x4, x5, [sp, #0]
    ldr     x6,     [sp, #16]
    ldr     s0,     [sp, #24]
    add     sp, sp, #32

    add     x1, x22, #16
    add     x1, x1, w6, uxtw #2     // h_in
    add     x2, x1, w5, uxtw #2     // v_mat
    umull   x9, w4, w5
    add     x3, x2, x9, lsl #2      // u_mat
    mov     x0, x23                 // y_inout = out_buf
    adrp    x16, patch_apply_lowrank_f32
    add     x16, x16, :lo12:patch_apply_lowrank_f32
    bl      invoke_with_canary
    b       .Ltk_send_resp

// ----------------------------------------------------------------------------
// op 19: patch_check_header
// ----------------------------------------------------------------------------
.Lop_patch_hdr:
    ldr     x1, [x22, #0]           // actual_size
    add     x0, x22, #8             // hdr[128+]
    mov     x2, #0                  // ctx_or_null = NULL
    adrp    x16, patch_check_header
    add     x16, x16, :lo12:patch_check_header
    bl      invoke_with_canary
    str     x0, [x23, #0]
    mov     w25, #8
    b       .Ltk_send_resp

// ----------------------------------------------------------------------------
// Send 8-byte response header + out_len bytes
// ----------------------------------------------------------------------------
.Ltk_send_resp:
    ldr     w9, [x19, #24]          // g_canary_failed
    cbz     w9, .Ltk_status_ok
    mov     w26, #STATUS_ABI_FAIL
.Ltk_status_ok:
    adrp    x9, g_resp_hdr
    add     x9, x9, :lo12:g_resp_hdr
    str     w26, [x9, #0]
    str     w25, [x9, #4]

    mov     x0, #1
    mov     x1, x9
    mov     x2, #8
    bl      sys_write_all
    cbnz    x0, .Ltk_fatal

    cbz     w25, .Ltk_cmd_loop
    mov     x0, #1
    mov     x1, x23
    uxtw    x2, w25
    bl      sys_write_all
    cbnz    x0, .Ltk_fatal
    b       .Ltk_cmd_loop

.Ltk_clean_exit:
    mov     x0, #0
    b       sys_exit

.Ltk_fatal:
    mov     x0, #2
    b       sys_exit

// ============================================================================
// invoke_with_canary:
// Calls target function in x16 with x0..x7 and s0..s4 intact, 48 B of stack args
// copied from g_stack_argv[0..5], and verifies all 18 AAPCS64 callee-saved
// registers (x19..x28, d8..d15) are bit-identically preserved by the callee.
// ============================================================================
invoke_with_canary:
    stp     x19, x20, [sp, #-160]!
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    stp     x25, x26, [sp, #48]
    stp     x27, x28, [sp, #64]
    stp     x29, x30, [sp, #80]
    stp     d8,  d9,  [sp, #96]
    stp     d10, d11, [sp, #112]
    stp     d12, d13, [sp, #128]
    stp     d14, d15, [sp, #144]

    // Copy 48 B of stack arguments into newly allocated [sp - 48]
    adrp    x9, g_tk_in
    add     x9, x9, :lo12:g_tk_in
    sub     sp, sp, #48
    ldp     x10, x11, [x9, #32]
    stp     x10, x11, [sp, #0]
    ldp     x10, x11, [x9, #48]
    stp     x10, x11, [sp, #16]
    ldp     x10, x11, [x9, #64]
    stp     x10, x11, [sp, #32]

    // Populate x19..x28 and d8..d15 with distinct 64-bit canaries
    adrp    x9, .Lcanary_tbl
    add     x9, x9, :lo12:.Lcanary_tbl
    ldp     x19, x20, [x9, #0]
    ldp     x21, x22, [x9, #16]
    ldp     x23, x24, [x9, #32]
    ldp     x25, x26, [x9, #48]
    ldp     x27, x28, [x9, #64]
    ldp     d8,  d9,  [x9, #80]
    ldp     d10, d11, [x9, #96]
    ldp     d12, d13, [x9, #112]
    ldp     d14, d15, [x9, #128]

    blr     x16

    add     sp, sp, #48

    // Check all 18 callee-saved registers without disturbing x0 or s0
    adrp    x9, .Lcanary_tbl
    add     x9, x9, :lo12:.Lcanary_tbl
    mov     x12, #0

    ldp     x10, x11, [x9, #0]
    eor     x10, x10, x19
    eor     x11, x11, x20
    orr     x12, x12, x10
    orr     x12, x12, x11

    ldp     x10, x11, [x9, #16]
    eor     x10, x10, x21
    eor     x11, x11, x22
    orr     x12, x12, x10
    orr     x12, x12, x11

    ldp     x10, x11, [x9, #32]
    eor     x10, x10, x23
    eor     x11, x11, x24
    orr     x12, x12, x10
    orr     x12, x12, x11

    ldp     x10, x11, [x9, #48]
    eor     x10, x10, x25
    eor     x11, x11, x26
    orr     x12, x12, x10
    orr     x12, x12, x11

    ldp     x10, x11, [x9, #64]
    eor     x10, x10, x27
    eor     x11, x11, x28
    orr     x12, x12, x10
    orr     x12, x12, x11

    ldp     x10, x11, [x9, #80]
    fmov    x13, d8
    fmov    x14, d9
    eor     x10, x10, x13
    eor     x11, x11, x14
    orr     x12, x12, x10
    orr     x12, x12, x11

    ldp     x10, x11, [x9, #96]
    fmov    x13, d10
    fmov    x14, d11
    eor     x10, x10, x13
    eor     x11, x11, x14
    orr     x12, x12, x10
    orr     x12, x12, x11

    ldp     x10, x11, [x9, #112]
    fmov    x13, d12
    fmov    x14, d13
    eor     x10, x10, x13
    eor     x11, x11, x14
    orr     x12, x12, x10
    orr     x12, x12, x11

    ldp     x10, x11, [x9, #128]
    fmov    x13, d14
    fmov    x14, d15
    eor     x10, x10, x13
    eor     x11, x11, x14
    orr     x12, x12, x10
    orr     x12, x12, x11

    cbz     x12, .Liwc_ok
    adrp    x9, g_tk_in
    add     x9, x9, :lo12:g_tk_in
    mov     w10, #1
    str     w10, [x9, #24]          // g_canary_failed = 1

.Liwc_ok:
    ldp     d14, d15, [sp, #144]
    ldp     d12, d13, [sp, #128]
    ldp     d10, d11, [sp, #112]
    ldp     d8,  d9,  [sp, #96]
    ldp     x29, x30, [sp, #80]
    ldp     x27, x28, [sp, #64]
    ldp     x25, x26, [sp, #48]
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #160
    ret

    .section .rodata
    .balign 16
.Lcanary_tbl:
    .quad   0xa1b2c3d4e5f60719
    .quad   0x1928374655647382
    .quad   0xf0e1d2c3b4a59687
    .quad   0x8877665544332211
    .quad   0xdeadbeefcafef00d
    .quad   0x0123456789abcdef
    .quad   0x55aa55aa33cc33cc
    .quad   0x9e3779b97f4a7c15
    .quad   0xbf58476d1ce4e5b9
    .quad   0x94d049bb133111eb
    .quad   0x3ff5555555555555
    .quad   0xc00921fb54442d18
    .quad   0x3fe62e42fefa39ef
    .quad   0x4014000000000000
    .quad   0xbfe999999999999a
    .quad   0x3fd3333333333333
    .quad   0x402abd70a3d70a3d
    .quad   0xc01b333333333333

    .bss
    .balign 16
g_tk_in:
    .skip   8                       // +0  in_buf
    .skip   8                       // +8  out_buf
    .skip   8                       // +16 scr_buf
    .skip   8                       // +24 g_canary_failed (u32 + pad)
    .skip   48                      // +32 g_stack_argv[6]
g_req_hdr:
    .skip   8
g_resp_hdr:
    .skip   8
