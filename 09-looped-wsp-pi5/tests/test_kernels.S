// Freestanding ARMv8.2-A kernel unit-test harness with AAPCS64 callee-saved
// register canary verification (x19-x28 and d8-d15) around every kernel call.
// Mirrors Substrate 08-intellect4-pi5/tests/test_kernels.S.

.include "constants.inc"

.equ ARENA_BYTES,       (4 * 1024 * 1024)
.equ STATUS_ABI_FAIL,   -999

    .text
    .global _start
_start:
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
    ldr     x1, [x19, #0]
    uxtw    x2, w21
    bl      sys_read_exact
    cbnz    x0, .Ltk_fatal

.Ltk_dispatch:
    str     wzr, [x19, #24]         // g_canary_failed = 0
    ldr     x22, [x19, #0]          // in_buf
    ldr     x23, [x19, #8]          // out_buf
    ldr     x24, [x19, #16]         // scr_buf
    mov     w25, #0                 // out_len
    mov     w26, #0                 // status

    cmp     w20, #1
    b.eq    .Lop_exp_f64
    cmp     w20, #2
    b.eq    .Lop_softmax_f64
    cmp     w20, #3
    b.eq    .Lop_argmax_f64
    cmp     w20, #4
    b.eq    .Lop_memeq_u64
    cmp     w20, #5
    b.eq    .Lop_spmm_csc
    cmp     w20, #6
    b.eq    .Lop_mlp_fused
    cmp     w20, #7
    b.eq    .Lop_attn_head
    cmp     w20, #8
    b.eq    .Lop_attn_grid5x5
    cmp     w20, #9
    b.eq    .Lop_store_check

    mov     w26, #-22
    b       .Ltk_send_resp

// op 1: wsp_exp_f64 on vector [u32 n, u32 pad, f64[n]]
.Lop_exp_f64:
    ldr     w9, [x22, #0]
    add     x10, x22, #8
    mov     x11, #0
.Loe_lp:
    cmp     x11, w9, uxtw
    b.hs    .Loe_done
    ldr     d0, [x10, x11, lsl #3]
    stp     x9, x10, [sp, #-32]!
    str     x11, [sp, #16]
    adrp    x16, wsp_exp_f64
    add     x16, x16, :lo12:wsp_exp_f64
    bl      invoke_with_canary
    ldr     x11, [sp, #16]
    ldp     x9, x10, [sp], #32
    str     d0, [x23, x11, lsl #3]
    add     x11, x11, #1
    b       .Loe_lp
.Loe_done:
    lsl     w25, w9, #3
    b       .Ltk_send_resp

// op 2: wsp_softmax_f64 [u32 n, u32 pad, f64[n]]
.Lop_softmax_f64:
    ldr     w9, [x22, #0]
    add     x10, x22, #8
    mov     x11, #0
.Los_cp:
    cmp     x11, w9, uxtw
    b.hs    .Los_go
    ldr     d0, [x10, x11, lsl #3]
    str     d0, [x23, x11, lsl #3]
    add     x11, x11, #1
    b       .Los_cp
.Los_go:
    mov     x0, x23
    uxtw    x1, w9
    lsl     w25, w9, #3
    adrp    x16, wsp_softmax_f64
    add     x16, x16, :lo12:wsp_softmax_f64
    bl      invoke_with_canary
    b       .Ltk_send_resp

// op 3: wsp_argmax_f64 [u32 n, u32 pad, f64[n]] -> [u64 idx]
.Lop_argmax_f64:
    ldr     w9, [x22, #0]
    add     x0, x22, #8
    uxtw    x1, w9
    adrp    x16, wsp_argmax_f64
    add     x16, x16, :lo12:wsp_argmax_f64
    bl      invoke_with_canary
    str     x0, [x23]
    mov     w25, #8
    b       .Ltk_send_resp

// op 4: wsp_memeq_u64 [u32 n_bytes, u32 pad, bytes[n_bytes] a, bytes[n_bytes] b] -> [u64 eq]
.Lop_memeq_u64:
    ldr     w9, [x22, #0]
    add     x0, x22, #8
    add     x1, x0, w9, uxtw
    uxtw    x2, w9
    adrp    x16, wsp_memeq_u64
    add     x16, x16, :lo12:wsp_memeq_u64
    bl      invoke_with_canary
    str     x0, [x23]
    mov     w25, #8
    b       .Ltk_send_resp

// op 5: wsp_spmm_csc_f64
// Payload: [u32 n_tok, u32 x_stride, u32 y_stride, u32 mode, u32 x_off, u32 y_init_off,
//           u32 mat_off, u32 base_off, ...blobs...]
.Lop_spmm_csc:
    ldr     w4, [x22, #0]           // n_tok
    ldr     w5, [x22, #4]           // x_stride
    ldr     w6, [x22, #8]           // y_stride
    ldr     w7, [x22, #12]          // mode
    ldr     w9, [x22, #16]          // x_off
    ldr     w10, [x22, #20]         // y_init_off
    ldr     w11, [x22, #24]         // mat_off
    ldr     w12, [x22, #28]         // base_off

    // Copy y_init (n_tok * y_stride * 8 B) into out_buf
    mul     w13, w4, w6
    lsl     w25, w13, #3            // out_len
    add     x14, x22, w10, uxtw
    mov     x15, #0
.Losp_cp:
    cmp     x15, w13, uxtw
    b.hs    .Losp_go
    ldr     d0, [x14, x15, lsl #3]
    str     d0, [x23, x15, lsl #3]
    add     x15, x15, #1
    b       .Losp_cp
.Losp_go:
    mov     x0, x23                 // Y
    add     x1, x22, w9, uxtw       // X
    add     x2, x22, w11, uxtw      // W (wsp_mat_t*)
    add     x3, x22, w12, uxtw      // base
    uxtw    x4, w4
    uxtw    x5, w5
    uxtw    x6, w6
    adrp    x16, wsp_spmm_csc_f64
    add     x16, x16, :lo12:wsp_spmm_csc_f64
    bl      invoke_with_canary
    b       .Ltk_send_resp

// op 6: wsp_mlp_fused_f64
// Payload: [u32 n_tok, u32 d_model, u32 x_off, u32 layer_off, u32 base_off, u32 pad, ...blobs...]
.Lop_mlp_fused:
    ldr     w4, [x22, #0]           // n_tok
    ldr     w5, [x22, #4]           // d_model
    ldr     w9, [x22, #8]           // x_off
    ldr     w10, [x22, #12]         // layer_off
    ldr     w11, [x22, #16]         // base_off
    mul     w12, w4, w5
    lsl     w25, w12, #3            // out_len

    mov     x0, x23                 // h_dst
    add     x1, x22, w9, uxtw       // h_src
    add     x2, x22, w10, uxtw      // L (wsp_layer_t*)
    add     x3, x22, w11, uxtw      // base
    uxtw    x4, w4
    uxtw    x5, w5
    adrp    x16, wsp_mlp_fused_f64
    add     x16, x16, :lo12:wsp_mlp_fused_f64
    bl      invoke_with_canary
    b       .Ltk_send_resp

// op 7: wsp_attn_head_f64
// Payload: [wsp_attn_args_t (64B), u32 q_off, u32 k_off, u32 v_off, u32 pad, ...Q, K, V...]
.Lop_attn_head:
    ldr     x9, [x22, #AARG_N_Q]
    ldr     x10, [x22, #AARG_V_STRIDE]
    mul     x11, x9, x10
    lsl     w25, w11, #3            // out_len
    ldr     w12, [x22, #64]         // q_off
    ldr     w13, [x22, #68]         // k_off
    ldr     w14, [x22, #72]         // v_off

    mov     x0, x23                 // O
    add     x1, x22, w12, uxtw      // Q
    add     x2, x22, w13, uxtw      // K
    add     x3, x22, w14, uxtw      // V
    mov     x4, x24                 // scores scratch
    mov     x5, x22                 // args
    adrp    x16, wsp_attn_head_f64
    add     x16, x16, :lo12:wsp_attn_head_f64
    bl      invoke_with_canary
    b       .Ltk_send_resp

// op 8: wsp_attn_grid5x5_f64
// Payload: [wsp_attn_args_t (64B), u32 q_off, u32 k_off, u32 v_off, u32 side, ...Q, K, V...]
.Lop_attn_grid5x5:
    ldr     x9, [x22, #AARG_N_Q]
    ldr     x10, [x22, #AARG_V_STRIDE]
    mul     x11, x9, x10
    lsl     w25, w11, #3
    ldr     w12, [x22, #64]
    ldr     w13, [x22, #68]
    ldr     w14, [x22, #72]
    ldr     w15, [x22, #76]         // side

    mov     x0, x23
    add     x1, x22, w12, uxtw
    add     x2, x22, w13, uxtw
    add     x3, x22, w14, uxtw
    mov     x4, x22                 // args
    uxtw    x5, w15                 // side
    adrp    x16, wsp_attn_grid5x5_f64
    add     x16, x16, :lo12:wsp_attn_grid5x5_f64
    bl      invoke_with_canary
    b       .Ltk_send_resp

// op 9: wsp_store_check on raw .wsp buffer (payload = raw file bytes) -> [i64 rc]
.Lop_store_check:
    mov     x0, x22
    uxtw    x1, w21
    adrp    x16, wsp_store_check
    add     x16, x16, :lo12:wsp_store_check
    bl      invoke_with_canary
    str     x0, [x23]
    mov     w25, #8
    b       .Ltk_send_resp

.Ltk_send_resp:
    ldr     w9, [x19, #24]
    cbz     w9, .Ltk_emit_hdr
    mov     w26, #STATUS_ABI_FAIL
    mov     w25, #0
.Ltk_emit_hdr:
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
    bl      sys_exit
.Ltk_fatal:
    mov     x0, #1
    bl      sys_exit

// ============================================================================
// invoke_with_canary: preserves caller frame, poisons x19..x28 and d8..d15,
// calls x16, verifies all 18 callee-saved registers without disturbing x0/d0.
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
    str     w10, [x9, #24]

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
    .skip   32
g_req_hdr:
    .skip   8
g_resp_hdr:
    .skip   8
