// Standalone zero-libc ARMv8.2-A Raspberry Pi 5 Binary: dakota-riggs-pi5
// Embeds the full compiled Stephen R. Riggs (1890) Dakota-English & English-Dakota
// Lexicon Graph (21,268 headwords, 16,227 Dakota entries, 6,579 English senses,
// 3,348 acyclic derived_from edges) as a pure SUBWSP1 v1 Looped Transformer
// (`dakota_lexicon.wsp`) + 64B-aligned UTF-8 dictionary card payload (`riggs_payload.bin`).
//
// Executes entirely via the shared ARM64 sparse Transformer kernels
// (store.o, kernels_sp.o, math.o, syscalls.o) — zero libc, zero Python, zero network.
//
// Usage:
//   dakota-riggs-pi5 [--wsp <override.wsp>] [--json] [--loops <R>] lookup <dakota_word>
//   dakota-riggs-pi5 [--wsp <override.wsp>] [--json] [--loops <R>] en <english_word>
//   dakota-riggs-pi5 [--wsp <override.wsp>] [--json] [--loops <R>] root <dakota_word>
//   dakota-riggs-pi5 [--wsp <override.wsp>] [--json] [--loops <R>] walk <dakota_word>
//   dakota-riggs-pi5 [--wsp <override.wsp>] batch
//   dakota-riggs-pi5 info

.include "constants.inc"

// RIGGSP1 payload header and 48-byte record offsets
.equ RP_HDR_N_RECORDS,      0x0C
.equ RP_HDR_N_DAKOTA,       0x10
.equ RP_HDR_N_ENGLISH,      0x14
.equ RP_HDR_TABLE_OFF,      0x18
.equ RP_HDR_TOTAL_SIZE,     0x20

.equ RP_REC_JSON_OFF,       0x00
.equ RP_REC_TEXT_OFF,       0x08
.equ RP_REC_KEY_OFF,        0x10
.equ RP_REC_JSON_LEN,       0x18
.equ RP_REC_TEXT_LEN,       0x1C
.equ RP_REC_KEY_LEN,        0x20
.equ RP_REC_PARENT_ID,      0x24
.equ RP_REC_FLAGS,          0x28
.equ RP_REC_SIZEOF,         48

.equ MODE_DAK_LOOKUP,       0
.equ MODE_EN_LOOKUP,        1
.equ MODE_DAK_ROOT_1HOP,    2
.equ MODE_DAK_ROOT_WALK,    3

    .text

// ============================================================================
// void copy_f64_local(double *dst x0, const double *src x1, uint64_t count x2)
// ============================================================================
copy_f64_local:
    lsr     x3, x2, #1
    cbz     x3, .Lcfl_tail
.Lcfl_vec:
    ldr     q0, [x1], #16
    str     q0, [x0], #16
    subs    x3, x3, #1
    b.ne    .Lcfl_vec
.Lcfl_tail:
    tbz     x2, #0, .Lcfl_done
    ldr     d0, [x1]
    str     d0, [x0]
.Lcfl_done:
    ret

// ============================================================================
// int64_t riggs_store_init_mem(wsp_ctx_t *ctx x0, const void *base x1, uint64_t size x2)
// Validates in-memory embedded SUBWSP1 store and populates ctx descriptors.
// ============================================================================
riggs_store_init_mem:
    stp     x19, x20, [sp, #-48]!
    stp     x21, x30, [sp, #16]

    mov     x19, x0                 // ctx
    mov     x20, x1                 // base
    mov     x21, x2                 // size

    mov     x9, #-1
    str     x9,  [x19, #CTX_STORE_FD]
    str     x20, [x19, #CTX_BASE_PTR]
    str     x21, [x19, #CTX_FILE_SIZE]

    mov     x0, x20
    mov     x1, x21
    bl      wsp_store_check
    cmp     x0, #0
    b.lt    .Lrsim_ret

    ldr     w2, [x20, #WSP_HDR_D_MODEL]
    str     w2, [x19, #CTX_D_MODEL]
    ldr     w3, [x20, #WSP_HDR_N_LAYERS]
    str     w3, [x19, #CTX_N_LAYERS]
    ldr     w4, [x20, #WSP_HDR_N_FIELDS]
    str     w4, [x19, #CTX_N_FIELDS]
    ldr     w5, [x20, #WSP_HDR_N_IN_FIELDS]
    str     w5, [x19, #CTX_N_IN_FIELDS]
    ldr     w5, [x20, #WSP_HDR_POS_FIELD]
    str     w5, [x19, #CTX_POS_FIELD]
    ldr     w5, [x20, #WSP_HDR_VOCAB_OUT]
    str     w5, [x19, #CTX_VOCAB_OUT]
    ldr     w5, [x20, #WSP_HDR_READOUT_MODE]
    str     w5, [x19, #CTX_READOUT_MODE]
    ldr     w5, [x20, #WSP_HDR_MASK_MODE]
    str     w5, [x19, #CTX_MASK_MODE]
    ldr     w5, [x20, #WSP_HDR_MAX_TOKENS]
    str     w5, [x19, #CTX_MAX_TOKENS]
    ldr     w5, [x20, #WSP_HDR_MAX_NEW]
    str     w5, [x19, #CTX_MAX_NEW]
    ldr     w5, [x20, #WSP_HDR_END_ID]
    str     w5, [x19, #CTX_END_ID]
    ldr     w5, [x20, #WSP_HDR_OUT_TOK_NF]
    str     w5, [x19, #CTX_OUT_TOK_NF]
    ldr     w5, [x20, #WSP_HDR_OUT_TOK_SLOT]
    str     w5, [x19, #CTX_OUT_TOK_SLOT]
    ldr     w5, [x20, #WSP_HDR_LOOP_CONST]
    str     w5, [x19, #CTX_LOOP_CONST]
    ldr     w5, [x20, #WSP_HDR_LOOP_LIN]
    str     w5, [x19, #CTX_LOOP_LIN]
    ldr     w5, [x20, #WSP_HDR_LOOP_DIV]
    str     w5, [x19, #CTX_LOOP_DIV]
    ldr     w5, [x20, #WSP_HDR_LOOP_LOG2]
    str     w5, [x19, #CTX_LOOP_LOG2]
    ldr     w5, [x20, #WSP_HDR_LOOP_N_MODE]
    str     w5, [x19, #CTX_LOOP_N_MODE]
    ldr     w5, [x20, #WSP_HDR_TOTAL_HEADS]
    str     w5, [x19, #CTX_TOTAL_HEADS]
    ldr     w5, [x20, #WSP_HDR_MAX_D_FF]
    str     w5, [x19, #CTX_MAX_D_FF]
    ldr     w5, [x20, #WSP_HDR_MAX_SK]
    str     w5, [x19, #CTX_MAX_SK]
    ldr     w5, [x20, #WSP_HDR_MAX_SV]
    str     w5, [x19, #CTX_MAX_SV]
    ldr     w5, [x20, #WSP_HDR_FLAGS]
    str     w5, [x19, #CTX_FLAGS]

    ldr     x6, [x20, #WSP_HDR_BINDEX_OFF]
    add     x6, x20, x6
    str     x6, [x19, #CTX_EMB_TBL]

    uxtw    x7, w4
    mov     x8, #MAT_SIZEOF
    madd    x6, x7, x8, x6
    str     x6, [x19, #CTX_WOUT_DESC]
    add     x6, x6, #MAT_SIZEOF
    str     x6, [x19, #CTX_BOUT_DESC]
    add     x6, x6, #MAT_SIZEOF
    str     x6, [x19, #CTX_LAYERS_TBL]

    uxtw    x7, w3
    mov     x8, #LAY_SIZEOF
    madd    x6, x7, x8, x6
    str     x6, [x19, #CTX_HEADS_TBL]

    mov     x0, #0
.Lrsim_ret:
    ldp     x21, x30, [sp, #16]
    ldp     x19, x20, [sp], #48
    ret

// ============================================================================
// int64_t riggs_alloc_workspace(wsp_ctx_t *ctx x0)
// Allocates 3*h_sz + logits_sz via anonymous mmap (~224 KiB for Riggs lexicon).
// ============================================================================
riggs_alloc_workspace:
    stp     x19, x20, [sp, #-48]!
    stp     x21, x30, [sp, #16]

    mov     x19, x0
    ldr     w9,  [x19, #CTX_D_MODEL]
    ldr     w10, [x19, #CTX_VOCAB_OUT]

    uxtw    x20, w9
    lsl     x20, x20, #3
    add     x20, x20, #63
    bic     x20, x20, #63           // h_sz

    uxtw    x21, w10
    lsl     x21, x21, #3
    add     x21, x21, #63
    bic     x21, x21, #63           // logits_sz

    add     x0, x20, x20, lsl #1    // 3 * h_sz
    add     x0, x0, x21             // + logits_sz
    add     x0, x0, #4095
    bic     x0, x0, #4095
    str     x0, [x19, #CTX_WORK_BYTES]
    bl      sys_mmap_anon
    cmn     x0, #4095
    b.hi    .Lraw_err

    str     x0, [x19, #CTX_WORK_PTR]
    str     x0, [x19, #CTX_H_CUR]
    add     x0, x0, x20
    str     x0, [x19, #CTX_H_ALT]
    add     x0, x0, x20
    str     x0, [x19, #CTX_H_LOOP_PREV]
    add     x0, x0, x20
    str     x0, [x19, #CTX_LOGITS_BUF]

    mov     x0, #0
    b       .Lraw_ret
.Lraw_err:
    mov     x0, #-12
.Lraw_ret:
    ldp     x21, x30, [sp, #16]
    ldp     x19, x20, [sp], #48
    ret

// ============================================================================
// uint64_t riggs_forward_1tok(wsp_ctx_t *ctx x0, const uint32_t *fields x1,
//                             uint64_t max_loops x2)
// Runs the compiled Looped Transformer on a single 23-field query token.
// Returns argmax entry_id in x0 and records loops/early_stopped/elapsed_ns in ctx.
// ============================================================================
riggs_forward_1tok:
    stp     x19, x20, [sp, #-96]!
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    stp     x25, x26, [sp, #48]
    stp     x27, x28, [sp, #64]
    str     x30,      [sp, #80]

    mov     x19, x0                 // ctx
    mov     x20, x1                 // fields
    mov     x21, x2                 // max_loops

    str     x21, [x19, #CTX_LOOPS_BUDGET]
    str     xzr, [x19, #CTX_LOOPS_EXECUTED]
    str     xzr, [x19, #CTX_EARLY_STOPPED]

    bl      sys_clock_ns
    mov     x22, x0                 // t0_ns

    ldr     x23, [x19, #CTX_H_CUR]
    ldr     x24, [x19, #CTX_H_ALT]

    // Step 1: Sparse multi-field embedding (n_tok = 1, p0 = 0)
    mov     x0, x23
    mov     x1, x19
    mov     x2, x20
    mov     x3, #1
    mov     x4, #0
    bl      wsp_embed_tokens_f64
    cmp     x0, #0
    b.lt    .Lrf_zero

    ldr     w25, [x19, #CTX_D_MODEL]
    uxtw    x25, w25                // d_model
    ldr     x26, [x19, #CTX_BASE_PTR]

    // Step 2: Looped MLP stack with bit-exact fixed-point early stopping
    mov     x27, #0                 // loop t = 0 .. max_loops - 1
.Lrf_t_lp:
    cmp     x27, x21
    b.hs    .Lrf_readout

    ldr     w9, [x19, #CTX_EARLY_STOP]
    cbz     w9, .Lrf_l_init
    ldr     x0, [x19, #CTX_H_LOOP_PREV]
    mov     x1, x23
    mov     x2, x25
    bl      copy_f64_local

.Lrf_l_init:
    mov     x28, #0                 // layer l = 0 .. n_layers - 1
.Lrf_l_lp:
    ldr     w9, [x19, #CTX_N_LAYERS]
    cmp     x28, w9, uxtw
    b.hs    .Lrf_l_done

    ldr     x10, [x19, #CTX_LAYERS_TBL]
    mov     x11, #LAY_SIZEOF
    madd    x2, x28, x11, x10       // wsp_layer_t *L

    mov     x0, x24                 // h_dst = h_alt
    mov     x1, x23                 // h_src = h_cur
    mov     x3, x26                 // base
    mov     x4, #1                  // n_tok = 1
    mov     x5, x25                 // d_model
    bl      wsp_mlp_fused_f64

    // Swap h_cur <-> h_alt
    mov     x9, x23
    mov     x23, x24
    mov     x24, x9

    add     x28, x28, #1
    b       .Lrf_l_lp

.Lrf_l_done:
    add     x27, x27, #1
    str     x27, [x19, #CTX_LOOPS_EXECUTED]

    ldr     w9, [x19, #CTX_EARLY_STOP]
    cbz     w9, .Lrf_t_lp

    mov     x0, x23
    ldr     x1, [x19, #CTX_H_LOOP_PREV]
    lsl     x2, x25, #3
    bl      wsp_memeq_u64
    cbz     x0, .Lrf_t_lp

    mov     x9, #1
    str     x9, [x19, #CTX_EARLY_STOPPED]

.Lrf_readout:
    ldr     w28, [x19, #CTX_VOCAB_OUT]
    uxtw    x28, w28

    // logits = h_cur @ W_out + b_out
    ldr     x0, [x19, #CTX_LOGITS_BUF]
    mov     x1, x23
    ldr     x2, [x19, #CTX_WOUT_DESC]
    mov     x3, x26
    mov     x4, #1
    mov     x5, x25
    mov     x6, x28
    mov     w7, #0
    bl      wsp_spmm_csc_f64

    ldr     x0, [x19, #CTX_LOGITS_BUF]
    ldr     x1, [x19, #CTX_BOUT_DESC]
    mov     x2, x26
    mov     x3, #1
    mov     x4, x28
    bl      wsp_add_bias_f64

    ldr     x0, [x19, #CTX_LOGITS_BUF]
    mov     x1, x28
    bl      wsp_argmax_f64
    mov     x27, x0                 // entry_id

    bl      sys_clock_ns
    sub     x0, x0, x22
    str     x0, [x19, #CTX_ELAPSED_NS]
    mov     x0, x27
    b       .Lrf_ret

.Lrf_zero:
    mov     x0, #0
.Lrf_ret:
    ldr     x30,      [sp, #80]
    ldp     x27, x28, [sp, #64]
    ldp     x25, x26, [sp, #48]
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #96
    ret

// ============================================================================
// void encode_utf8_query(const char *s x0, uint32_t *fields x1, uint32_t mode w2)
// Decodes UTF-8 Dakota (Riggs + SLO) or English query directly into fields[0..22].
// Strips hyphens/apostrophes/spaces in Dakota mode; trims & collapses spaces in English.
// ============================================================================
encode_utf8_query:
    // Zero fields[0..21] and store fields[22] = mode
    mov     x9, #0
.Leq_clr:
    cmp     x9, #22
    b.hs    .Leq_clr_done
    str     wzr, [x1, x9, lsl #2]
    add     x9, x9, #1
    b       .Leq_clr
.Leq_clr_done:
    str     w2, [x1, #88]           // fields[22] = mode

    // Select ASCII lookup table (dak vs en)
    cmp     w2, #MODE_EN_LOOKUP
    b.eq    .Leq_tbl_en
    adrp    x10, .Lascii_dak
    add     x10, x10, :lo12:.Lascii_dak
    b       .Leq_init
.Leq_tbl_en:
    adrp    x10, .Lascii_en
    add     x10, x10, :lo12:.Lascii_en

.Leq_init:
    mov     x11, #0                 // out_len
    mov     w12, #0                 // prev_was_space (English mode)

.Leq_lp:
    ldrb    w3, [x0]
    cbz     w3, .Leq_trim
    cmp     w3, #'\n'
    b.eq    .Leq_trim
    cmp     w3, #'\r'
    b.eq    .Leq_trim
    add     x0, x0, #1

    cmp     w3, #0x80
    b.hs    .Leq_utf8

    // ASCII byte -> table lookup
    ldrb    w4, [x10, x3]
    cbz     w4, .Leq_lp             // 0 = skip
    cmp     w4, #255
    b.eq    .Leq_invalid

    // In English mode, collapse leading and repeated spaces (id 29)
    cmp     w2, #MODE_EN_LOOKUP
    b.ne    .Leq_emit
    cmp     w4, #29
    b.ne    .Leq_en_nonsp
    cbz     x11, .Leq_lp            // skip leading space
    cbnz    w12, .Leq_lp            // skip duplicate space
    mov     w12, #1
    b       .Leq_emit
.Leq_en_nonsp:
    mov     w12, #0
    b       .Leq_emit

.Leq_utf8:
    // 2-byte UTF-8: 0xC0 .. 0xDF
    cmp     w3, #0xE0
    b.hs    .Leq_utf8_3
    ldrb    w5, [x0]
    cbz     w5, .Leq_trim
    add     x0, x0, #1
    lsl     w6, w3, #8
    orr     w6, w6, w5              // code = (b0 << 8) | b1

    // ć/Ć (C487/C486) or SLO č/Č (C48D/C48C) -> 20
    movz    w8, #0xC487
    cmp     w6, w8
    b.eq    .Leq_u20
    movz    w8, #0xC486
    cmp     w6, w8
    b.eq    .Leq_u20
    movz    w8, #0xC48D
    cmp     w6, w8
    b.eq    .Leq_u20
    movz    w8, #0xC48C
    cmp     w6, w8
    b.eq    .Leq_u20

    // ġ/Ġ (C4A1/C4A0) or SLO ǧ/Ǧ (C7A7/C7A6) -> 21
    movz    w8, #0xC4A1
    cmp     w6, w8
    b.eq    .Leq_u21
    movz    w8, #0xC4A0
    cmp     w6, w8
    b.eq    .Leq_u21
    movz    w8, #0xC7A7
    cmp     w6, w8
    b.eq    .Leq_u21
    movz    w8, #0xC7A6
    cmp     w6, w8
    b.eq    .Leq_u21

    // ŋ/Ŋ (C58B/C58A), η (CEB7), ñ (C3B1) -> 22
    movz    w8, #0xC58B
    cmp     w6, w8
    b.eq    .Leq_u22
    movz    w8, #0xC58A
    cmp     w6, w8
    b.eq    .Leq_u22
    movz    w8, #0xCEB7
    cmp     w6, w8
    b.eq    .Leq_u22
    movz    w8, #0xC3B1
    cmp     w6, w8
    b.eq    .Leq_u22

    // ś/Ś (C59B/C59A) or SLO š/Š (C5A1/C5A0) -> 23
    movz    w8, #0xC59B
    cmp     w6, w8
    b.eq    .Leq_u23
    movz    w8, #0xC59A
    cmp     w6, w8
    b.eq    .Leq_u23
    movz    w8, #0xC5A1
    cmp     w6, w8
    b.eq    .Leq_u23
    movz    w8, #0xC5A0
    cmp     w6, w8
    b.eq    .Leq_u23

    // ź/Ź (C5BA/C5B9) or SLO ž/Ž (C5BE/C5BD) -> 24
    movz    w8, #0xC5BA
    cmp     w6, w8
    b.eq    .Leq_u24
    movz    w8, #0xC5B9
    cmp     w6, w8
    b.eq    .Leq_u24
    movz    w8, #0xC5BE
    cmp     w6, w8
    b.eq    .Leq_u24
    movz    w8, #0xC5BD
    cmp     w6, w8
    b.eq    .Leq_u24

    // SLO ȟ/Ȟ (C89F/C89E) -> 25 (ḣ)
    movz    w8, #0xC89F
    cmp     w6, w8
    b.eq    .Leq_u25
    movz    w8, #0xC89E
    cmp     w6, w8
    b.eq    .Leq_u25

    // · (C2B7) -> 38, œ/Œ (C593/C592) -> 39
    movz    w8, #0xC2B7
    cmp     w6, w8
    b.eq    .Leq_u38
    movz    w8, #0xC593
    cmp     w6, w8
    b.eq    .Leq_u39
    movz    w8, #0xC592
    cmp     w6, w8
    b.eq    .Leq_u39

    // Modifier letter apostrophe ʼ (CABB) or acute ´ (C2B4) -> skip
    movz    w8, #0xCABB
    cmp     w6, w8
    b.eq    .Leq_lp
    movz    w8, #0xC2B4
    cmp     w6, w8
    b.eq    .Leq_lp
    b       .Leq_invalid

.Leq_utf8_3:
    cmp     w3, #0xF0
    b.hs    .Leq_invalid
    ldrb    w5, [x0]
    cbz     w5, .Leq_trim
    ldrb    w7, [x0, #1]
    cbz     w7, .Leq_trim
    add     x0, x0, #2
    lsl     w6, w3, #16
    orr     w6, w6, w5, lsl #8
    orr     w6, w6, w7

    // ḣ/Ḣ (E1B8A3/E1B8A2) -> 25
    movz    w8, #0xB8A3
    movk    w8, #0x00E1, lsl #16
    cmp     w6, w8
    b.eq    .Leq_u25
    sub     w8, w8, #1
    cmp     w6, w8
    b.eq    .Leq_u25

    // ḳ/Ḳ (E1B8B3/E1B8B2) -> 26
    movz    w8, #0xB8B3
    movk    w8, #0x00E1, lsl #16
    cmp     w6, w8
    b.eq    .Leq_u26
    sub     w8, w8, #1
    cmp     w6, w8
    b.eq    .Leq_u26

    // ṗ/Ṗ (E1B997/E1B996) -> 27
    movz    w8, #0xB997
    movk    w8, #0x00E1, lsl #16
    cmp     w6, w8
    b.eq    .Leq_u27
    sub     w8, w8, #1
    cmp     w6, w8
    b.eq    .Leq_u27

    // ṭ/Ṭ (E1B9AD/E1B9AC) -> 28
    movz    w8, #0xB9AD
    movk    w8, #0x00E1, lsl #16
    cmp     w6, w8
    b.eq    .Leq_u28
    sub     w8, w8, #1
    cmp     w6, w8
    b.eq    .Leq_u28

    // Curly quotes ‘ ’ (E28098/E28099) -> skip
    movz    w8, #0x8098
    movk    w8, #0x00E2, lsl #16
    cmp     w6, w8
    b.eq    .Leq_lp
    add     w8, w8, #1
    cmp     w6, w8
    b.eq    .Leq_lp

    // En/em dashes – — (E28093/E28094) -> skip in Dakota, '-' (30) in English
    movz    w8, #0x8093
    movk    w8, #0x00E2, lsl #16
    cmp     w6, w8
    b.eq    .Leq_dash
    add     w8, w8, #1
    cmp     w6, w8
    b.eq    .Leq_dash
    b       .Leq_invalid

.Leq_dash:
    cmp     w2, #MODE_EN_LOOKUP
    b.ne    .Leq_lp
    mov     w4, #30
    mov     w12, #0
    b       .Leq_emit

.Leq_u20: mov w4, #20
    mov w12, #0
    b .Leq_emit
.Leq_u21: mov w4, #21
    mov w12, #0
    b .Leq_emit
.Leq_u22: mov w4, #22
    mov w12, #0
    b .Leq_emit
.Leq_u23: mov w4, #23
    mov w12, #0
    b .Leq_emit
.Leq_u24: mov w4, #24
    mov w12, #0
    b .Leq_emit
.Leq_u25: mov w4, #25
    mov w12, #0
    b .Leq_emit
.Leq_u26: mov w4, #26
    mov w12, #0
    b .Leq_emit
.Leq_u27: mov w4, #27
    mov w12, #0
    b .Leq_emit
.Leq_u28: mov w4, #28
    mov w12, #0
    b .Leq_emit
.Leq_u38: mov w4, #38
    mov w12, #0
    b .Leq_emit
.Leq_u39: mov w4, #39
    mov w12, #0

.Leq_emit:
    cmp     x11, #22
    b.hs    .Leq_invalid
    str     w4, [x1, x11, lsl #2]
    add     x11, x11, #1
    b       .Leq_lp

.Leq_trim:
    // Strip trailing space (id 29) in English mode
    cbz     x11, .Leq_done
    cmp     w2, #MODE_EN_LOOKUP
    b.ne    .Leq_done
    sub     x9, x11, #1
    ldr     w4, [x1, x9, lsl #2]
    cmp     w4, #29
    b.ne    .Leq_done
    str     wzr, [x1, x9, lsl #2]
.Leq_done:
    ret

.Leq_invalid:
    // Fill with non-matching sentinel (39 across all 22 slots -> guaranteed NOT_FOUND)
    mov     w4, #39
    mov     x9, #0
.Leq_inv_lp:
    cmp     x9, #22
    b.hs    .Leq_done
    str     w4, [x1, x9, lsl #2]
    add     x9, x9, #1
    b       .Leq_inv_lp

// ============================================================================
// const void *payload_rec_ptr(uint64_t eid x0) -> x0 = rec ptr, x1 = payload base
// Clamps out-of-range eid to 0 (NOT_FOUND).
// ============================================================================
payload_rec_ptr:
    adrp    x1, g_embedded_payload
    add     x1, x1, :lo12:g_embedded_payload
    ldr     w2, [x1, #RP_HDR_N_RECORDS]
    cmp     x0, w2, uxtw
    csel    x0, xzr, x0, hs
    ldr     x3, [x1, #RP_HDR_TABLE_OFF]
    add     x3, x1, x3
    mov     x4, #RP_REC_SIZEOF
    madd    x0, x0, x4, x3
    ret

// ============================================================================
// void emit_record_json(const wsp_ctx_t *ctx x0, uint64_t eid x1)
// Writes {"id":..,"loops":..,"early_stopped":..,"elapsed_ns":..,"record":<json>}\n
// ============================================================================
emit_record_json:
    stp     x19, x20, [sp, #-48]!
    stp     x21, x22, [sp, #16]
    str     x30,      [sp, #32]

    mov     x19, x0                 // ctx
    mov     x20, x1                 // eid

    mov     x0, #1
    adrp    x1, .Lrj_open
    add     x1, x1, :lo12:.Lrj_open
    bl      write_cstr
    mov     x0, #1
    mov     x1, x20
    bl      write_u64_dec

    mov     x0, #1
    adrp    x1, .Lrj_loops
    add     x1, x1, :lo12:.Lrj_loops
    bl      write_cstr
    mov     x0, #1
    ldr     x1, [x19, #CTX_LOOPS_EXECUTED]
    bl      write_u64_dec

    mov     x0, #1
    adrp    x1, .Lrj_es
    add     x1, x1, :lo12:.Lrj_es
    bl      write_cstr
    mov     x0, #1
    ldr     x1, [x19, #CTX_EARLY_STOPPED]
    bl      write_u64_dec

    mov     x0, #1
    adrp    x1, .Lrj_ns
    add     x1, x1, :lo12:.Lrj_ns
    bl      write_cstr
    mov     x0, #1
    ldr     x1, [x19, #CTX_ELAPSED_NS]
    bl      write_u64_dec

    mov     x0, #1
    adrp    x1, .Lrj_rec
    add     x1, x1, :lo12:.Lrj_rec
    bl      write_cstr

    mov     x0, x20
    bl      payload_rec_ptr         // x0 = rec, x1 = base
    ldr     x21, [x0, #RP_REC_JSON_OFF]
    ldr     w22, [x0, #RP_REC_JSON_LEN]
    add     x1, x1, x21
    uxtw    x2, w22
    mov     x0, #1
    bl      sys_write_all

    mov     x0, #1
    adrp    x1, .Lrj_end
    add     x1, x1, :lo12:.Lrj_end
    bl      write_cstr

    ldr     x30,      [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #48
    ret

// ============================================================================
// void emit_record_text(const wsp_ctx_t *ctx x0, uint64_t eid x1)
// ============================================================================
emit_record_text:
    stp     x19, x20, [sp, #-48]!
    stp     x21, x22, [sp, #16]
    str     x30,      [sp, #32]

    mov     x19, x0
    mov     x20, x1

    mov     x0, x20
    bl      payload_rec_ptr         // x0 = rec, x1 = base
    ldr     x21, [x0, #RP_REC_TEXT_OFF]
    ldr     w22, [x0, #RP_REC_TEXT_LEN]
    add     x1, x1, x21
    uxtw    x2, w22
    mov     x0, #1
    bl      sys_write_all

    mov     x0, #1
    adrp    x1, .Lrt_f1
    add     x1, x1, :lo12:.Lrt_f1
    bl      write_cstr
    mov     x0, #1
    mov     x1, x20
    bl      write_u64_dec
    mov     x0, #1
    adrp    x1, .Lrt_f2
    add     x1, x1, :lo12:.Lrt_f2
    bl      write_cstr
    mov     x0, #1
    ldr     x1, [x19, #CTX_LOOPS_EXECUTED]
    bl      write_u64_dec
    mov     x0, #1
    adrp    x1, .Lrt_f3
    add     x1, x1, :lo12:.Lrt_f3
    bl      write_cstr
    mov     x0, #1
    ldr     x1, [x19, #CTX_EARLY_STOPPED]
    bl      write_u64_dec
    mov     x0, #1
    adrp    x1, .Lrt_f4
    add     x1, x1, :lo12:.Lrt_f4
    bl      write_cstr
    mov     x0, #1
    ldr     x1, [x19, #CTX_ELAPSED_NS]
    bl      write_u64_dec
    mov     x0, #1
    adrp    x1, .Lrt_f5
    add     x1, x1, :lo12:.Lrt_f5
    bl      write_cstr

    ldr     x30,      [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #48
    ret

// ============================================================================
// void run_walk_command(wsp_ctx_t *ctx x0, const char *word x1,
//                       uint64_t max_loops x2, uint32_t json_flag w3)
// 1) Runs full multi-hop looped walk (MODE_DAK_ROOT_WALK) in one Looped-WSP call.
// 2) Traces each neural hop via MODE_DAK_ROOT_1HOP through the active .wsp weights.
// ============================================================================
run_walk_command:
    stp     x19, x20, [sp, #-112]!
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    stp     x25, x26, [sp, #48]
    stp     x27, x28, [sp, #64]
    str     x30,      [sp, #80]
    // Local stack: [sp+0..95] fields[23], [sp+96..159] hop_ids[8] (8 * 8 B)
    sub     sp, sp, #160

    mov     x19, x0                 // ctx
    mov     x20, x1                 // word
    mov     x21, x2                 // max_loops
    mov     w22, w3                 // json_flag

    // 1) Genuine multi-hop Looped Transformer execution
    mov     x0, x20
    mov     x1, sp
    mov     w2, #MODE_DAK_ROOT_WALK
    bl      encode_utf8_query

    mov     x0, x19
    mov     x1, sp
    mov     x2, x21
    bl      riggs_forward_1tok
    mov     x23, x0                 // final_id
    ldr     x24, [x19, #CTX_LOOPS_EXECUTED]
    ldr     x25, [x19, #CTX_EARLY_STOPPED]
    ldr     x26, [x19, #CTX_ELAPSED_NS]

    // 2) Trace hop-by-hop chain purely through active .wsp weights (1-hop steps)
    mov     x27, #0                 // n_hops_recorded
    mov     x0, x20
    mov     x1, sp
    mov     w2, #MODE_DAK_LOOKUP
    bl      encode_utf8_query
    mov     x0, x19
    mov     x1, sp
    mov     x2, #2
    bl      riggs_forward_1tok
    mov     x28, x0                 // cur_id
    cbz     x28, .Lrw_emit

    add     x9, sp, #96
    str     x28, [x9, x27, lsl #3]
    add     x27, x27, #1

.Lrw_hop_lp:
    cmp     x27, #8
    b.hs    .Lrw_emit
    cmp     x28, x23
    b.eq    .Lrw_emit

    // Get key string pointer for cur_id from payload
    mov     x0, x28
    bl      payload_rec_ptr         // x0 = rec, x1 = base
    ldr     x9, [x0, #RP_REC_KEY_OFF]
    add     x0, x1, x9              // key_cstr
    mov     x1, sp
    mov     w2, #MODE_DAK_ROOT_1HOP
    bl      encode_utf8_query

    mov     x0, x19
    mov     x1, sp
    mov     x2, #3
    bl      riggs_forward_1tok
    cbz     x0, .Lrw_emit
    cmp     x0, x28
    b.eq    .Lrw_emit
    mov     x28, x0
    add     x9, sp, #96
    str     x28, [x9, x27, lsl #3]
    add     x27, x27, #1
    b       .Lrw_hop_lp

.Lrw_emit:
    // Restore original multi-hop telemetry into ctx
    str     x24, [x19, #CTX_LOOPS_EXECUTED]
    str     x25, [x19, #CTX_EARLY_STOPPED]
    str     x26, [x19, #CTX_ELAPSED_NS]

    cbz     w22, .Lrw_text

    // JSON output with hops array
    mov     x0, #1
    adrp    x1, .Lrj_open
    add     x1, x1, :lo12:.Lrj_open
    bl      write_cstr
    mov     x0, #1
    mov     x1, x23
    bl      write_u64_dec

    mov     x0, #1
    adrp    x1, .Lrj_loops
    add     x1, x1, :lo12:.Lrj_loops
    bl      write_cstr
    mov     x0, #1
    mov     x1, x24
    bl      write_u64_dec

    mov     x0, #1
    adrp    x1, .Lrj_es
    add     x1, x1, :lo12:.Lrj_es
    bl      write_cstr
    mov     x0, #1
    mov     x1, x25
    bl      write_u64_dec

    mov     x0, #1
    adrp    x1, .Lrj_ns
    add     x1, x1, :lo12:.Lrj_ns
    bl      write_cstr
    mov     x0, #1
    mov     x1, x26
    bl      write_u64_dec

    mov     x0, #1
    adrp    x1, .Lrj_hops
    add     x1, x1, :lo12:.Lrj_hops
    bl      write_cstr

    mov     x28, #0                 // i = 0 .. n_hops_recorded - 1
.Lrw_jhop_lp:
    cmp     x28, x27
    b.hs    .Lrw_jhop_end
    cbz     x28, .Lrw_jhop_rec
    mov     x0, #1
    adrp    x1, .Lrj_comma
    add     x1, x1, :lo12:.Lrj_comma
    bl      write_cstr
.Lrw_jhop_rec:
    add     x9, sp, #96
    ldr     x0, [x9, x28, lsl #3]
    bl      payload_rec_ptr
    ldr     x10, [x0, #RP_REC_JSON_OFF]
    ldr     w11, [x0, #RP_REC_JSON_LEN]
    add     x1, x1, x10
    uxtw    x2, w11
    mov     x0, #1
    bl      sys_write_all
    add     x28, x28, #1
    b       .Lrw_jhop_lp

.Lrw_jhop_end:
    mov     x0, #1
    adrp    x1, .Lrj_hops_end
    add     x1, x1, :lo12:.Lrj_hops_end
    bl      write_cstr
    b       .Lrw_done

.Lrw_text:
    cbz     x27, .Lrw_text_nf
    mov     x28, #0
.Lrw_thop_lp:
    cmp     x28, x27
    b.hs    .Lrw_text_foot
    mov     x0, #1
    adrp    x1, .Lrt_hop_p1
    add     x1, x1, :lo12:.Lrt_hop_p1
    bl      write_cstr
    mov     x0, #1
    mov     x1, x28
    bl      write_u64_dec
    mov     x0, #1
    adrp    x1, .Lrt_hop_p2
    add     x1, x1, :lo12:.Lrt_hop_p2
    bl      write_cstr
    add     x9, sp, #96
    ldr     x0, [x9, x28, lsl #3]
    bl      payload_rec_ptr
    ldr     x10, [x0, #RP_REC_TEXT_OFF]
    ldr     w11, [x0, #RP_REC_TEXT_LEN]
    add     x1, x1, x10
    uxtw    x2, w11
    mov     x0, #1
    bl      sys_write_all
    add     x28, x28, #1
    b       .Lrw_thop_lp

.Lrw_text_nf:
    mov     x0, x19
    mov     x1, #0
    bl      emit_record_text
    b       .Lrw_done

.Lrw_text_foot:
    mov     x0, #1
    adrp    x1, .Lrt_f1
    add     x1, x1, :lo12:.Lrt_f1
    bl      write_cstr
    mov     x0, #1
    mov     x1, x23
    bl      write_u64_dec
    mov     x0, #1
    adrp    x1, .Lrt_f2
    add     x1, x1, :lo12:.Lrt_f2
    bl      write_cstr
    mov     x0, #1
    mov     x1, x24
    bl      write_u64_dec
    mov     x0, #1
    adrp    x1, .Lrt_f3
    add     x1, x1, :lo12:.Lrt_f3
    bl      write_cstr
    mov     x0, #1
    mov     x1, x25
    bl      write_u64_dec
    mov     x0, #1
    adrp    x1, .Lrt_f4
    add     x1, x1, :lo12:.Lrt_f4
    bl      write_cstr
    mov     x0, #1
    mov     x1, x26
    bl      write_u64_dec
    mov     x0, #1
    adrp    x1, .Lrt_f5
    add     x1, x1, :lo12:.Lrt_f5
    bl      write_cstr

.Lrw_done:
    add     sp, sp, #160
    ldr     x30,      [sp, #80]
    ldp     x27, x28, [sp, #64]
    ldp     x25, x26, [sp, #48]
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #112
    ret

// ============================================================================
// void run_batch_stdin(wsp_ctx_t *ctx x0)
// Streams lines "<d|e|r|w>\t<query>\n" from fd 0; emits one JSON line per query.
// ============================================================================
run_batch_stdin:
    stp     x19, x20, [sp, #-96]!
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    stp     x25, x26, [sp, #48]
    str     x30,      [sp, #64]
    sub     sp, sp, #112            // [sp+0..95] fields[23]

    mov     x19, x0                 // ctx
    adrp    x20, g_batch_in
    add     x20, x20, :lo12:g_batch_in
    adrp    x21, g_line_buf
    add     x21, x21, :lo12:g_line_buf
    mov     x22, #0                 // line_len

.Lrb_read:
    mov     x0, #0                  // stdin
    mov     x1, x20
    mov     x2, #16384
    mov     x8, #SYS_read
    svc     #0
    cmn     x0, #4                  // -EINTR
    b.eq    .Lrb_read
    cmp     x0, #0
    b.le    .Lrb_eof

    mov     x23, x0                 // n_read
    mov     x24, #0                 // idx
.Lrb_byte:
    cmp     x24, x23
    b.hs    .Lrb_read
    ldrb    w25, [x20, x24]
    add     x24, x24, #1
    cmp     w25, #'\n'
    b.eq    .Lrb_process
    cmp     x22, #250
    b.hs    .Lrb_byte
    strb    w25, [x21, x22]
    add     x22, x22, #1
    b       .Lrb_byte

.Lrb_process:
    strb    wzr, [x21, x22]
    cmp     x22, #3
    b.lo    .Lrb_next_line
    ldrb    w26, [x21]
    // Find tab or space separator at byte 1
    ldrb    w9, [x21, #1]
    cmp     w9, #'\t'
    b.eq    .Lrb_have_sep
    cmp     w9, #' '
    b.ne    .Lrb_next_line
.Lrb_have_sep:
    // Decode mode char: d=0, e=1, r=2, w=3
    mov     w2, #MODE_DAK_LOOKUP
    mov     x25, #2                 // max_loops (lookup=2, root=3, walk=8)
    cmp     w26, #'d'
    b.eq    .Lrb_run_q
    cmp     w26, #'e'
    b.ne    .Lrb_chk_r
    mov     w2, #MODE_EN_LOOKUP
    b       .Lrb_run_q
.Lrb_chk_r:
    cmp     w26, #'r'
    b.ne    .Lrb_chk_w
    mov     w2, #MODE_DAK_ROOT_1HOP
    mov     x25, #3
    b       .Lrb_run_q
.Lrb_chk_w:
    cmp     w26, #'w'
    b.ne    .Lrb_next_line
    mov     w2, #MODE_DAK_ROOT_WALK
    mov     x25, #8

.Lrb_run_q:
    add     x0, x21, #2
    mov     x1, sp
    bl      encode_utf8_query

    mov     x0, x19
    mov     x1, sp
    mov     x2, x25
    bl      riggs_forward_1tok
    mov     x1, x0
    mov     x0, x19
    bl      emit_record_json

.Lrb_next_line:
    mov     x22, #0
    b       .Lrb_byte

.Lrb_eof:
    // Flush trailing non-newline-terminated line if present
    cbz     x22, .Lrb_done
    strb    wzr, [x21, x22]
    cmp     x22, #3
    b.lo    .Lrb_done
    ldrb    w26, [x21]
    ldrb    w9, [x21, #1]
    cmp     w9, #'\t'
    b.eq    .Lrb_eof_sep
    cmp     w9, #' '
    b.ne    .Lrb_done
.Lrb_eof_sep:
    mov     w2, #MODE_DAK_LOOKUP
    mov     x25, #2
    cmp     w26, #'d'
    b.eq    .Lrb_eof_go
    cmp     w26, #'e'
    b.ne    .Lrb_eof_r
    mov     w2, #MODE_EN_LOOKUP
    b       .Lrb_eof_go
.Lrb_eof_r:
    cmp     w26, #'r'
    b.ne    .Lrb_eof_w
    mov     w2, #MODE_DAK_ROOT_1HOP
    mov     x25, #3
    b       .Lrb_eof_go
.Lrb_eof_w:
    cmp     w26, #'w'
    b.ne    .Lrb_done
    mov     w2, #MODE_DAK_ROOT_WALK
    mov     x25, #8
.Lrb_eof_go:
    add     x0, x21, #2
    mov     x1, sp
    bl      encode_utf8_query
    mov     x0, x19
    mov     x1, sp
    mov     x2, x25
    bl      riggs_forward_1tok
    mov     x1, x0
    mov     x0, x19
    bl      emit_record_json

.Lrb_done:
    add     sp, sp, #112
    ldr     x30,      [sp, #64]
    ldp     x25, x26, [sp, #48]
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #96
    ret

// ============================================================================
// void emit_info_json(const wsp_ctx_t *ctx x0)
// ============================================================================
emit_info_json:
    stp     x19, x20, [sp, #-32]!
    str     x30,      [sp, #16]
    mov     x19, x0
    adrp    x20, g_embedded_payload
    add     x20, x20, :lo12:g_embedded_payload

    mov     x0, #1
    adrp    x1, .Linf_1
    add     x1, x1, :lo12:.Linf_1
    bl      write_cstr
    mov     x0, #1
    ldr     w1, [x20, #RP_HDR_N_DAKOTA]
    uxtw    x1, w1
    bl      write_u64_dec

    mov     x0, #1
    adrp    x1, .Linf_2
    add     x1, x1, :lo12:.Linf_2
    bl      write_cstr
    mov     x0, #1
    ldr     w1, [x20, #RP_HDR_N_ENGLISH]
    uxtw    x1, w1
    bl      write_u64_dec

    mov     x0, #1
    adrp    x1, .Linf_3
    add     x1, x1, :lo12:.Linf_3
    bl      write_cstr
    mov     x0, #1
    ldr     x1, [x19, #CTX_FILE_SIZE]
    bl      write_u64_dec

    mov     x0, #1
    adrp    x1, .Linf_4
    add     x1, x1, :lo12:.Linf_4
    bl      write_cstr
    mov     x0, #1
    ldr     x1, [x20, #RP_HDR_TOTAL_SIZE]
    bl      write_u64_dec

    mov     x0, #1
    adrp    x1, .Linf_5
    add     x1, x1, :lo12:.Linf_5
    bl      write_cstr

    ldr     x30,      [sp, #16]
    ldp     x19, x20, [sp], #32
    ret

// ============================================================================
// Freestanding _start
// ============================================================================
    .global _start
_start:
    ldr     x19, [sp]               // argc
    add     x20, sp, #8             // argv

    adrp    x21, g_ctx
    add     x21, x21, :lo12:g_ctx

    mov     w9, #1
    str     w9, [x21, #CTX_EARLY_STOP]
    mov     x9, #-1
    str     x9, [x21, #CTX_TRACE_FD]

    // Options: x22 = wsp_override_path, w23 = json_flag, x24 = loops_ovr,
    //          x25 = cmd_str, x26 = arg_str
    mov     x22, #0
    mov     w23, #0
    mov     x24, #0
    mov     x25, #0
    mov     x26, #0

    mov     x27, #1
.Lcl_lp:
    cmp     x27, x19
    b.hs    .Lcl_done
    ldr     x28, [x20, x27, lsl #3]

    mov     x0, x28
    adrp    x1, .Lopt_wsp
    add     x1, x1, :lo12:.Lopt_wsp
    bl      str_eq
    cbz     x0, .Lcl_c2
    add     x27, x27, #1
    cmp     x27, x19
    b.hs    .Lusage
    ldr     x22, [x20, x27, lsl #3]
    b       .Lcl_next

.Lcl_c2:
    mov     x0, x28
    adrp    x1, .Lopt_json
    add     x1, x1, :lo12:.Lopt_json
    bl      str_eq
    cbz     x0, .Lcl_c3
    mov     w23, #1
    b       .Lcl_next

.Lcl_c3:
    mov     x0, x28
    adrp    x1, .Lopt_loops
    add     x1, x1, :lo12:.Lopt_loops
    bl      str_eq
    cbz     x0, .Lcl_pos
    add     x27, x27, #1
    cmp     x27, x19
    b.hs    .Lusage
    ldr     x0, [x20, x27, lsl #3]
    bl      parse_u64
    cbnz    x1, .Lusage
    mov     x24, x0
    b       .Lcl_next

.Lcl_pos:
    cbnz    x25, .Lcl_pos2
    mov     x25, x28
    b       .Lcl_next
.Lcl_pos2:
    cbnz    x26, .Lusage
    mov     x26, x28

.Lcl_next:
    add     x27, x27, #1
    b       .Lcl_lp

.Lcl_done:
    cbz     x25, .Lusage

    // Initialize SUBWSP1 store: external --wsp path OR embedded .rodata store
    cbz     x22, .Linit_embedded
    mov     x0, x21
    mov     x1, x22
    bl      wsp_store_open
    b       .Lchk_store

.Linit_embedded:
    adrp    x1, g_embedded_wsp
    add     x1, x1, :lo12:g_embedded_wsp
    adrp    x2, g_embedded_wsp_end
    add     x2, x2, :lo12:g_embedded_wsp_end
    sub     x2, x2, x1
    mov     x0, x21
    bl      riggs_store_init_mem

.Lchk_store:
    cmp     x0, #0
    b.lt    .Lerr_store

    // Check "info" command
    mov     x0, x25
    adrp    x1, .Lcmd_info
    add     x1, x1, :lo12:.Lcmd_info
    bl      str_eq
    cbz     x0, .Lalloc_ws
    mov     x0, x21
    bl      emit_info_json
    mov     x0, #0
    bl      sys_exit

.Lalloc_ws:
    mov     x0, x21
    bl      riggs_alloc_workspace
    cmp     x0, #0
    b.lt    .Lerr_mem

    // Check "batch" command
    mov     x0, x25
    adrp    x1, .Lcmd_batch
    add     x1, x1, :lo12:.Lcmd_batch
    bl      str_eq
    cbz     x0, .Lchk_single
    mov     x0, x21
    bl      run_batch_stdin
    mov     x0, #0
    bl      sys_exit

.Lchk_single:
    cbz     x26, .Lusage

    // "walk" command
    mov     x0, x25
    adrp    x1, .Lcmd_walk
    add     x1, x1, :lo12:.Lcmd_walk
    bl      str_eq
    cbz     x0, .Lchk_lookup
    mov     x2, #8
    cbz     x24, .Ldo_walk
    mov     x2, x24
.Ldo_walk:
    mov     x0, x21
    mov     x1, x26
    mov     w3, w23
    bl      run_walk_command
    mov     x0, #0
    bl      sys_exit

.Lchk_lookup:
    mov     w27, #MODE_DAK_LOOKUP
    mov     x28, #2
    mov     x0, x25
    adrp    x1, .Lcmd_lookup
    add     x1, x1, :lo12:.Lcmd_lookup
    bl      str_eq
    cbnz    x0, .Ldo_single

    mov     w27, #MODE_EN_LOOKUP
    mov     x28, #2
    mov     x0, x25
    adrp    x1, .Lcmd_en
    add     x1, x1, :lo12:.Lcmd_en
    bl      str_eq
    cbnz    x0, .Ldo_single

    mov     w27, #MODE_DAK_ROOT_1HOP
    mov     x28, #3
    mov     x0, x25
    adrp    x1, .Lcmd_root
    add     x1, x1, :lo12:.Lcmd_root
    bl      str_eq
    cbz     x0, .Lusage

.Ldo_single:
    cbz     x24, .Lds_go
    mov     x28, x24
.Lds_go:
    sub     sp, sp, #112
    mov     x0, x26
    mov     x1, sp
    mov     w2, w27
    bl      encode_utf8_query

    mov     x0, x21
    mov     x1, sp
    mov     x2, x28
    bl      riggs_forward_1tok
    add     sp, sp, #112

    mov     x1, x0
    mov     x0, x21
    cbz     w23, .Lds_text
    bl      emit_record_json
    b       .Lds_exit
.Lds_text:
    bl      emit_record_text
.Lds_exit:
    mov     x0, #0
    bl      sys_exit

.Lusage:
    mov     x0, #2
    adrp    x1, .Lmsg_usage
    add     x1, x1, :lo12:.Lmsg_usage
    bl      write_cstr
    mov     x0, #2
    bl      sys_exit

.Lerr_store:
    mov     x0, #2
    adrp    x1, .Lmsg_store_err
    add     x1, x1, :lo12:.Lmsg_store_err
    bl      write_cstr
    mov     x0, #3
    bl      sys_exit

.Lerr_mem:
    mov     x0, #2
    adrp    x1, .Lmsg_mem_err
    add     x1, x1, :lo12:.Lmsg_mem_err
    bl      write_cstr
    mov     x0, #4
    bl      sys_exit

// ============================================================================
// Read-only tables, strings, and embedded RIGGS 1890 WSP + Payload blobs
// ============================================================================
    .section .rodata

.Lopt_wsp:      .asciz "--wsp"
.Lopt_json:     .asciz "--json"
.Lopt_loops:    .asciz "--loops"
.Lcmd_lookup:   .asciz "lookup"
.Lcmd_en:       .asciz "en"
.Lcmd_root:     .asciz "root"
.Lcmd_walk:     .asciz "walk"
.Lcmd_batch:    .asciz "batch"
.Lcmd_info:     .asciz "info"

.Lrj_open:      .asciz "{\"id\":"
.Lrj_loops:     .asciz ",\"loops\":"
.Lrj_es:        .asciz ",\"early_stopped\":"
.Lrj_ns:        .asciz ",\"elapsed_ns\":"
.Lrj_rec:       .asciz ",\"record\":"
.Lrj_hops:      .asciz ",\"hops\":["
.Lrj_comma:     .asciz ","
.Lrj_hops_end:  .asciz "]}\n"
.Lrj_end:       .asciz "}\n"

.Lrt_hop_p1:    .asciz "[Hop "
.Lrt_hop_p2:    .asciz "] "
.Lrt_f1:        .asciz "[ARM64 Looped-WSP: id="
.Lrt_f2:        .asciz ", loops="
.Lrt_f3:        .asciz ", early_stop="
.Lrt_f4:        .asciz ", elapsed_ns="
.Lrt_f5:        .asciz "]\n"

.Linf_1:        .asciz "{\"binary\":\"dakota-riggs-pi5\",\"zero_libc\":true,\"n_dakota\":"
.Linf_2:        .asciz ",\"n_english\":"
.Linf_3:        .asciz ",\"wsp_bytes\":"
.Linf_4:        .asciz ",\"payload_bytes\":"
.Linf_5:        .asciz "}\n"

.Lmsg_usage:
    .asciz "Usage: dakota-riggs-pi5 [--wsp FILE] [--json] [--loops R] <lookup|en|root|walk> <word> | batch | info\n"
.Lmsg_store_err: .asciz "error: failed to validate SUBWSP1 lexicon store\n"
.Lmsg_mem_err:   .asciz "error: failed to allocate workspace\n"

// 128-byte ASCII lookup tables:
//   0 = skip, 1..39 = unified symbol ID, 255 = invalid char (-> NOT_FOUND)
// Unified IDs:
//   a=1 b=2 c=3 d=4 e=5 g=6 h=7 i=8 k=9 m=10 n=11 o=12 p=13 s=14 t=15 u=16 w=17 y=18 z=19
//   ' '=29 '-'=30 f=31 j=32 l=33 q=34 r=35 v=36 x=37
    .balign 64
.Lascii_dak:
    // 0x00..0x1F (control chars: skip)
    .byte 0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0
    .byte 0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0
    // 0x20..0x2F: space, !, ", #, $, %, &, ', (, ), *, +, ,, -, ., / -> skip punct/hyphens/accents
    .byte 0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0
    // 0x30..0x3F: digits 0-9 -> invalid (255), : ; < = > ? -> skip
    .byte 255,255,255,255,255,255,255,255, 255,255,0,0,0,0,0,0
    // 0x40..0x5F: @, A..Z, [ \ ] ^ _  (map A-Z same as a-z; non-Dakota f/j/l/q/r/v/x -> 31..37)
    .byte 0, 1,2,3,4,5,31,6, 7,8,32,9,33,10,11,12
    .byte 13,34,35,14,15,16,36,17, 37,18,19, 0,0,0,0,0
    // 0x60..0x7F: `, a..z, { | } ~ DEL
    .byte 0, 1,2,3,4,5,31,6, 7,8,32,9,33,10,11,12
    .byte 13,34,35,14,15,16,36,17, 37,18,19, 0,0,0,0,0

    .balign 64
.Lascii_en:
    // 0x00..0x1F
    .byte 0,0,0,0,0,0,0,0, 0,29,0,0,0,0,0,0
    .byte 0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0
    // 0x20..0x2F: space=29, '-'=30, others skip
    .byte 29,0,0,0,0,0,0,0, 0,0,0,0,0,30,0,0
    // 0x30..0x3F: digits invalid, punct skip
    .byte 255,255,255,255,255,255,255,255, 255,255,0,0,0,0,0,0
    // 0x40..0x5F: @, A..Z
    .byte 0, 1,2,3,4,5,31,6, 7,8,32,9,33,10,11,12
    .byte 13,34,35,14,15,16,36,17, 37,18,19, 0,0,0,0,0
    // 0x60..0x7F: `, a..z
    .byte 0, 1,2,3,4,5,31,6, 7,8,32,9,33,10,11,12
    .byte 13,34,35,14,15,16,36,17, 37,18,19, 0,0,0,0,0

    .balign 4096
g_embedded_wsp:
    .incbin "build/stores/dakota_lexicon.wsp"
g_embedded_wsp_end:

    .balign 4096
g_embedded_payload:
    .incbin "build/stores/riggs_payload.bin"
g_embedded_payload_end:

    .bss
    .balign 64
g_ctx:
    .skip   CTX_SIZEOF
    .balign 64
g_batch_in:
    .skip   16384
    .balign 64
g_line_buf:
    .skip   256
