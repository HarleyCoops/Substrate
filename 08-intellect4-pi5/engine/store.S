// SUBI4ST v1 expert-store loader, overflow-safe 64-bit header & descriptor validator,
// and O(1) global / per-layer / per-expert descriptor accessors.

.include "constants.inc"

    .text

// ============================================================================
// int64_t store_check_header(const void *hdr x0, uint64_t actual_size x1)
// Returns 0 if valid, negative error code (-1 .. -20) on any corruption/overflow.
// ============================================================================
    .global store_check_header
store_check_header:
    cmp     x1, #PAGE_SIZE
    b.lo    .Lsch_e1
    tst     x1, #0xfff
    b.ne    .Lsch_e2

    // Magic "SUBI4ST\0" == 0x0054533449425553 little-endian
    ldr     x2, [x0, #ST_HDR_MAGIC]
    movz    x3, #0x5553, lsl #0
    movk    x3, #0x4942, lsl #16
    movk    x3, #0x5334, lsl #32
    movk    x3, #0x0054, lsl #48
    cmp     x2, x3
    b.ne    .Lsch_e3

    ldr     w2, [x0, #ST_HDR_VERSION]
    cmp     w2, #ST_VERSION
    b.ne    .Lsch_e4

    ldr     w2, [x0, #ST_HDR_ENDIAN]
    movz    w3, #0x0304
    movk    w3, #0x0102, lsl #16
    cmp     w2, w3
    b.ne    .Lsch_e5

    ldr     x2, [x0, #ST_HDR_FILE_SIZE]
    cmp     x2, x1
    b.ne    .Lsch_e6

    // Load section offsets and lengths
    ldr     x4, [x0, #ST_HDR_MANIFEST_OFF]
    ldr     x5, [x0, #ST_HDR_MANIFEST_LEN]
    ldr     x6, [x0, #ST_HDR_BINDEX_OFF]
    ldr     x7, [x0, #ST_HDR_BINDEX_LEN]
    ldr     x8, [x0, #ST_HDR_SHARED_OFF]
    ldr     x9, [x0, #ST_HDR_SHARED_LEN]
    ldr     x10, [x0, #ST_HDR_EXPERTS_OFF]
    ldr     x11, [x0, #ST_HDR_EXPERTS_LEN]

    cmp     x4, #PAGE_SIZE
    b.ne    .Lsch_e7

    // Check 4096-alignment of all section boundaries
    orr     x12, x6, x8
    orr     x12, x12, x9
    orr     x12, x12, x10
    orr     x12, x12, x11
    tst     x12, #0xfff
    b.ne    .Lsch_e8

    // Overflow-safe range chain:
    // manifest_off + manifest_len <= bindex_off
    adds    x12, x4, x5
    b.cs    .Lsch_e9
    cmp     x12, x6
    b.hi    .Lsch_e9

    // bindex_off + bindex_len <= shared_off
    adds    x12, x6, x7
    b.cs    .Lsch_e10
    cmp     x12, x8
    b.hi    .Lsch_e10

    // shared_off + shared_len == experts_off
    adds    x12, x8, x9
    b.cs    .Lsch_e11
    cmp     x12, x10
    b.ne    .Lsch_e11

    // experts_off + experts_len == file_size
    adds    x12, x10, x11
    b.cs    .Lsch_e12
    cmp     x12, x1
    b.ne    .Lsch_e12

    // Architecture bounds
    ldr     w2, [x0, #ST_HDR_N_LAYERS]
    cbz     w2, .Lsch_e13
    cmp     w2, #128
    b.hi    .Lsch_e13

    ldr     w3, [x0, #ST_HDR_HC_MULT]
    cmp     w3, #4
    b.ne    .Lsch_e14

    ldr     w4, [x0, #ST_HDR_N_ROUTED_EXP]
    cbz     w4, .Lsch_e15
    ldr     w5, [x0, #ST_HDR_N_EXP_USED]
    cbz     w5, .Lsch_e15
    cmp     w5, #32
    b.hi    .Lsch_e15
    cmp     w5, w4
    b.hi    .Lsch_e15

    // Verify bindex_length == (8 + n_layers*32 + n_layers*n_routed_experts) * 64
    mul     w12, w2, w4             // n_layers * n_routed_experts
    lsl     w13, w2, #5             // n_layers * 32
    add     w12, w12, w13
    add     w12, w12, #8
    uxtw    x12, w12
    lsl     x12, x12, #6            // * 64
    cmp     x7, x12
    b.ne    .Lsch_e16

    ldr     w12, [x0, #ST_HDR_MAX_EXP_BYTES]
    cbz     w12, .Lsch_e17
    tst     w12, #0xfff
    b.ne    .Lsch_e17

    mov     x0, #0
    ret

.Lsch_e1:  mov x0, #-1
    ret
.Lsch_e2:  mov x0, #-2
    ret
.Lsch_e3:  mov x0, #-3
    ret
.Lsch_e4:  mov x0, #-4
    ret
.Lsch_e5:  mov x0, #-5
    ret
.Lsch_e6:  mov x0, #-6
    ret
.Lsch_e7:  mov x0, #-7
    ret
.Lsch_e8:  mov x0, #-8
    ret
.Lsch_e9:  mov x0, #-9
    ret
.Lsch_e10: mov x0, #-10
    ret
.Lsch_e11: mov x0, #-11
    ret
.Lsch_e12: mov x0, #-12
    ret
.Lsch_e13: mov x0, #-13
    ret
.Lsch_e14: mov x0, #-14
    ret
.Lsch_e15: mov x0, #-15
    ret
.Lsch_e16: mov x0, #-16
    ret
.Lsch_e17: mov x0, #-17
    ret

// ============================================================================
// int64_t store_check_descriptors(const void *resident_base x0, uint64_t file_size x1)
// Validates every shared tensor and expert extent in Section 2 against region bounds.
// ============================================================================
    .global store_check_descriptors
store_check_descriptors:
    stp     x19, x20, [sp, #-32]!
    stp     x21, x30, [sp, #16]
    mov     x19, x0
    mov     x20, x1

    bl      store_check_header
    cmp     x0, #0
    b.lt    .Lscd_ret

    ldr     x2, [x19, #ST_HDR_BINDEX_OFF]
    ldr     x3, [x19, #ST_HDR_SHARED_OFF]
    ldr     x4, [x19, #ST_HDR_SHARED_LEN]
    add     x5, x3, x4              // shared_end == experts_off
    ldr     w6, [x19, #ST_HDR_N_LAYERS]
    ldr     w7, [x19, #ST_HDR_N_ROUTED_EXP]
    ldr     w8, [x19, #ST_HDR_MAX_EXP_BYTES]

    // 1. Validate global + per-layer shared descriptors (8 + n_layers*32 entries)
    lsl     w9, w6, #5
    add     w9, w9, #8              // total shared slots
    add     x10, x19, x2            // cur bindex ptr
.Lscd_sh_lp:
    cbz     w9, .Lscd_exp_init
    ldr     x11, [x10, #BIND_T_OFFSET]
    ldr     x12, [x10, #BIND_T_LENGTH]
    cbz     x12, .Lscd_sh_next
    cmp     x11, x3
    b.lo    .Lscd_bad_sh
    adds    x13, x11, x12
    b.cs    .Lscd_bad_sh
    cmp     x13, x5
    b.hi    .Lscd_bad_sh
.Lscd_sh_next:
    add     x10, x10, #BIND_T_SIZEOF
    sub     w9, w9, #1
    b       .Lscd_sh_lp

.Lscd_exp_init:
    // x10 now points directly at Part 2C (routed expert descriptors)
    mul     w9, w6, w7              // n_layers * n_routed_experts
.Lscd_exp_lp:
    cbz     w9, .Lscd_ok
    ldr     x11, [x10, #BIND_E_EXT_OFF]
    ldr     w12, [x10, #BIND_E_EXT_LEN]
    cbz     w12, .Lscd_bad_exp
    cmp     w12, w8
    b.hi    .Lscd_bad_exp
    orr     x13, x11, x12
    tst     x13, #0xfff             // must be 4 KiB aligned
    b.ne    .Lscd_bad_exp
    cmp     x11, x5                 // >= experts_off
    b.lo    .Lscd_bad_exp
    adds    x13, x11, x12
    b.cs    .Lscd_bad_exp
    cmp     x13, x20                // <= file_size
    b.hi    .Lscd_bad_exp

    // Check w1, w3, w2 fit inside extent_aligned_len
    ldr     w13, [x10, #BIND_E_W1_OFF]
    ldr     w14, [x10, #BIND_E_W1_LEN]
    adds    w15, w13, w14
    b.cs    .Lscd_bad_exp
    cmp     w15, w12
    b.hi    .Lscd_bad_exp

    ldr     w13, [x10, #BIND_E_W3_OFF]
    ldr     w14, [x10, #BIND_E_W3_LEN]
    adds    w15, w13, w14
    b.cs    .Lscd_bad_exp
    cmp     w15, w12
    b.hi    .Lscd_bad_exp

    ldr     w13, [x10, #BIND_E_W2_OFF]
    ldr     w14, [x10, #BIND_E_W2_LEN]
    adds    w15, w13, w14
    b.cs    .Lscd_bad_exp
    cmp     w15, w12
    b.hi    .Lscd_bad_exp

    add     x10, x10, #BIND_E_SIZEOF
    sub     w9, w9, #1
    b       .Lscd_exp_lp

.Lscd_bad_sh:
    mov     x0, #-18
    b       .Lscd_ret
.Lscd_bad_exp:
    mov     x0, #-19
    b       .Lscd_ret
.Lscd_ok:
    mov     x0, #0
.Lscd_ret:
    ldp     x21, x30, [sp, #16]
    ldp     x19, x20, [sp], #32
    ret

// ============================================================================
// int64_t store_open(void *ctx x0, const char *path x1)
// Opens store, validates header and descriptors, mmaps [0 .. experts_offset) resident,
// populates g_ctx hyperparameters, and probes optional O_DIRECT descriptor.
// ============================================================================
    .global store_open
store_open:
    stp     x19, x20, [sp, #-48]!
    stp     x21, x22, [sp, #16]
    stp     x23, x30, [sp, #32]

    mov     x19, x0                 // ctx
    mov     x20, x1                 // path

    mov     x0, #-1
    str     x0, [x19, #CTX_STORE_FD_RO]
    str     x0, [x19, #CTX_STORE_FD_DIRECT]
    str     x0, [x19, #CTX_URING_FD]

    mov     x0, x20
    bl      sys_open_ro
    cmp     x0, #0
    b.lt    .Lso_ret
    mov     x21, x0                 // ro_fd
    str     x21, [x19, #CTX_STORE_FD_RO]

    mov     x0, x21
    bl      sys_fstat_size
    cmp     x0, #0
    b.lt    .Lso_fail
    mov     x22, x0                 // file_size
    str     x22, [x19, #CTX_STORE_FILE_SIZE]

    // Probe 4 KiB header first
    mov     x0, x21
    mov     x1, #PAGE_SIZE
    mov     x2, #0
    bl      sys_mmap_file_ro
    cmn     x0, #4095
    b.hi    .Lso_fail
    mov     x23, x0                 // hdr probe ptr

    mov     x0, x23
    mov     x1, x22
    bl      store_check_header
    cmp     x0, #0
    b.lt    .Lso_unmap_probe_fail

    ldr     x1, [x23, #ST_HDR_EXPERTS_OFF]
    str     x1, [x19, #CTX_RESIDENT_LEN]

    mov     x0, x23
    mov     x1, #PAGE_SIZE
    bl      sys_munmap

    // Map resident prefix [0 .. experts_offset) (header + manifest + bindex + shared weights)
    mov     x0, x21
    ldr     x1, [x19, #CTX_RESIDENT_LEN]
    mov     x2, #0
    bl      sys_mmap_file_ro
    cmn     x0, #4095
    b.hi    .Lso_fail
    mov     x23, x0
    str     x23, [x19, #CTX_RESIDENT_BASE]

    // Validate all binary descriptors in Section 2
    mov     x0, x23
    mov     x1, x22
    bl      store_check_descriptors
    cmp     x0, #0
    b.lt    .Lso_fail

    // Advise kernel that shared prefix will be needed
    mov     x0, x23
    ldr     x1, [x19, #CTX_RESIDENT_LEN]
    mov     x2, #MADV_WILLNEED
    bl      sys_madvise

    // Populate Section 2 table base pointers
    ldr     x2, [x23, #ST_HDR_BINDEX_OFF]
    add     x2, x23, x2
    str     x2, [x19, #CTX_BINDEX_GLOBAL]
    add     x3, x2, #512            // 8 * 64
    str     x3, [x19, #CTX_BINDEX_LAYERS]
    ldr     w4, [x23, #ST_HDR_N_LAYERS]
    add     x5, x3, x4, lsl #11     // + n_layers * 2048
    str     x5, [x19, #CTX_BINDEX_EXPERTS]

    // Copy hyperparameters into g_ctx
    ldr     w0, [x23, #ST_HDR_N_LAYERS]
    str w0, [x19, #CTX_N_LAYERS]
    ldr     w0, [x23, #ST_HDR_N_EMBD]
    str w0, [x19, #CTX_N_EMBD]
    ldr     w0, [x23, #ST_HDR_VOCAB_SIZE]
    str w0, [x19, #CTX_VOCAB_SIZE]
    ldr     w0, [x23, #ST_HDR_N_HEADS]
    str w0, [x19, #CTX_N_HEADS]
    ldr     w0, [x23, #ST_HDR_HEAD_DIM]
    str w0, [x19, #CTX_HEAD_DIM]
    ldr     w0, [x23, #ST_HDR_ROPE_DIM]
    str w0, [x19, #CTX_ROPE_DIM]
    ldr     w0, [x23, #ST_HDR_Q_LORA_RANK]
    str w0, [x19, #CTX_Q_LORA_RANK]
    ldr     w0, [x23, #ST_HDR_O_GROUPS]
    str w0, [x19, #CTX_O_GROUPS]
    ldr     w0, [x23, #ST_HDR_O_LORA_RANK]
    str w0, [x19, #CTX_O_LORA_RANK]
    ldr     w0, [x23, #ST_HDR_SLIDING_WIN]
    str w0, [x19, #CTX_SLIDING_WIN]
    ldr     w0, [x23, #ST_HDR_IDX_N_HEADS]
    str w0, [x19, #CTX_IDX_N_HEADS]
    ldr     w0, [x23, #ST_HDR_IDX_HEAD_DIM]
    str w0, [x19, #CTX_IDX_HEAD_DIM]
    ldr     w0, [x23, #ST_HDR_IDX_TOP_K]
    str w0, [x19, #CTX_IDX_TOP_K]
    ldr     w0, [x23, #ST_HDR_MOE_INTER]
    str w0, [x19, #CTX_MOE_INTER]
    ldr     w0, [x23, #ST_HDR_N_SHARED_EXP]
    str w0, [x19, #CTX_N_SHARED_EXP]
    ldr     w0, [x23, #ST_HDR_N_ROUTED_EXP]
    str w0, [x19, #CTX_N_ROUTED_EXP]
    ldr     w0, [x23, #ST_HDR_N_EXP_USED]
    str w0, [x19, #CTX_N_EXP_USED]
    ldr     w0, [x23, #ST_HDR_N_HASH_LAYERS]
    str w0, [x19, #CTX_N_HASH_LAYERS]
    ldr     w0, [x23, #ST_HDR_HC_MULT]
    str w0, [x19, #CTX_HC_MULT]
    ldr     w0, [x23, #ST_HDR_HC_SINKHORN]
    str w0, [x19, #CTX_HC_SINKHORN]
    ldr     w0, [x23, #ST_HDR_N_CTX_ORIG]
    str w0, [x19, #CTX_N_CTX_ORIG]
    ldr     w0, [x23, #ST_HDR_BOS_ID]
    str w0, [x19, #CTX_BOS_ID]
    ldr     w0, [x23, #ST_HDR_EOS_ID_0]
    str w0, [x19, #CTX_EOS_ID_0]
    ldr     w0, [x23, #ST_HDR_EOS_ID_1]
    str w0, [x19, #CTX_EOS_ID_1]
    ldr     w0, [x23, #ST_HDR_RMS_EPS]
    str w0, [x19, #CTX_RMS_EPS]
    ldr     w0, [x23, #ST_HDR_HC_EPS]
    str w0, [x19, #CTX_HC_EPS]
    ldr     w0, [x23, #ST_HDR_ROUTED_SCALE]
    str w0, [x19, #CTX_ROUTED_SCALE]
    ldr     w0, [x23, #ST_HDR_SWIGLU_LIMIT]
    str w0, [x19, #CTX_SWIGLU_LIMIT]
    ldr     w0, [x23, #ST_HDR_MAX_EXP_BYTES]
    str w0, [x19, #CTX_MAX_EXP_BYTES]

    // Optional O_DIRECT open for direct NVMe DMA into 4 KiB-aligned LRU slab
    mov     x0, x20
    bl      sys_open_odirect
    cmp     x0, #0
    b.lt    .Lso_ok
    str     x0, [x19, #CTX_STORE_FD_DIRECT]

.Lso_ok:
    mov     x0, #0
    b       .Lso_ret

.Lso_unmap_probe_fail:
    mov     x22, x0
    mov     x0, x23
    mov     x1, #PAGE_SIZE
    bl      sys_munmap
    mov     x0, x22
.Lso_fail:
    cmp     x0, #0
    csinv   x0, x0, xzr, lt
.Lso_ret:
    ldp     x23, x30, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #48
    ret

// ============================================================================
// store_get_global_ptr(const void *ctx x0, uint32_t gslot w1)
// Returns: x0 = const void *data, w1 = dtype_id, x2 = length
// ============================================================================
    .global store_get_global_ptr
store_get_global_ptr:
    ldr     x3, [x0, #CTX_BINDEX_GLOBAL]
    uxtw    x4, w1
    add     x3, x3, x4, lsl #6
    ldr     x4, [x3, #BIND_T_OFFSET]
    ldr     x2, [x3, #BIND_T_LENGTH]
    ldr     w1, [x3, #BIND_T_DTYPE]
    cbz     x2, .Lsgg_null
    ldr     x5, [x0, #CTX_RESIDENT_BASE]
    add     x0, x5, x4
    ret
.Lsgg_null:
    mov     x0, #0
    ret

// ============================================================================
// store_get_layer_ptr(const void *ctx x0, uint32_t layer w1, uint32_t lslot w2)
// Returns: x0 = const void *data (0 if absent), w1 = dtype_id, x2 = length
// ============================================================================
    .global store_get_layer_ptr
store_get_layer_ptr:
    ldr     x3, [x0, #CTX_BINDEX_LAYERS]
    lsl     w4, w1, #5
    add     w4, w4, w2
    uxtw    x4, w4
    add     x3, x3, x4, lsl #6
    ldr     x4, [x3, #BIND_T_OFFSET]
    ldr     x2, [x3, #BIND_T_LENGTH]
    ldr     w1, [x3, #BIND_T_DTYPE]
    cbz     x2, .Lsgl_null
    ldr     x5, [x0, #CTX_RESIDENT_BASE]
    add     x0, x5, x4
    ret
.Lsgl_null:
    mov     x0, #0
    ret

// ============================================================================
// store_get_layer_ratio(const void *ctx x0, uint32_t layer w1) -> w0 = ratio (0, 4, 128)
// ============================================================================
    .global store_get_layer_ratio
store_get_layer_ratio:
    ldr     x2, [x0, #CTX_RESIDENT_BASE]
    add     x2, x2, #ST_HDR_COMP_RATIOS
    ldrh    w0, [x2, w1, uxtw #1]
    ret

// ============================================================================
// store_get_expert_desc(const void *ctx x0, uint32_t layer w1, uint32_t expert w2)
// Returns: x0 = const bindex_expert_t *
// ============================================================================
    .global store_get_expert_desc
store_get_expert_desc:
    ldr     w3, [x0, #CTX_N_ROUTED_EXP]
    madd    w4, w1, w3, w2
    uxtw    x4, w4
    ldr     x5, [x0, #CTX_BINDEX_EXPERTS]
    add     x0, x5, x4, lsl #6
    ret
