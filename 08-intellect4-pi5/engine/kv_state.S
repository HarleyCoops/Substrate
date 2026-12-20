// NVMe KV + Compressor state snapshot save and load ("SUBI4KV\0" v1)
// Serializes cur_pos, raw SWA ring, CSA/HCA/LID compressed caches, and partial-block
// CSA/HCA/LID compressor staging buffers so decoding can pause and resume across runs.

.include "constants.inc"

    .text

// ============================================================================
// int64_t kv_state_save(const void *ctx x0, const char *path x1)
// ============================================================================
    .global kv_state_save
kv_state_save:
    stp     x19, x20, [sp, #-112]!
    stp     x21, x30, [sp, #16]
    // [sp, #32..95] = 64-byte SUBI4KV v1 header

    mov     x19, x0                 // ctx
    mov     x20, x1                 // path

    add     x0, sp, #32
    mov     x1, #KV_HDR_SIZEOF
    bl      mem_zero

    // Magic "SUBI4KV\0" == 0x00564b3449425553 little-endian
    movz    x2, #0x5553, lsl #0
    movk    x2, #0x4942, lsl #16
    movk    x2, #0x4b34, lsl #32    // '4'=0x34, 'K'=0x4b
    movk    x2, #0x0056, lsl #48    // 'V'=0x56, '\0'=0x00
    str     x2, [sp, #(32 + KV_HDR_MAGIC)]

    mov     w2, #1
    str     w2, [sp, #(32 + KV_HDR_VERSION)]
    ldr     w2, [x19, #CTX_KV_IS_F16]
    str     w2, [sp, #(32 + KV_HDR_KV_F16)]
    ldr     w2, [x19, #CTX_CUR_POS]
    str     w2, [sp, #(32 + KV_HDR_CUR_POS)]
    ldr     w2, [x19, #CTX_MAX_SEQ]
    str     w2, [sp, #(32 + KV_HDR_MAX_SEQ)]
    ldr     w2, [x19, #CTX_N_LAYERS]
    str     w2, [sp, #(32 + KV_HDR_N_LAYERS)]
    ldr     w2, [x19, #CTX_HEAD_DIM]
    str     w2, [sp, #(32 + KV_HDR_HEAD_DIM)]
    ldr     w2, [x19, #CTX_IDX_HEAD_DIM]
    str     w2, [sp, #(32 + KV_HDR_IDX_DIM)]
    ldr     x2, [x19, #CTX_KV_BLOB_BYTES]
    str     x2, [sp, #(32 + KV_HDR_BLOB_BYTES)]

    mov     x0, x20
    bl      sys_open_trunc_rw
    cmp     x0, #0
    b.lt    .Lkvs_ret
    mov     x21, x0                 // fd

    mov     x0, x21
    add     x1, sp, #32
    mov     x2, #KV_HDR_SIZEOF
    mov     x3, #0
    bl      sys_pwrite_all
    cmp     x0, #0
    b.lt    .Lkvs_close_err

    mov     x0, x21
    ldr     x1, [x19, #CTX_KV_BLOB_PTR]
    ldr     x2, [x19, #CTX_KV_BLOB_BYTES]
    mov     x3, #KV_HDR_SIZEOF
    bl      sys_pwrite_all
    cmp     x0, #0
    b.lt    .Lkvs_close_err

    mov     x0, x21
    bl      sys_fsync
    mov     x0, x21
    bl      sys_close
    mov     x0, #0
    b       .Lkvs_ret

.Lkvs_close_err:
    mov     x20, x0
    mov     x0, x21
    bl      sys_close
    mov     x0, x20
.Lkvs_ret:
    ldp     x21, x30, [sp, #16]
    ldp     x19, x20, [sp], #112
    ret

// ============================================================================
// int64_t kv_state_load(void *ctx x0, const char *path x1)
// ============================================================================
    .global kv_state_load
kv_state_load:
    stp     x19, x20, [sp, #-112]!
    stp     x21, x30, [sp, #16]
    // [sp, #32..95] = 64-byte SUBI4KV v1 header

    mov     x19, x0                 // ctx
    mov     x20, x1                 // path

    mov     x0, x20
    bl      sys_open_ro
    cmp     x0, #0
    b.lt    .Lkvl_ret
    mov     x21, x0                 // fd

    mov     x0, x21
    bl      sys_fstat_size
    ldr     x2, [x19, #CTX_KV_BLOB_BYTES]
    add     x2, x2, #KV_HDR_SIZEOF
    cmp     x0, x2
    b.ne    .Lkvl_bad

    mov     x0, x21
    add     x1, sp, #32
    mov     x2, #KV_HDR_SIZEOF
    mov     x3, #0
    bl      sys_pread_all
    cmp     x0, #0
    b.lt    .Lkvl_close

    // Verify magic, version, architecture match
    ldr     x2, [sp, #(32 + KV_HDR_MAGIC)]
    movz    x3, #0x5553, lsl #0
    movk    x3, #0x4942, lsl #16
    movk    x3, #0x4b34, lsl #32
    movk    x3, #0x0056, lsl #48
    cmp     x2, x3
    b.ne    .Lkvl_bad

    ldr     w2, [sp, #(32 + KV_HDR_VERSION)]
    cmp     w2, #1
    b.ne    .Lkvl_bad

    ldr     w2, [sp, #(32 + KV_HDR_KV_F16)]
    ldr     w3, [x19, #CTX_KV_IS_F16]
    cmp     w2, w3
    b.ne    .Lkvl_bad

    ldr     w2, [sp, #(32 + KV_HDR_MAX_SEQ)]
    ldr     w3, [x19, #CTX_MAX_SEQ]
    cmp     w2, w3
    b.ne    .Lkvl_bad

    ldr     w2, [sp, #(32 + KV_HDR_N_LAYERS)]
    ldr     w3, [x19, #CTX_N_LAYERS]
    cmp     w2, w3
    b.ne    .Lkvl_bad

    ldr     w2, [sp, #(32 + KV_HDR_HEAD_DIM)]
    ldr     w3, [x19, #CTX_HEAD_DIM]
    cmp     w2, w3
    b.ne    .Lkvl_bad

    ldr     w2, [sp, #(32 + KV_HDR_IDX_DIM)]
    ldr     w3, [x19, #CTX_IDX_HEAD_DIM]
    cmp     w2, w3
    b.ne    .Lkvl_bad

    ldr     x2, [sp, #(32 + KV_HDR_BLOB_BYTES)]
    ldr     x3, [x19, #CTX_KV_BLOB_BYTES]
    cmp     x2, x3
    b.ne    .Lkvl_bad

    ldr     w2, [sp, #(32 + KV_HDR_CUR_POS)]
    ldr     w3, [x19, #CTX_MAX_SEQ]
    cmp     w2, w3
    b.hi    .Lkvl_bad

    mov     x0, x21
    ldr     x1, [x19, #CTX_KV_BLOB_PTR]
    ldr     x2, [x19, #CTX_KV_BLOB_BYTES]
    mov     x3, #KV_HDR_SIZEOF
    bl      sys_pread_all
    cmp     x0, #0
    b.lt    .Lkvl_close

    ldr     w2, [sp, #(32 + KV_HDR_CUR_POS)]
    str     w2, [x19, #CTX_CUR_POS]
    mov     x0, x21
    bl      sys_close
    mov     x0, #0
    b       .Lkvl_ret

.Lkvl_bad:
    mov     x0, #-22                // -EINVAL
.Lkvl_close:
    mov     x20, x0
    mov     x0, x21
    bl      sys_close
    mov     x0, x20
.Lkvl_ret:
    ldp     x21, x30, [sp, #16]
    ldp     x19, x20, [sp], #112
    ret
