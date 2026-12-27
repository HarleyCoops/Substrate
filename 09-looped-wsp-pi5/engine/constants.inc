// Linux AArch64 ABI constants, SUBWSP1 v1 binary store layout,
// and g_ctx engine context structure offsets.
// Strictly ARMv8.2-A compliant, zero libc dependencies.

// Linux AArch64 syscall numbers
.equ SYS_openat,            56
.equ SYS_close,             57
.equ SYS_read,              63
.equ SYS_write,             64
.equ SYS_fstat,             80
.equ SYS_exit,              93
.equ SYS_clock_gettime,     113
.equ SYS_munmap,            215
.equ SYS_mmap,              222

// File and mmap flags (Linux AArch64)
.equ AT_FDCWD,              -100
.equ O_RDONLY,              0x0
.equ O_WRONLY,              0x1
.equ O_RDWR,                0x2
.equ O_CREAT,               0x40
.equ O_TRUNC,               0x200

.equ PROT_READ,             0x1
.equ PROT_WRITE,            0x2
.equ PROT_RW,               0x3
.equ MAP_PRIVATE,           0x2
.equ MAP_ANONYMOUS,         0x20
.equ MAP_ANON_PRIV,         0x22

.equ CLOCK_MONOTONIC,       1
.equ STAT_SIZEOF,           128
.equ STAT_ST_SIZE,          48
.equ PAGE_SIZE,             4096

// SUBWSP1 v1 header constants
.equ WSP_VERSION,           1
.equ WSP_ENDIAN_TAG,        0x01020304

.equ WSP_STORAGE_CSR,       0
.equ WSP_STORAGE_CSC,       1
.equ WSP_STORAGE_DENSE,     2

.equ WSP_FLAG_GRID_5X5,     1

// SUBWSP1 Section 0 Header Offsets (4096 B)
.equ WSP_HDR_MAGIC,         0x000
.equ WSP_HDR_VERSION,       0x008
.equ WSP_HDR_ENDIAN,        0x00C
.equ WSP_HDR_FILE_SIZE,     0x010
.equ WSP_HDR_MANIFEST_OFF,  0x018
.equ WSP_HDR_MANIFEST_LEN,  0x020
.equ WSP_HDR_BINDEX_OFF,    0x028
.equ WSP_HDR_BINDEX_LEN,    0x030
.equ WSP_HDR_PAYLOAD_OFF,   0x038
.equ WSP_HDR_PAYLOAD_LEN,   0x040

.equ WSP_HDR_D_MODEL,       0x048
.equ WSP_HDR_N_LAYERS,      0x04C
.equ WSP_HDR_N_FIELDS,      0x050
.equ WSP_HDR_POS_FIELD,     0x054
.equ WSP_HDR_VOCAB_OUT,     0x058
.equ WSP_HDR_READOUT_MODE,  0x05C
.equ WSP_HDR_MASK_MODE,     0x060
.equ WSP_HDR_MAX_TOKENS,    0x064
.equ WSP_HDR_MAX_NEW,       0x068
.equ WSP_HDR_END_ID,        0x06C
.equ WSP_HDR_OUT_TOK_NF,    0x070
.equ WSP_HDR_OUT_TOK_SLOT,  0x074
.equ WSP_HDR_LOOP_CONST,    0x078
.equ WSP_HDR_LOOP_LIN,      0x07C
.equ WSP_HDR_LOOP_DIV,      0x080
.equ WSP_HDR_LOOP_LOG2,     0x084
.equ WSP_HDR_LOOP_N_MODE,   0x088
.equ WSP_HDR_TOTAL_HEADS,   0x08C
.equ WSP_HDR_MAX_D_FF,      0x090
.equ WSP_HDR_MAX_SK,        0x094
.equ WSP_HDR_MAX_SV,        0x098
.equ WSP_HDR_FLAGS,         0x09C
.equ WSP_HDR_N_IN_FIELDS,   0x0A0
.equ WSP_HDR_OUT_TOK_TMPL,  0x0A8

// wsp_mat_t (48 B)
.equ MAT_PTR_OFF,           0
.equ MAT_IDX_OFF,           8
.equ MAT_VAL_OFF,           16
.equ MAT_N_ROWS,            24
.equ MAT_N_COLS,            28
.equ MAT_NNZ,               32
.equ MAT_STORAGE,           36
.equ MAT_RESERVED,          40
.equ MAT_SIZEOF,            48

// wsp_layer_t (416 B)
.equ LAY_N_HEADS,           0
.equ LAY_HEAD_START,        4
.equ LAY_SK,                8
.equ LAY_SV,                12
.equ LAY_D_FF,              16
.equ LAY_RESERVED,          20
.equ LAY_WQ,                24
.equ LAY_WK,                72
.equ LAY_WV,                120
.equ LAY_WO,                168
.equ LAY_W1,                216
.equ LAY_B1,                264
.equ LAY_W2,                312
.equ LAY_B2,                360
.equ LAY_SIZEOF,            416

// wsp_head_t (32 B)
.equ HD_DK,                 0
.equ HD_DV,                 4
.equ HD_Q_OFF,              8
.equ HD_V_OFF,              12
.equ HD_IS_CAUSAL,          16
.equ HD_RESERVED,           20
.equ HD_INV_SQRT,           24
.equ HD_SIZEOF,             32

// wsp_attn_args_t (64 B, passed on stack to attention kernels)
.equ AARG_N_Q,              0
.equ AARG_N_K,              8
.equ AARG_Q_STRIDE,         16
.equ AARG_V_STRIDE,         24
.equ AARG_DK,               32
.equ AARG_DV,               40
.equ AARG_IS_CAUSAL,        48
.equ AARG_INV_SQRT,         56
.equ AARG_SIZEOF,           64

// wsp_ctx_t offsets (512 B in .bss)
.equ CTX_BASE_PTR,          0       // const void * (mmap base)
.equ CTX_FILE_SIZE,         8       // uint64_t
.equ CTX_STORE_FD,          16      // int64_t
.equ CTX_EMB_TBL,           24      // const wsp_mat_t *
.equ CTX_WOUT_DESC,         32      // const wsp_mat_t *
.equ CTX_BOUT_DESC,         40      // const wsp_mat_t *
.equ CTX_LAYERS_TBL,        48      // const wsp_layer_t *
.equ CTX_HEADS_TBL,         56      // const wsp_head_t *

.equ CTX_D_MODEL,           64      // u32
.equ CTX_N_LAYERS,          68      // u32
.equ CTX_N_FIELDS,          72      // u32
.equ CTX_N_IN_FIELDS,       76      // u32
.equ CTX_POS_FIELD,         80      // u32
.equ CTX_VOCAB_OUT,         84      // u32
.equ CTX_READOUT_MODE,      88      // u32
.equ CTX_MASK_MODE,         92      // u32
.equ CTX_MAX_TOKENS,        96      // u32
.equ CTX_MAX_NEW,           100     // u32
.equ CTX_END_ID,            104     // i32
.equ CTX_OUT_TOK_NF,        108     // u32
.equ CTX_OUT_TOK_SLOT,      112     // u32
.equ CTX_LOOP_CONST,        116     // i32
.equ CTX_LOOP_LIN,          120     // u32
.equ CTX_LOOP_DIV,          124     // u32
.equ CTX_LOOP_LOG2,         128     // u32
.equ CTX_LOOP_N_MODE,       132     // u32
.equ CTX_TOTAL_HEADS,       136     // u32
.equ CTX_MAX_D_FF,          140     // u32
.equ CTX_MAX_SK,            144     // u32
.equ CTX_MAX_SV,            148     // u32
.equ CTX_FLAGS,             152     // u32
.equ CTX_EARLY_STOP,        156     // u32 (1=enabled, 0=disabled)

.equ CTX_GRID_SIDE,         160     // u32 (0=full attn, >0=exact 5x5 local grid)
.equ CTX_LOOPS_OVERRIDE,    164     // u32 (0=use rule)
.equ CTX_MAX_NEW_OVR,       168     // u32 (0=use header)
.equ CTX_USE_KV_CACHE,      172     // u32 (0/1)

// Workspace allocations
.equ CTX_WORK_PTR,          176     // void *
.equ CTX_WORK_BYTES,        184     // uint64_t
.equ CTX_H_CUR,             192     // double *
.equ CTX_H_ALT,             200     // double *
.equ CTX_H_LOOP_PREV,       208     // double *
.equ CTX_Q_BUF,             216     // double *
.equ CTX_K_BUF,             224     // double *
.equ CTX_V_BUF,             232     // double *
.equ CTX_ATTN_OUT,          240     // double *
.equ CTX_SCORES_BUF,        248     // double *
.equ CTX_LOGITS_BUF,        256     // double *
.equ CTX_KV_BASE,           264     // double *
.equ CTX_KV_BYTES,          272     // uint64_t
.equ CTX_KV_CAP,            280     // uint64_t (max cached seq tokens)
.equ CTX_KV_LEN,            288     // uint64_t (current cached seq tokens)
.equ CTX_KV_LAYER_STRIDE,   296     // uint64_t (bytes per (loop, layer) K+V block)
.equ CTX_KV_LOOP_STRIDE,    304     // uint64_t (bytes per loop across all layers)

// Input/output buffers and paths
.equ CTX_SEQ_BUF,           312     // uint32_t * (sequence token matrix)
.equ CTX_SEQ_BYTES,         320     // uint64_t
.equ CTX_SEQ_CAP,           328     // uint64_t (max token rows in seq_buf)
.equ CTX_OUT_IDS_BUF,       336     // uint32_t *
.equ CTX_OUT_IDS_BYTES,     344     // uint64_t
.equ CTX_OUT_IDS_CAP,       352     // uint64_t

.equ CTX_DUMP_LOGITS_PATH,  360     // const char *
.equ CTX_TRACE_FRAMES_PATH, 368     // const char *
.equ CTX_OUT_IDS_PATH,      376     // const char *
.equ CTX_TRACE_FD,          384     // int64_t (-1 if closed)

// Telemetry
.equ CTX_N_INPUT_TOK,       392     // uint64_t
.equ CTX_LOOPS_BUDGET,      400     // uint64_t
.equ CTX_LOOPS_EXECUTED,    408     // uint64_t
.equ CTX_EARLY_STOPPED,     416     // uint64_t
.equ CTX_GEN_COUNT,         424     // uint64_t
.equ CTX_ELAPSED_NS,        432     // uint64_t
.equ CTX_LAST_LOGITS_ROWS,  440     // uint64_t
.equ CTX_TRACE_STRIDE,      448     // uint64_t (write trace every N loops, default 1)

.equ CTX_SIZEOF,            512
