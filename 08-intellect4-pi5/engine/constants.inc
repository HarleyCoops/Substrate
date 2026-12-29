// Linux AArch64 ABI constants, SUBI4ST v1 store layout, SUBI4KV v1 state layout,
// and g_ctx engine context structure offsets.

// Linux AArch64 syscall numbers
.equ SYS_unlinkat,          35
.equ SYS_openat,            56
.equ SYS_close,             57
.equ SYS_read,              63
.equ SYS_write,             64
.equ SYS_pread64,           67
.equ SYS_pwrite64,          68
.equ SYS_fstat,             80
.equ SYS_fsync,             82
.equ SYS_exit,              93
.equ SYS_clock_gettime,     113
.equ SYS_socket,            198
.equ SYS_bind,              200
.equ SYS_listen,            201
.equ SYS_accept,            202
.equ SYS_munmap,            215
.equ SYS_mmap,              222
.equ SYS_madvise,           233
.equ SYS_io_uring_setup,    425
.equ SYS_io_uring_enter,    426

// File and mmap flags (Linux AArch64 verified via gcc offset probe)
.equ AT_FDCWD,              -100
.equ O_RDONLY,              0x0
.equ O_WRONLY,              0x1
.equ O_RDWR,                0x2
.equ O_CREAT,               0x40
.equ O_TRUNC,               0x200
.equ O_APPEND,              0x400
.equ O_DIRECT,              0x10000
.equ O_CLOEXEC,             0x80000

.equ PROT_READ,             0x1
.equ PROT_WRITE,            0x2
.equ PROT_RW,               0x3
.equ MAP_SHARED,            0x1
.equ MAP_PRIVATE,           0x2
.equ MAP_ANONYMOUS,         0x20
.equ MAP_ANON_PRIV,         0x22

.equ MADV_WILLNEED,         3
.equ MADV_DONTNEED,         4

.equ AF_UNIX,               1
.equ SOCK_STREAM,           1
.equ CLOCK_MONOTONIC,       1

// struct stat (Linux AArch64: 128 B, st_size at +48)
.equ STAT_SIZEOF,           128
.equ STAT_ST_SIZE,          48

// io_uring ABI constants & offsets (Linux AArch64 verified via gcc offset probe)
.equ URING_ENTRIES,         32
.equ URING_PARAMS_SIZEOF,   120
.equ URING_P_SQ_ENTRIES,    0
.equ URING_P_CQ_ENTRIES,    4
.equ URING_P_SQ_OFF,        40
.equ URING_P_CQ_OFF,        80

.equ SQOFF_HEAD,            0
.equ SQOFF_TAIL,            4
.equ SQOFF_RING_MASK,       8
.equ SQOFF_RING_ENTRIES,    12
.equ SQOFF_ARRAY,           24

.equ CQOFF_HEAD,            0
.equ CQOFF_TAIL,            4
.equ CQOFF_RING_MASK,       8
.equ CQOFF_RING_ENTRIES,    12
.equ CQOFF_CQES,            20

.equ IORING_OFF_SQ_RING,    0x0
.equ IORING_OFF_CQ_RING,    0x8000000
.equ IORING_OFF_SQES,       0x10000000

.equ IORING_OP_READ,        22
.equ IORING_ENTER_GETEVENTS, 1

.equ SQE_SIZEOF,            64
.equ SQE_OPCODE,            0
.equ SQE_FLAGS,             1
.equ SQE_IOPRIO,            2
.equ SQE_FD,                4
.equ SQE_OFF,               8
.equ SQE_ADDR,              16
.equ SQE_LEN,               24
.equ SQE_RW_FLAGS,          28
.equ SQE_USER_DATA,         32

.equ CQE_SIZEOF,            16
.equ CQE_USER_DATA,         0
.equ CQE_RES,               8
.equ CQE_FLAGS,             12

// I/O backend modes
.equ IO_MODE_AUTO,          0
.equ IO_MODE_URING,         1
.equ IO_MODE_MMAP,          2
.equ IO_MODE_PREAD,         3

// GGML dtype IDs
.equ GGML_TYPE_F32,         0
.equ GGML_TYPE_F16,         1
.equ GGML_TYPE_Q4_0,        2
.equ GGML_TYPE_Q8_0,        8
.equ GGML_TYPE_Q8_1,        9
.equ GGML_TYPE_Q8_K,        15
.equ GGML_TYPE_IQ2_XXS,     16
.equ GGML_TYPE_IQ1_S,       19
.equ GGML_TYPE_I32,         26

// SUBI4ST v1 header offsets (Section 0: 4096 B)
.equ PAGE_SIZE,             4096
.equ ST_MAGIC_U64_LO,       0x3449425553   // "SUBI4ST\0" = 0x0054533449425553
.equ ST_VERSION,            1
.equ ST_ENDIAN_TAG,         0x01020304

.equ ST_HDR_MAGIC,          0x000
.equ ST_HDR_VERSION,        0x008
.equ ST_HDR_ENDIAN,         0x00C
.equ ST_HDR_FILE_SIZE,      0x010
.equ ST_HDR_MANIFEST_OFF,   0x018
.equ ST_HDR_MANIFEST_LEN,   0x020
.equ ST_HDR_BINDEX_OFF,     0x028
.equ ST_HDR_BINDEX_LEN,     0x030
.equ ST_HDR_SHARED_OFF,     0x038
.equ ST_HDR_SHARED_LEN,     0x040
.equ ST_HDR_EXPERTS_OFF,    0x048
.equ ST_HDR_EXPERTS_LEN,    0x050

.equ ST_HDR_N_LAYERS,       0x058
.equ ST_HDR_N_EMBD,         0x05C
.equ ST_HDR_VOCAB_SIZE,     0x060
.equ ST_HDR_N_HEADS,        0x064
.equ ST_HDR_HEAD_DIM,       0x068
.equ ST_HDR_ROPE_DIM,       0x06C
.equ ST_HDR_Q_LORA_RANK,    0x070
.equ ST_HDR_O_GROUPS,       0x074
.equ ST_HDR_O_LORA_RANK,    0x078
.equ ST_HDR_SLIDING_WIN,    0x07C
.equ ST_HDR_IDX_N_HEADS,    0x080
.equ ST_HDR_IDX_HEAD_DIM,   0x084
.equ ST_HDR_IDX_TOP_K,      0x088
.equ ST_HDR_MOE_INTER,      0x08C
.equ ST_HDR_N_SHARED_EXP,   0x090
.equ ST_HDR_N_ROUTED_EXP,   0x094
.equ ST_HDR_N_EXP_USED,     0x098
.equ ST_HDR_N_HASH_LAYERS,  0x09C
.equ ST_HDR_HC_MULT,        0x0A0
.equ ST_HDR_HC_SINKHORN,    0x0A4
.equ ST_HDR_N_CTX_ORIG,     0x0A8
.equ ST_HDR_BOS_ID,         0x0AC
.equ ST_HDR_EOS_ID_0,       0x0B0
.equ ST_HDR_EOS_ID_1,       0x0B4
.equ ST_HDR_RMS_EPS,        0x0B8
.equ ST_HDR_HC_EPS,         0x0BC
.equ ST_HDR_ROUTED_SCALE,   0x0C0
.equ ST_HDR_SWIGLU_LIMIT,   0x0C4
.equ ST_HDR_ROPE_BASE,      0x0C8
.equ ST_HDR_COMP_ROPE_BASE, 0x0CC
.equ ST_HDR_ROPE_SCALE,     0x0D0
.equ ST_HDR_YARN_BETA_FAST, 0x0D4
.equ ST_HDR_YARN_BETA_SLOW, 0x0D8
.equ ST_HDR_YARN_EXT_FAC,   0x0DC
.equ ST_HDR_N_SHARED_TENS,  0x0E0
.equ ST_HDR_MAX_EXP_BYTES,  0x0E4
.equ ST_HDR_MANIFEST_SHA256,0x100
.equ ST_HDR_COMP_RATIOS,    0x120

// bindex_tensor_t (64 B)
.equ BIND_T_SIZEOF,         64
.equ BIND_T_OFFSET,         0
.equ BIND_T_LENGTH,         8
.equ BIND_T_DTYPE,          16
.equ BIND_T_NDIMS,          20
.equ BIND_T_NE0,            24
.equ BIND_T_NE1,            32
.equ BIND_T_NE2,            40
.equ BIND_T_NE3,            48

// bindex_expert_t (64 B)
.equ BIND_E_SIZEOF,         64
.equ BIND_E_EXT_OFF,        0
.equ BIND_E_EXT_LEN,        8
.equ BIND_E_W1_OFF,         12
.equ BIND_E_W1_LEN,         16
.equ BIND_E_W1_DTYPE,       20
.equ BIND_E_W3_OFF,         24
.equ BIND_E_W3_LEN,         28
.equ BIND_E_W3_DTYPE,       32
.equ BIND_E_W2_OFF,         36
.equ BIND_E_W2_LEN,         40
.equ BIND_E_W2_DTYPE,       44

// Global shared tensor slots
.equ GSLOT_TOKEN_EMBD,      0
.equ GSLOT_OUT_HC_FN,       1
.equ GSLOT_OUT_HC_BASE,     2
.equ GSLOT_OUT_HC_SCALE,    3
.equ GSLOT_OUTPUT_NORM,     4
.equ GSLOT_OUTPUT,          5

// Per-layer shared tensor slots (0..31)
.equ LSLOT_HC_ATTN_FN,      0
.equ LSLOT_HC_ATTN_BASE,    1
.equ LSLOT_HC_ATTN_SCALE,   2
.equ LSLOT_ATTN_NORM,       3
.equ LSLOT_ATTN_Q_A,        4
.equ LSLOT_ATTN_Q_A_NORM,   5
.equ LSLOT_ATTN_Q_B,        6
.equ LSLOT_ATTN_KV,         7
.equ LSLOT_ATTN_KV_NORM,    8
.equ LSLOT_ATTN_SINKS,      9
.equ LSLOT_ATTN_OUT_A,      10
.equ LSLOT_ATTN_OUT_B,      11
.equ LSLOT_COMP_KV,         12
.equ LSLOT_COMP_GATE,       13
.equ LSLOT_COMP_APE,        14
.equ LSLOT_COMP_NORM,       15
.equ LSLOT_IDX_Q_B,         16
.equ LSLOT_IDX_PROJ,        17
.equ LSLOT_IDX_COMP_KV,     18
.equ LSLOT_IDX_COMP_GATE,   19
.equ LSLOT_IDX_COMP_APE,    20
.equ LSLOT_IDX_COMP_NORM,   21
.equ LSLOT_HC_FFN_FN,       22
.equ LSLOT_HC_FFN_BASE,     23
.equ LSLOT_HC_FFN_SCALE,    24
.equ LSLOT_FFN_NORM,        25
.equ LSLOT_FFN_GATE_INP,    26
.equ LSLOT_FFN_TID2EID,     27
.equ LSLOT_FFN_EXP_BIAS,    28
.equ LSLOT_FFN_GATE_SHEXP,  29
.equ LSLOT_FFN_UP_SHEXP,    30
.equ LSLOT_FFN_DOWN_SHEXP,  31

// Cache node struct (32 B per slot)
.equ CNODE_SIZEOF,          32
.equ CNODE_KEY,             0       // int64: (layer << 16) | expert, -1 if empty
.equ CNODE_PREV,            8       // int32: prev slot in LRU (-1 if head)
.equ CNODE_NEXT,            12      // int32: next slot in LRU (-1 if tail)
.equ CNODE_HASH_NEXT,       16      // int32: next slot in hash chain (-1 if end)
.equ CNODE_PINNED,          20      // uint32: bit 0 = transient per-call pin, bit 1 = persistent PIN
.equ CNODE_PAD,             24
.equ CNODE_PIN_TRANSIENT,   1
.equ CNODE_PIN_PERSISTENT,  2

// KV state snapshot header (64 B: "SUBI4KV\0")
.equ KV_HDR_SIZEOF,         64
.equ KV_HDR_MAGIC,          0
.equ KV_HDR_VERSION,        8
.equ KV_HDR_KV_F16,         12
.equ KV_HDR_CUR_POS,        16
.equ KV_HDR_MAX_SEQ,        20
.equ KV_HDR_N_LAYERS,       24
.equ KV_HDR_HEAD_DIM,       28
.equ KV_HDR_IDX_DIM,        32
.equ KV_HDR_BLOB_BYTES,     40

// Engine runtime context struct (g_ctx, 1024 B in .bss)
.equ CTX_SIZEOF,            1024
.equ CTX_STORE_FD_RO,       0       // int64 buffered RO fd
.equ CTX_STORE_FD_DIRECT,   8       // int64 O_DIRECT fd (-1 if unavailable)
.equ CTX_STORE_FILE_SIZE,   16      // uint64
.equ CTX_RESIDENT_BASE,     24      // void* mmap of [0 .. experts_offset)
.equ CTX_RESIDENT_LEN,      32      // uint64 (= experts_offset)
.equ CTX_FULL_MMAP_BASE,    40      // void* full store mmap (used in IO_MODE_MMAP)
.equ CTX_BINDEX_GLOBAL,     48      // void* Part 2A
.equ CTX_BINDEX_LAYERS,     56      // void* Part 2B
.equ CTX_BINDEX_EXPERTS,    64      // void* Part 2C

// Cached hyperparameters (copied from header for single-load access)
.equ CTX_N_LAYERS,          72      // uint32
.equ CTX_N_EMBD,            76      // uint32
.equ CTX_VOCAB_SIZE,        80      // uint32
.equ CTX_N_HEADS,           84      // uint32
.equ CTX_HEAD_DIM,          88      // uint32
.equ CTX_ROPE_DIM,          92      // uint32
.equ CTX_Q_LORA_RANK,       96      // uint32
.equ CTX_O_GROUPS,          100     // uint32
.equ CTX_O_LORA_RANK,       104     // uint32
.equ CTX_SLIDING_WIN,       108     // uint32
.equ CTX_IDX_N_HEADS,       112     // uint32
.equ CTX_IDX_HEAD_DIM,      116     // uint32
.equ CTX_IDX_TOP_K,         120     // uint32
.equ CTX_MOE_INTER,         124     // uint32
.equ CTX_N_SHARED_EXP,      128     // uint32
.equ CTX_N_ROUTED_EXP,      132     // uint32
.equ CTX_N_EXP_USED,        136     // uint32
.equ CTX_N_HASH_LAYERS,     140     // uint32
.equ CTX_HC_MULT,           144     // uint32
.equ CTX_HC_SINKHORN,       148     // uint32
.equ CTX_N_CTX_ORIG,        152     // uint32
.equ CTX_BOS_ID,            156     // uint32
.equ CTX_EOS_ID_0,          160     // uint32
.equ CTX_EOS_ID_1,          164     // uint32
.equ CTX_RMS_EPS,           168     // float32
.equ CTX_HC_EPS,            172     // float32
.equ CTX_ROUTED_SCALE,      176     // float32
.equ CTX_SWIGLU_LIMIT,      180     // float32
.equ CTX_MAX_EXP_BYTES,     184     // uint32
.equ CTX_KV_IS_F16,         188     // uint32 (1 = FP16 KV cache, 0 = FP32 KV cache)

// io_uring state
.equ CTX_IO_MODE,           192     // uint32 active mode (URING / MMAP / PREAD)
.equ CTX_URING_FD,          200     // int64
.equ CTX_SQ_RING_PTR,       208     // void*
.equ CTX_SQ_RING_SZ,        216     // uint64
.equ CTX_CQ_RING_PTR,       224     // void*
.equ CTX_CQ_RING_SZ,        232     // uint64
.equ CTX_SQES_PTR,          240     // void*
.equ CTX_SQES_SZ,           248     // uint64
.equ CTX_SQ_HEAD_PTR,       256     // uint32*
.equ CTX_SQ_TAIL_PTR,       264     // uint32*
.equ CTX_SQ_MASK,           272     // uint32
.equ CTX_CQ_HEAD_PTR,       280     // uint32*
.equ CTX_CQ_TAIL_PTR,       288     // uint32*
.equ CTX_CQ_MASK,           296     // uint32
.equ CTX_SQ_ARRAY_PTR,      304     // uint32*
.equ CTX_CQES_BASE_PTR,     312     // void*

// LRU expert cache state
.equ CTX_CACHE_BUDGET_MIB,  320     // uint64
.equ CTX_CACHE_SLOTS,       328     // uint32
.equ CTX_CACHE_SLOT_STRIDE, 332     // uint32 (4096-aligned)
.equ CTX_CACHE_SLAB_PTR,    336     // void*
.equ CTX_CACHE_SLAB_BYTES,  344     // uint64
.equ CTX_CACHE_NODES_PTR,   352     // cnode*
.equ CTX_CACHE_BUCKETS_PTR, 360     // int32*
.equ CTX_CACHE_BUCKET_MASK, 368     // uint32 (n_buckets - 1)
.equ CTX_CACHE_LRU_HEAD,    372     // int32
.equ CTX_CACHE_LRU_TAIL,    376     // int32
.equ CTX_CACHE_HITS,        384     // uint64
.equ CTX_CACHE_MISSES,      392     // uint64
.equ CTX_CACHE_EVICTIONS,   400     // uint64
.equ CTX_CACHE_BYTES_READ,  408     // uint64
.equ CTX_CACHE_PREFETCHES,  416     // uint64

// KV + Compressor + Attention + Activation Workspace
.equ CTX_MAX_SEQ,           424     // uint32
.equ CTX_CUR_POS,           428     // uint32 (next token position 0..max_seq-1)
.equ CTX_KV_BLOB_PTR,       432     // void* contiguous serializable KV+compressor state blob
.equ CTX_KV_BLOB_BYTES,     440     // uint64
.equ CTX_KV_RAW_OFF,        448     // uint64 offset in KV_BLOB: [n_layers, max_seq, head_dim]
.equ CTX_KV_CSA_OFF,        456     // uint64 offset in KV_BLOB: [n_layers, max_csa_blocks, head_dim]
.equ CTX_KV_HCA_OFF,        464     // uint64 offset in KV_BLOB: [n_layers, max_hca_blocks, head_dim]
.equ CTX_KV_LID_OFF,        472     // uint64 offset in KV_BLOB: [n_layers, max_csa_blocks, idx_dim]
.equ CTX_ST_CSA_KV_OFF,     480     // uint64 offset in KV_BLOB: [n_layers, 8, 2*head_dim] (F32)
.equ CTX_ST_CSA_SC_OFF,     488     // uint64 offset in KV_BLOB: [n_layers, 8, 2*head_dim] (F32)
.equ CTX_ST_LID_KV_OFF,     496     // uint64 offset in KV_BLOB: [n_layers, 8, 2*idx_dim]  (F32)
.equ CTX_ST_LID_SC_OFF,     504     // uint64 offset in KV_BLOB: [n_layers, 8, 2*idx_dim]  (F32)
.equ CTX_ST_HCA_KV_OFF,     512     // uint64 offset in KV_BLOB: [n_layers, 128, head_dim] (F32)
.equ CTX_ST_HCA_SC_OFF,     520     // uint64 offset in KV_BLOB: [n_layers, 128, head_dim] (F32)

// Scratch activation buffers
.equ CTX_WORK_PTR,          528     // void* activation scratch arena
.equ CTX_WORK_BYTES,        536     // uint64
.equ CTX_STREAMS_PTR,       544     // float[hc_mult * n_embd]
.equ CTX_CUR_PTR,           552     // float[max(4*n_embd, n_heads*head_dim, vocab_size)]
.equ CTX_SUB_OUT_PTR,       560     // float[n_embd]
.equ CTX_NORM_PTR,          568     // float[4 * n_embd]
.equ CTX_HC_POST_PTR,       576     // float[16]
.equ CTX_HC_COMB_PTR,       584     // float[64]
.equ CTX_HC_SCRATCH_PTR,    592     // float[4*n_embd + 256]
.equ CTX_Q8_0_SCRATCH_PTR,  600     // block_q8_0 scratch
.equ CTX_Q8_K_SCRATCH_PTR,  608     // block_q8_K scratch
.equ CTX_LOGITS_PTR,        616     // float[vocab_size]
.equ CTX_ROPE_MAIN_PTR,     624     // float[rope_dim / 2]
.equ CTX_ROPE_COMP_PTR,     632     // float[rope_dim / 2]
.equ CTX_ATTN_SCRATCH_PTR,  640     // float scratch for Q, QR, KV, LID, scores
.equ CTX_MOE_SCRATCH_PTR,   648     // float scratch for router, gate, up, expert acc

// Route observer & CLI options
.equ CTX_ROUTES_FD,         656     // int64 (-1 if disabled)
.equ CTX_NEXT_TOKEN_HINT,   664     // int32 (-1 if unknown, else next prompt token ID for hash prefetch)
.equ CTX_STOP_ON_EOS,       668     // uint32 (1 = stop on EOS, 0 = ignore EOS)
.equ CTX_CACHE_PINNED_CNT,  672     // uint32 persistently pinned cache slots (capped at 50% of slots)
.equ CTX_CACHE_WARMED_TOT,  680     // uint64 total non-resident bricks loaded via WARM/PIN

// Prompt chunks. CTX_WORK_PTR points at the first stream slot. The current
// CTX_STREAMS_PTR walks these slots while the other activation scratch is shared.
.equ CTX_PREFILL_BATCH,     688     // uint32 configured upper bound (1 = serial)
.equ CTX_CHUNK_LEN,         692     // uint32 positions in this forward call
.equ CTX_PREFILL_STRIDE,    696     // uint64 bytes between aligned stream slots
.equ MAX_PREFILL_BATCH,      64

// SUBPATCH1 v1 (.subp) binary layout & runtime overlay context
.equ SUBP_HDR_SIZEOF,       128
.equ SUBP_VERSION,          1
.equ SUBP_FLAG_BIND_SHA256, 1
.equ SUBP_HDR_MAGIC,        0x00
.equ SUBP_HDR_VERSION,      0x08
.equ SUBP_HDR_ENDIAN,       0x0C
.equ SUBP_HDR_FILE_SIZE,    0x10
.equ SUBP_HDR_N_RECORDS,    0x18
.equ SUBP_HDR_FLAGS,        0x1C
.equ SUBP_HDR_N_LAYERS,     0x20
.equ SUBP_HDR_N_EMBD,       0x24
.equ SUBP_HDR_MOE_INTER,    0x28
.equ SUBP_HDR_N_ROUTED_EXP, 0x2C
.equ SUBP_HDR_STORE_SHA256, 0x30
.equ SUBP_HDR_RECORDS_OFF,  0x50
.equ SUBP_HDR_PAYLOAD_OFF,  0x58
.equ SUBP_HDR_META_OFF,     0x60
.equ SUBP_HDR_META_LEN,     0x68

.equ SUBP_REC_SIZEOF,       64
.equ SUBP_SITE_SHARED_DOWN, 1
.equ SUBP_SITE_ROUTED_DOWN, 2
.equ SUBP_SITE_ROUTER_BIAS, 3
.equ SUBP_REC_SITE,         0x00
.equ SUBP_REC_LAYER,        0x04
.equ SUBP_REC_EXPERT,       0x08
.equ SUBP_REC_RANK,         0x0C
.equ SUBP_REC_D_IN,         0x10
.equ SUBP_REC_D_OUT,        0x14
.equ SUBP_REC_ALPHA,        0x18
.equ SUBP_REC_FLAGS,        0x1C
.equ SUBP_REC_V_OFF,        0x20
.equ SUBP_REC_V_BYTES,      0x28
.equ SUBP_REC_U_OFF,        0x30
.equ SUBP_REC_U_BYTES,      0x38

.equ PRT_SIZEOF,            48
.equ PRT_SITE,              0x00
.equ PRT_LAYER,             0x04
.equ PRT_EXPERT,            0x08
.equ PRT_RANK,              0x0C
.equ PRT_D_IN,              0x10
.equ PRT_D_OUT,             0x14
.equ PRT_ALPHA,             0x18
.equ PRT_FILE_IDX,          0x1C
.equ PRT_V_PTR,             0x20
.equ PRT_U_PTR,             0x28

.equ MAX_PATCH_FILES,       32
.equ MAX_PATCH_RECORDS,     1024

.equ CTX_PATCH_N_FILES,     704     // uint32 active mapped .subp files
.equ CTX_PATCH_N_RECS,      708     // uint32 active patch records
.equ CTX_PATCH_RT_PTR,      712     // void* patch_rt_entry_t[1024]
.equ CTX_PATCH_FILES_PTR,   720     // void* {base, len}[32]
.equ CTX_PATCH_LMASK_PTR,   728     // uint8_t* per-layer site bitmask[128]
.equ CTX_PATCH_APPLIED_CNT, 736     // uint64 total runtime patch applications
