// Linux io_uring O_DIRECT expert-extent reader with automatic runtime fallback to
// mmap + madvise(MADV_WILLNEED / MADV_DONTNEED) or pread64.

.include "constants.inc"

    .text

// ============================================================================
// int64_t uring_init(void *ctx x0, uint32_t requested_mode w1)
// requested_mode: IO_MODE_AUTO (0), IO_MODE_URING (1), IO_MODE_MMAP (2), IO_MODE_PREAD (3)
// ============================================================================
    .global uring_init
uring_init:
    stp     x19, x20, [sp, #-160]!
    stp     x21, x30, [sp, #16]
    // [sp, #32..151] = struct io_uring_params (120 bytes)

    mov     x19, x0                 // ctx
    mov     w20, w1                 // requested_mode

    cmp     w20, #IO_MODE_PREAD
    b.eq    .Lui_set_pread
    cmp     w20, #IO_MODE_MMAP
    b.eq    .Lui_setup_mmap

    // Try io_uring_setup(URING_ENTRIES, &params)
    add     x0, sp, #32
    mov     x1, #URING_PARAMS_SIZEOF
    bl      mem_zero

    mov     x0, #URING_ENTRIES
    add     x1, sp, #32
    bl      sys_io_uring_setup
    cmp     x0, #0
    b.lt    .Lui_uring_failed
    mov     x21, x0                 // uring_fd
    str     x21, [x19, #CTX_URING_FD]

    // Compute SQ ring mmap size = sq_off.array + sq_entries * 4
    ldr     w2, [sp, #(32 + URING_P_SQ_ENTRIES)]
    ldr     w3, [sp, #(32 + URING_P_SQ_OFF + SQOFF_ARRAY)]
    add     x4, x3, x2, lsl #2
    str     x4, [x19, #CTX_SQ_RING_SZ]

    mov     x0, x21
    mov     x1, x4
    mov     x2, #IORING_OFF_SQ_RING
    bl      sys_mmap_shared_rw
    cmn     x0, #4095
    b.hi    .Lui_close_uring_fallback
    str     x0, [x19, #CTX_SQ_RING_PTR]

    ldr     w3, [sp, #(32 + URING_P_SQ_OFF + SQOFF_HEAD)]
    add     x4, x0, x3
    str     x4, [x19, #CTX_SQ_HEAD_PTR]
    ldr     w3, [sp, #(32 + URING_P_SQ_OFF + SQOFF_TAIL)]
    add     x4, x0, x3
    str     x4, [x19, #CTX_SQ_TAIL_PTR]
    ldr     w3, [sp, #(32 + URING_P_SQ_OFF + SQOFF_RING_MASK)]
    ldr     w4, [x0, x3]
    str     w4, [x19, #CTX_SQ_MASK]
    ldr     w3, [sp, #(32 + URING_P_SQ_OFF + SQOFF_ARRAY)]
    add     x4, x0, x3
    str     x4, [x19, #CTX_SQ_ARRAY_PTR]

    // Compute CQ ring mmap size = cq_off.cqes + cq_entries * 16
    ldr     w2, [sp, #(32 + URING_P_CQ_ENTRIES)]
    ldr     w3, [sp, #(32 + URING_P_CQ_OFF + CQOFF_CQES)]
    add     x4, x3, x2, lsl #4
    str     x4, [x19, #CTX_CQ_RING_SZ]

    mov     x0, x21
    mov     x1, x4
    mov     x2, #IORING_OFF_CQ_RING
    bl      sys_mmap_shared_rw
    cmn     x0, #4095
    b.hi    .Lui_close_uring_fallback
    str     x0, [x19, #CTX_CQ_RING_PTR]

    ldr     w3, [sp, #(32 + URING_P_CQ_OFF + CQOFF_HEAD)]
    add     x4, x0, x3
    str     x4, [x19, #CTX_CQ_HEAD_PTR]
    ldr     w3, [sp, #(32 + URING_P_CQ_OFF + CQOFF_TAIL)]
    add     x4, x0, x3
    str     x4, [x19, #CTX_CQ_TAIL_PTR]
    ldr     w3, [sp, #(32 + URING_P_CQ_OFF + CQOFF_RING_MASK)]
    ldr     w4, [x0, x3]
    str     w4, [x19, #CTX_CQ_MASK]
    ldr     w3, [sp, #(32 + URING_P_CQ_OFF + CQOFF_CQES)]
    add     x4, x0, x3
    str     x4, [x19, #CTX_CQES_BASE_PTR]

    // Map SQEs array = sq_entries * 64
    ldr     w2, [sp, #(32 + URING_P_SQ_ENTRIES)]
    uxtw    x4, w2
    lsl     x4, x4, #6
    str     x4, [x19, #CTX_SQES_SZ]

    mov     x0, x21
    mov     x1, x4
    mov     x2, #IORING_OFF_SQES
    bl      sys_mmap_shared_rw
    cmn     x0, #4095
    b.hi    .Lui_close_uring_fallback
    str     x0, [x19, #CTX_SQES_PTR]

    mov     w0, #IO_MODE_URING
    str     w0, [x19, #CTX_IO_MODE]
    mov     x0, #0
    b       .Lui_ret

.Lui_close_uring_fallback:
    mov     x0, x21
    bl      sys_close
    mov     x0, #-1
    str     x0, [x19, #CTX_URING_FD]

.Lui_uring_failed:
    cmp     w20, #IO_MODE_URING
    b.ne    .Lui_setup_mmap
    // Explicit --io-mode uring requested on host without io_uring
    mov     x0, #-38                // -ENOSYS
    b       .Lui_ret

.Lui_setup_mmap:
    ldr     x0, [x19, #CTX_STORE_FD_RO]
    ldr     x1, [x19, #CTX_STORE_FILE_SIZE]
    mov     x2, #0
    bl      sys_mmap_file_ro
    cmn     x0, #4095
    b.hi    .Lui_mmap_failed
    str     x0, [x19, #CTX_FULL_MMAP_BASE]
    mov     w0, #IO_MODE_MMAP
    str     w0, [x19, #CTX_IO_MODE]
    mov     x0, #0
    b       .Lui_ret

.Lui_mmap_failed:
    cmp     w20, #IO_MODE_MMAP
    b.ne    .Lui_set_pread
    mov     x0, #-12
    b       .Lui_ret

.Lui_set_pread:
    mov     w0, #IO_MODE_PREAD
    str     w0, [x19, #CTX_IO_MODE]
    mov     x0, #0

.Lui_ret:
    ldp     x21, x30, [sp, #16]
    ldp     x19, x20, [sp], #160
    ret

// ============================================================================
// int64_t uring_read_batch(void *ctx x0, const void *reqs x1, uint32_t count w2)
// reqs is an array of 24-byte entries:
//   +0:  uint64 file_offset (4096-aligned)
//   +8:  void  *dst_buf     (4096-aligned)
//   +16: uint64 length      (4096-aligned)
// ============================================================================
    .global uring_read_batch
uring_read_batch:
    cbz     w2, .Lurb_zero
    stp     x19, x20, [sp, #-64]!
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    stp     x25, x30, [sp, #48]

    mov     x19, x0                 // ctx
    mov     x20, x1                 // reqs
    mov     w21, w2                 // count

    ldr     w3, [x19, #CTX_IO_MODE]
    cmp     w3, #IO_MODE_URING
    b.eq    .Lurb_uring
    cmp     w3, #IO_MODE_MMAP
    b.eq    .Lurb_mmap
    b       .Lurb_pread

.Lurb_uring:
    // Choose O_DIRECT fd if open, else buffered RO fd
    ldr     x22, [x19, #CTX_STORE_FD_DIRECT]
    cmp     x22, #0
    b.ge    .Lurb_have_fd
    ldr     x22, [x19, #CTX_STORE_FD_RO]
.Lurb_have_fd:
    ldr     x4, [x19, #CTX_SQ_TAIL_PTR]
    ldr     w23, [x4]               // sq_tail
    ldr     w24, [x19, #CTX_SQ_MASK]
    ldr     x5, [x19, #CTX_SQ_ARRAY_PTR]
    ldr     x6, [x19, #CTX_SQES_PTR]

    mov     w25, #0                 // i = 0..count-1
.Lurb_fill_sqe:
    cmp     w25, w21
    b.hs    .Lurb_submit
    add     w7, w23, w25
    and     w7, w7, w24             // ring slot
    str     w7, [x5, w7, uxtw #2]   // sq_array[slot] = slot

    uxtw    x8, w7
    add     x8, x6, x8, lsl #6      // &sqes[slot] (64 B)
    stp     xzr, xzr, [x8, #0]
    stp     xzr, xzr, [x8, #16]
    stp     xzr, xzr, [x8, #32]
    stp     xzr, xzr, [x8, #48]

    // req_ptr = reqs + i * 24
    mov     x9, #24
    umaddl  x9, w25, w9, x20
    ldr     x10, [x9, #0]           // file_offset
    ldr     x11, [x9, #8]           // dst_buf
    ldr     x12, [x9, #16]          // length

    mov     w13, #IORING_OP_READ
    strb    w13, [x8, #SQE_OPCODE]
    str     w22, [x8, #SQE_FD]
    str     x10, [x8, #SQE_OFF]
    str     x11, [x8, #SQE_ADDR]
    str     w12, [x8, #SQE_LEN]
    uxtw    x13, w25
    str     x13, [x8, #SQE_USER_DATA]

    add     w25, w25, #1
    b       .Lurb_fill_sqe

.Lurb_submit:
    add     w23, w23, w21
    ldr     x4, [x19, #CTX_SQ_TAIL_PTR]
    stlr    w23, [x4]               // release barrier publishing SQEs

    ldr     x0, [x19, #CTX_URING_FD]
    mov     w1, w21
    mov     w2, w21
    mov     x3, #IORING_ENTER_GETEVENTS
    bl      sys_io_uring_enter
    cmp     x0, #0
    b.lt    .Lurb_pread             // fallback cleanly if enter rejected

    // Reap count CQEs; if any CQE reports short/negative res (e.g. O_DIRECT rejected by fs),
    // disable O_DIRECT fd and complete via pread64 so zero reads are lost.
    ldr     x4, [x19, #CTX_CQ_HEAD_PTR]
    ldr     w23, [x4]               // cq_head
    ldr     w24, [x19, #CTX_CQ_MASK]
    ldr     x5, [x19, #CTX_CQES_BASE_PTR]
    mov     w25, #0                 // fallback_needed = 0
    mov     w6, #0                  // reaped = 0

.Lurb_reap:
    cmp     w6, w21
    b.hs    .Lurb_reap_done
    ldr     x7, [x19, #CTX_CQ_TAIL_PTR]
    ldar    w8, [x7]                // acquire CQ tail
    cmp     w23, w8
    b.eq    .Lurb_wait_more

    and     w9, w23, w24
    add     x10, x5, w9, uxtw #4    // &cqes[slot] (16 B)
    ldr     x11, [x10, #CQE_USER_DATA]
    ldrsw   x12, [x10, #CQE_RES]

    mov     x13, #24
    madd    x13, x11, x13, x20
    ldr     x14, [x13, #16]         // expected length
    cmp     x12, x14
    cset    w15, ne
    orr     w25, w25, w15

    add     w23, w23, #1
    add     w6, w6, #1
    b       .Lurb_reap

.Lurb_wait_more:
    ldr     x0, [x19, #CTX_URING_FD]
    mov     x1, #0
    mov     x2, #1
    mov     x3, #IORING_ENTER_GETEVENTS
    bl      sys_io_uring_enter
    cmp     x0, #0
    b.lt    .Lurb_pread
    b       .Lurb_reap

.Lurb_reap_done:
    ldr     x4, [x19, #CTX_CQ_HEAD_PTR]
    stlr    w23, [x4]
    cbnz    w25, .Lurb_disable_odirect_and_pread
    mov     x0, #0
    b       .Lurb_ret

.Lurb_disable_odirect_and_pread:
    ldr     x0, [x19, #CTX_STORE_FD_DIRECT]
    cmp     x0, #0
    b.lt    .Lurb_pread
    bl      sys_close
    mov     x0, #-1
    str     x0, [x19, #CTX_STORE_FD_DIRECT]
    b       .Lurb_pread

// Fallback 1: mmap + madvise(MADV_WILLNEED) -> copy to LRU slab -> madvise(MADV_DONTNEED)
.Lurb_mmap:
    ldr     x22, [x19, #CTX_FULL_MMAP_BASE]
    mov     w23, #0
.Lurb_mm_lp:
    cmp     w23, w21
    b.hs    .Lurb_ok
    mov     x9, #24
    umaddl  x9, w23, w9, x20
    ldr     x10, [x9, #0]           // file_offset
    ldr     x24, [x9, #8]           // dst_buf
    ldr     x25, [x9, #16]          // length

    add     x0, x22, x10
    mov     x1, x25
    mov     x2, #MADV_WILLNEED
    bl      sys_madvise

    mov     x9, #24
    umaddl  x9, w23, w9, x20
    ldr     x10, [x9, #0]
    mov     x0, x24
    add     x1, x22, x10
    mov     x2, x25
    bl      mem_copy

    mov     x9, #24
    umaddl  x9, w23, w9, x20
    ldr     x10, [x9, #0]
    add     x0, x22, x10
    mov     x1, x25
    mov     x2, #MADV_DONTNEED
    bl      sys_madvise

    add     w23, w23, #1
    b       .Lurb_mm_lp

// Fallback 2: pread64 into LRU slab
.Lurb_pread:
    ldr     x22, [x19, #CTX_STORE_FD_RO]
    mov     w23, #0
.Lurb_pr_lp:
    cmp     w23, w21
    b.hs    .Lurb_ok
    mov     x9, #24
    umaddl  x9, w23, w9, x20
    ldr     x3, [x9, #0]            // file_offset
    ldr     x1, [x9, #8]            // dst_buf
    ldr     x2, [x9, #16]           // length
    mov     x0, x22
    bl      sys_pread_all
    cmp     x0, #0
    b.lt    .Lurb_ret
    add     w23, w23, #1
    b       .Lurb_pr_lp

.Lurb_ok:
    mov     x0, #0
.Lurb_ret:
    ldp     x25, x30, [sp, #48]
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #64
    ret
.Lurb_zero:
    mov     x0, #0
    ret
