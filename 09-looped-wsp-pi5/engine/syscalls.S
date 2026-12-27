// Freestanding Linux AArch64 syscall wrappers and zero-libc string/number utilities.
// Copied and adapted from Substrate 08-intellect4-pi5/engine/syscalls.S.
// Strictly ARMv8.2-A compliant, zero libc dependencies.

.include "constants.inc"

    .text

    .global sys_exit
sys_exit:
    mov     x8, #SYS_exit
    svc     #0
    brk     #1

    .global sys_open_ro
sys_open_ro:
    // x0 = const char *path -> fd or negative errno
    mov     x1, x0
    mov     x0, #AT_FDCWD
    mov     x2, #O_RDONLY
    mov     x3, #0
    mov     x8, #SYS_openat
    svc     #0
    ret

    .global sys_open_trunc_w
sys_open_trunc_w:
    // x0 = const char *path -> fd or negative errno (mode 0644)
    mov     x1, x0
    mov     x0, #AT_FDCWD
    mov     x2, #(O_WRONLY | O_CREAT | O_TRUNC)
    mov     x3, #0x1a4
    mov     x8, #SYS_openat
    svc     #0
    ret

    .global sys_close
sys_close:
    mov     x8, #SYS_close
    svc     #0
    ret

    .global sys_fstat_size
sys_fstat_size:
    // x0 = fd -> file size in bytes or negative errno
    sub     sp, sp, #STAT_SIZEOF
    mov     x1, sp
    mov     x8, #SYS_fstat
    svc     #0
    cmp     x0, #0
    b.lt    .Lfstat_err
    ldr     x0, [sp, #STAT_ST_SIZE]
.Lfstat_err:
    add     sp, sp, #STAT_SIZEOF
    ret

    .global sys_mmap_ro
sys_mmap_ro:
    // x0 = fd, x1 = length -> mapped pointer or negative errno
    mov     x4, x0                  // fd
    mov     x0, #0                  // addr = NULL
    // x1 = length
    mov     x2, #PROT_READ
    mov     x3, #MAP_PRIVATE
    mov     x5, #0                  // offset = 0
    mov     x8, #SYS_mmap
    svc     #0
    ret

    .global sys_mmap_anon
sys_mmap_anon:
    // x0 = length -> mapped pointer or negative errno
    mov     x1, x0
    mov     x0, #0
    mov     x2, #PROT_RW
    mov     x3, #MAP_ANON_PRIV
    mov     x4, #-1
    mov     x5, #0
    mov     x8, #SYS_mmap
    svc     #0
    ret

    .global sys_munmap
sys_munmap:
    // x0 = addr, x1 = length
    mov     x8, #SYS_munmap
    svc     #0
    ret

    .global sys_write_all
sys_write_all:
    // x0 = fd, x1 = buf, x2 = len -> 0 on success or negative errno
    stp     x19, x20, [sp, #-32]!
    stp     x21, x30, [sp, #16]
    mov     x19, x0
    mov     x20, x1
    mov     x21, x2
.Lwr_loop:
    cbz     x21, .Lwr_ok
    mov     x0, x19
    mov     x1, x20
    mov     x2, x21
    mov     x8, #SYS_write
    svc     #0
    cmn     x0, #4                  // -EINTR
    b.eq    .Lwr_loop
    cmp     x0, #0
    b.le    .Lwr_fail
    add     x20, x20, x0
    sub     x21, x21, x0
    b       .Lwr_loop
.Lwr_ok:
    mov     x0, #0
    b       .Lwr_ret
.Lwr_fail:
    cmp     x0, #0
    csinv   x0, x0, xzr, lt
.Lwr_ret:
    ldp     x21, x30, [sp, #16]
    ldp     x19, x20, [sp], #32
    ret

    .global sys_read_exact
sys_read_exact:
    // x0 = fd, x1 = buf, x2 = len -> 0 ok, 1 clean EOF at 0 bytes, <0 error
    stp     x19, x20, [sp, #-48]!
    stp     x21, x22, [sp, #16]
    str     x30, [sp, #32]
    mov     x19, x0
    mov     x20, x1
    mov     x21, x2
    mov     x22, #0
.Lrd_loop:
    cbz     x21, .Lrd_ok
    mov     x0, x19
    mov     x1, x20
    mov     x2, x21
    mov     x8, #SYS_read
    svc     #0
    cmn     x0, #4                  // -EINTR
    b.eq    .Lrd_loop
    cmp     x0, #0
    b.lt    .Lrd_ret
    b.eq    .Lrd_eof
    add     x20, x20, x0
    sub     x21, x21, x0
    add     x22, x22, x0
    b       .Lrd_loop
.Lrd_eof:
    cbz     x22, .Lrd_clean_eof
    mov     x0, #-5                 // -EIO
    b       .Lrd_ret
.Lrd_clean_eof:
    mov     x0, #1
    b       .Lrd_ret
.Lrd_ok:
    mov     x0, #0
.Lrd_ret:
    ldr     x30, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #48
    ret

    .global sys_clock_ns
sys_clock_ns:
    // -> monotonic nanoseconds in x0
    sub     sp, sp, #16
    mov     x0, #CLOCK_MONOTONIC
    mov     x1, sp
    mov     x8, #SYS_clock_gettime
    svc     #0
    ldp     x0, x1, [sp]            // tv_sec, tv_nsec
    add     sp, sp, #16
    movz    x2, #0xca00
    movk    x2, #0x3b9a, lsl #16    // 1_000_000_000
    madd    x0, x0, x2, x1
    ret

    .global str_len
str_len:
    // x0 = const char *s -> length in x0
    mov     x1, x0
.Lsl_lp:
    ldrb    w2, [x1], #1
    cbnz    w2, .Lsl_lp
    sub     x0, x1, x0
    sub     x0, x0, #1
    ret

    .global str_eq
str_eq:
    // x0 = a, x1 = b -> 1 if equal, 0 otherwise
.Lseq_lp:
    ldrb    w2, [x0], #1
    ldrb    w3, [x1], #1
    cmp     w2, w3
    b.ne    .Lseq_no
    cbnz    w2, .Lseq_lp
    mov     x0, #1
    ret
.Lseq_no:
    mov     x0, #0
    ret

    .global write_cstr
write_cstr:
    // x0 = fd, x1 = const char *s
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

    .global parse_u64
parse_u64:
    // x0 = const char *s -> x0 = value, x1 = 0 ok / -1 err
    mov     x2, #0
    mov     x3, #0                  // digit count
    mov     x4, #10
.Lpu_lp:
    ldrb    w5, [x0], #1
    cbz     w5, .Lpu_done
    sub     w5, w5, #'0'
    cmp     w5, #9
    b.hi    .Lpu_err
    mul     x2, x2, x4
    add     x2, x2, w5, uxtw
    add     x3, x3, #1
    b       .Lpu_lp
.Lpu_done:
    cbz     x3, .Lpu_err
    mov     x0, x2
    mov     x1, #0
    ret
.Lpu_err:
    mov     x0, #0
    mov     x1, #-1
    ret

    .global fmt_u64
fmt_u64:
    // x0 = char *buf (at least 24 B), x1 = uint64_t val -> x0 = len written (no NUL)
    sub     sp, sp, #32
    mov     x2, sp
    mov     x3, #0                  // count
    mov     x4, #10
    cbnz    x1, .Lfu_div
    mov     w5, #'0'
    strb    w5, [x0]
    add     sp, sp, #32
    mov     x0, #1
    ret
.Lfu_div:
    cbz     x1, .Lfu_rev
    udiv    x5, x1, x4
    msub    x6, x5, x4, x1
    add     w6, w6, #'0'
    strb    w6, [x2, x3]
    add     x3, x3, #1
    mov     x1, x5
    b       .Lfu_div
.Lfu_rev:
    mov     x5, x3
    mov     x6, #0
.Lfu_cp:
    sub     x5, x5, #1
    ldrb    w7, [x2, x5]
    strb    w7, [x0, x6]
    add     x6, x6, #1
    cmp     x6, x3
    b.lo    .Lfu_cp
    mov     x0, x3
    add     sp, sp, #32
    ret

    .global write_u64_dec
write_u64_dec:
    // x0 = fd, x1 = uint64_t val
    stp     x19, x30, [sp, #-48]!
    mov     x19, x0
    add     x0, sp, #16
    bl      fmt_u64
    mov     x2, x0
    mov     x0, x19
    add     x1, sp, #16
    bl      sys_write_all
    ldp     x19, x30, [sp], #48
    ret
