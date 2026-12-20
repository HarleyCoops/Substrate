// Freestanding Linux AArch64 syscall wrappers and zero-libc string/number utilities.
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
    // x0 = const char *path -> returns fd or negative errno
    mov     x1, x0
    mov     x0, #AT_FDCWD
    mov     x2, #O_RDONLY
    mov     x3, #0
    mov     x8, #SYS_openat
    svc     #0
    ret

    .global sys_open_odirect
sys_open_odirect:
    // x0 = const char *path -> returns fd or negative errno
    mov     x1, x0
    mov     x0, #AT_FDCWD
    mov     x2, #O_DIRECT
    mov     x3, #0
    mov     x8, #SYS_openat
    svc     #0
    ret

    .global sys_open_trunc_rw
sys_open_trunc_rw:
    // x0 = const char *path -> returns fd or negative errno (mode 0644 = 0x1a4)
    mov     x1, x0
    mov     x0, #AT_FDCWD
    mov     x2, #(O_RDWR | O_CREAT | O_TRUNC)
    mov     x3, #0x1a4
    mov     x8, #SYS_openat
    svc     #0
    ret

    .global sys_open_append_w
sys_open_append_w:
    // x0 = const char *path -> returns fd or negative errno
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
    // x0 = fd -> returns file size in bytes (>= 0) or negative errno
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

    .global sys_write_all
sys_write_all:
    // x0 = fd, x1 = buf, x2 = len -> returns 0 on success or negative errno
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
    csinv   x0, x0, xzr, lt     // if 0 returned, return -1
.Lwr_ret:
    ldp     x21, x30, [sp, #16]
    ldp     x19, x20, [sp], #32
    ret

    .global sys_read_exact
sys_read_exact:
    // x0 = fd, x1 = buf, x2 = len -> returns 0 on exact read, 1 on clean EOF at 0, <0 on error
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
    cmp     x0, #0
    b.lt    .Lrd_ret
    b.eq    .Lrd_eof
    add     x20, x20, x0
    sub     x21, x21, x0
    add     x22, x22, x0
    b       .Lrd_loop
.Lrd_eof:
    cbz     x22, .Lrd_clean_eof
    mov     x0, #-5             // -EIO on short read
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

    .global sys_read_line
sys_read_line:
    // x0 = fd, x1 = buf, x2 = max_len (including NUL) -> returns line len (>=0, NUL-terminated, stripped of \r\n), -1 on EOF
    stp     x19, x20, [sp, #-48]!
    stp     x21, x22, [sp, #16]
    str     x30, [sp, #32]
    mov     x19, x0
    mov     x20, x1
    sub     x21, x2, #1
    mov     x22, #0
.Lrln_loop:
    cmp     x22, x21
    b.hs    .Lrln_done
    mov     x0, x19
    add     x1, x20, x22
    mov     x2, #1
    mov     x8, #SYS_read
    svc     #0
    cmp     x0, #0
    b.lt    .Lrln_err
    b.eq    .Lrln_eof
    ldrb    w3, [x20, x22]
    cmp     w3, #10             // '\n'
    b.eq    .Lrln_done
    cmp     w3, #13             // '\r'
    b.eq    .Lrln_loop
    add     x22, x22, #1
    b       .Lrln_loop
.Lrln_eof:
    cbnz    x22, .Lrln_done
    mov     x0, #-1
    b       .Lrln_ret
.Lrln_err:
    mov     x0, #-1
    b       .Lrln_ret
.Lrln_done:
    strb    wzr, [x20, x22]
    mov     x0, x22
.Lrln_ret:
    ldr     x30, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #48
    ret

    .global sys_pread_all
sys_pread_all:
    // x0 = fd, x1 = buf, x2 = len, x3 = file_off -> returns 0 on success or <0
    stp     x19, x20, [sp, #-48]!
    stp     x21, x22, [sp, #16]
    str     x30, [sp, #32]
    mov     x19, x0
    mov     x20, x1
    mov     x21, x2
    mov     x22, x3
.Lpr_loop:
    cbz     x21, .Lpr_ok
    mov     x0, x19
    mov     x1, x20
    mov     x2, x21
    mov     x3, x22
    mov     x8, #SYS_pread64
    svc     #0
    cmp     x0, #0
    b.le    .Lpr_fail
    add     x20, x20, x0
    sub     x21, x21, x0
    add     x22, x22, x0
    b       .Lpr_loop
.Lpr_ok:
    mov     x0, #0
    b       .Lpr_ret
.Lpr_fail:
    cmp     x0, #0
    csinv   x0, x0, xzr, lt
.Lpr_ret:
    ldr     x30, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #48
    ret

    .global sys_pwrite_all
sys_pwrite_all:
    // x0 = fd, x1 = buf, x2 = len, x3 = file_off -> returns 0 on success or <0
    stp     x19, x20, [sp, #-48]!
    stp     x21, x22, [sp, #16]
    str     x30, [sp, #32]
    mov     x19, x0
    mov     x20, x1
    mov     x21, x2
    mov     x22, x3
.Lpw_loop:
    cbz     x21, .Lpw_ok
    mov     x0, x19
    mov     x1, x20
    mov     x2, x21
    mov     x3, x22
    mov     x8, #SYS_pwrite64
    svc     #0
    cmp     x0, #0
    b.le    .Lpw_fail
    add     x20, x20, x0
    sub     x21, x21, x0
    add     x22, x22, x0
    b       .Lpw_loop
.Lpw_ok:
    mov     x0, #0
    b       .Lpw_ret
.Lpw_fail:
    cmp     x0, #0
    csinv   x0, x0, xzr, lt
.Lpw_ret:
    ldr     x30, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #48
    ret

    .global sys_fsync
sys_fsync:
    mov     x8, #SYS_fsync
    svc     #0
    ret

    .global sys_mmap_anon
sys_mmap_anon:
    // x0 = length -> returns ptr or negative errno
    mov     x1, x0
    mov     x0, #0
    mov     x2, #PROT_RW
    mov     x3, #MAP_ANON_PRIV
    mov     x4, #-1
    mov     x5, #0
    mov     x8, #SYS_mmap
    svc     #0
    ret

    .global sys_mmap_file_ro
sys_mmap_file_ro:
    // x0 = fd, x1 = length, x2 = offset -> returns ptr or negative errno
    mov     x4, x0
    mov     x5, x2
    mov     x0, #0
    mov     x2, #PROT_READ
    mov     x3, #MAP_PRIVATE
    mov     x8, #SYS_mmap
    svc     #0
    ret

    .global sys_mmap_shared_rw
sys_mmap_shared_rw:
    // x0 = fd, x1 = length, x2 = offset -> returns ptr or negative errno (used for io_uring rings)
    mov     x4, x0
    mov     x5, x2
    mov     x0, #0
    mov     x2, #PROT_RW
    mov     x3, #MAP_SHARED
    mov     x8, #SYS_mmap
    svc     #0
    ret

    .global sys_munmap
sys_munmap:
    // x0 = addr, x1 = length
    mov     x8, #SYS_munmap
    svc     #0
    ret

    .global sys_madvise
sys_madvise:
    // x0 = addr, x1 = length, x2 = advice
    mov     x8, #SYS_madvise
    svc     #0
    ret

    .global sys_unlink
sys_unlink:
    // x0 = const char *path
    mov     x1, x0
    mov     x0, #AT_FDCWD
    mov     x2, #0
    mov     x8, #SYS_unlinkat
    svc     #0
    ret

    .global sys_unix_listen
sys_unix_listen:
    // x0 = const char *socket_path -> returns listening socket fd or <0
    stp     x19, x20, [sp, #-144]!
    str     x30, [sp, #16]
    mov     x19, x0

    // unlink stale socket file if present (ignore ENOENT)
    bl      sys_unlink

    mov     x0, #AF_UNIX
    mov     x1, #SOCK_STREAM
    mov     x2, #0
    mov     x8, #SYS_socket
    svc     #0
    cmp     x0, #0
    b.lt    .Lu_ret
    mov     x20, x0             // listen fd

    // zero sockaddr_un at sp+24 (112 bytes)
    add     x0, sp, #24
    mov     x1, #112
    bl      mem_zero

    mov     w1, #AF_UNIX
    strh    w1, [sp, #24]       // sun_family = AF_UNIX
    add     x0, sp, #26         // sun_path
    mov     x1, x19
    mov     x2, #107
.Lu_cpy:
    cbz     x2, .Lu_bind
    ldrb    w3, [x1], #1
    strb    w3, [x0], #1
    cbz     w3, .Lu_bind
    sub     x2, x2, #1
    b       .Lu_cpy

.Lu_bind:
    mov     x0, x20
    add     x1, sp, #24
    mov     x2, #110
    mov     x8, #SYS_bind
    svc     #0
    cmp     x0, #0
    b.lt    .Lu_err

    mov     x0, x20
    mov     x1, #4
    mov     x8, #SYS_listen
    svc     #0
    cmp     x0, #0
    b.lt    .Lu_err

    mov     x0, x20
    b       .Lu_ret
.Lu_err:
    mov     x19, x0
    mov     x0, x20
    bl      sys_close
    mov     x0, x19
.Lu_ret:
    ldr     x30, [sp, #16]
    ldp     x19, x20, [sp], #144
    ret

    .global sys_accept
sys_accept:
    // x0 = listen_fd -> returns client_fd or <0
    mov     x1, #0
    mov     x2, #0
    mov     x8, #SYS_accept
    svc     #0
    ret

    .global sys_io_uring_setup
sys_io_uring_setup:
    // x0 = entries, x1 = struct io_uring_params *
    mov     x8, #SYS_io_uring_setup
    svc     #0
    ret

    .global sys_io_uring_enter
sys_io_uring_enter:
    // x0 = fd, x1 = to_submit, x2 = min_complete, x3 = flags
    mov     x4, #0
    mov     x5, #0
    mov     x8, #SYS_io_uring_enter
    svc     #0
    ret

    .global sys_clock_monotonic_ns
sys_clock_monotonic_ns:
    // returns uint64 monotonic nanoseconds in x0
    sub     sp, sp, #16
    mov     x0, #CLOCK_MONOTONIC
    mov     x1, sp
    mov     x8, #SYS_clock_gettime
    svc     #0
    ldp     x1, x2, [sp], #16
    movz    x3, #0xca00
    movk    x3, #0x3b9a, lsl #16    // 1,000,000,000
    madd    x0, x1, x3, x2
    ret

// ============================================================================
// Zero-libc memory and string/integer helpers
// ============================================================================

    .global mem_zero
mem_zero:
    // x0 = dst, x1 = len
    cbz     x1, .Lmz_done
    mov     x2, x0
.Lmz_16:
    cmp     x1, #16
    b.lo    .Lmz_1
    stp     xzr, xzr, [x2], #16
    sub     x1, x1, #16
    b       .Lmz_16
.Lmz_1:
    cbz     x1, .Lmz_done
    strb    wzr, [x2], #1
    sub     x1, x1, #1
    b       .Lmz_1
.Lmz_done:
    ret

    .global mem_copy
mem_copy:
    // x0 = dst, x1 = src, x2 = len
    cbz     x2, .Lmc_done
    mov     x3, x0
.Lmc_16:
    cmp     x2, #16
    b.lo    .Lmc_1
    ldp     x4, x5, [x1], #16
    stp     x4, x5, [x3], #16
    sub     x2, x2, #16
    b       .Lmc_16
.Lmc_1:
    cbz     x2, .Lmc_done
    ldrb    w4, [x1], #1
    strb    w4, [x3], #1
    sub     x2, x2, #1
    b       .Lmc_1
.Lmc_done:
    ret

    .global str_len
str_len:
    // x0 = const char *s -> x0 = len
    mov     x1, x0
.Lsl_lp:
    ldrb    w2, [x1]
    cbz     w2, .Lsl_done
    add     x1, x1, #1
    b       .Lsl_lp
.Lsl_done:
    sub     x0, x1, x0
    ret

    .global str_eq
str_eq:
    // x0 = a, x1 = b -> x0 = 1 if equal else 0
.Lse_lp:
    ldrb    w2, [x0], #1
    ldrb    w3, [x1], #1
    cmp     w2, w3
    b.ne    .Lse_no
    cbnz    w2, .Lse_lp
    mov     x0, #1
    ret
.Lse_no:
    mov     x0, #0
    ret

    .global str_starts_with
str_starts_with:
    // x0 = str, x1 = prefix -> x0 = 1 if str starts with prefix else 0
.Lsw_lp:
    ldrb    w3, [x1], #1
    cbz     w3, .Lsw_yes
    ldrb    w2, [x0], #1
    cmp     w2, w3
    b.eq    .Lsw_lp
    mov     x0, #0
    ret
.Lsw_yes:
    mov     x0, #1
    ret

    .global u64_to_dec
u64_to_dec:
    // x0 = uint64 val, x1 = char *dst -> returns byte length written (no NUL added)
    mov     x2, #10
    sub     sp, sp, #32
    mov     x3, #0              // count
    cbnz    x0, .Lud_lp
    mov     w4, #48             // '0'
    strb    w4, [x1]
    add     sp, sp, #32
    mov     x0, #1
    ret
.Lud_lp:
    cbz     x0, .Lud_rev
    udiv    x4, x0, x2
    msub    x5, x4, x2, x0
    add     w5, w5, #48
    strb    w5, [sp, x3]
    add     x3, x3, #1
    mov     x0, x4
    b       .Lud_lp
.Lud_rev:
    mov     x0, x3              // return length
.Lud_cp:
    sub     x3, x3, #1
    ldrb    w4, [sp, x3]
    strb    w4, [x1], #1
    cbnz    x3, .Lud_cp
    add     sp, sp, #32
    ret

    .global i64_to_dec
i64_to_dec:
    // x0 = int64 val, x1 = char *dst -> returns byte length written
    cmp     x0, #0
    b.ge    u64_to_dec
    stp     x19, x30, [sp, #-16]!
    mov     w2, #45             // '-'
    strb    w2, [x1], #1
    neg     x0, x0
    bl      u64_to_dec
    add     x0, x0, #1
    ldp     x19, x30, [sp], #16
    ret

    .global parse_u64
parse_u64:
    // x0 = const char *s -> x0 = val, x1 = ptr to first non-digit
    mov     x1, x0
    mov     x0, #0
    mov     x2, #10
.Lpu_lp:
    ldrb    w3, [x1]
    sub     w4, w3, #48
    cmp     w4, #9
    b.hi    .Lpu_done
    madd    x0, x0, x2, x4
    add     x1, x1, #1
    b       .Lpu_lp
.Lpu_done:
    ret

    .global parse_i32_csv
parse_i32_csv:
    // x0 = const char *s (comma or space separated), x1 = int32 *out, x2 = max_count -> returns count
    mov     x3, x0              // cursor
    mov     x4, #0              // count
    mov     x5, #10
.Lcsv_skip:
    ldrb    w6, [x3]
    cbz     w6, .Lcsv_done
    cmp     w6, #44             // ','
    b.eq    .Lcsv_adv
    cmp     w6, #32             // ' '
    b.eq    .Lcsv_adv
    cmp     w6, #9              // '\t'
    b.eq    .Lcsv_adv
    b       .Lcsv_num
.Lcsv_adv:
    add     x3, x3, #1
    b       .Lcsv_skip
.Lcsv_num:
    cmp     x4, x2
    b.hs    .Lcsv_done
    mov     w7, #0              // neg flag
    cmp     w6, #45             // '-'
    b.ne    .Lcsv_digits_init
    mov     w7, #1
    add     x3, x3, #1
.Lcsv_digits_init:
    mov     x8, #0
    mov     w9, #0              // got digit
.Lcsv_digits:
    ldrb    w6, [x3]
    sub     w10, w6, #48
    cmp     w10, #9
    b.hi    .Lcsv_emit
    madd    x8, x8, x5, x10
    mov     w9, #1
    add     x3, x3, #1
    b       .Lcsv_digits
.Lcsv_emit:
    cbz     w9, .Lcsv_done
    cmp     w7, #0
    cneg    w8, w8, ne
    str     w8, [x1, x4, lsl #2]
    add     x4, x4, #1
    b       .Lcsv_skip
.Lcsv_done:
    mov     x0, x4
    ret
