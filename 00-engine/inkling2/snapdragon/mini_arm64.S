// Windows ARM64 / AAPCS64. Leaf functions, only volatile registers.
// x0 = output rows, w1 = physical count, w2:w3 = half-open core, w4 = passes.
.text
.p2align 4
.globl mini_schedule
mini_schedule:
    mov w5, wzr
    mov w6, wzr
    mov w7, w1
.Lvisit:
    mov w8, w5
    cbz w6, .Lwrite
    mov w8, w7
    add w7, w7, #1
.Lwrite:
    stp w5, w8, [x0]
    str w6, [x0, #8]
    add x0, x0, #12
    add w5, w5, #1
    cmp w5, w3
    b.ne .Lcheck
    add w6, w6, #1
    cmp w6, w4
    b.hs .Ltail
    mov w5, w2
    b .Lvisit
.Ltail:
    mov w6, wzr
.Lcheck:
    cmp w5, w1
    b.lo .Lvisit
    ret

// x0 = byte lengths, x1 = signed pair ranks, w2 = symbol count.
// Match mini.S: leftmost non-negative minimum, then compact both arrays.
.p2align 4
.globl mini_merge
mini_merge:
    mov w3, #-1
    subs w2, w2, #1
    b.le .Ldone
    mov w4, wzr
    mov w5, #-1
.Lfind:
    ldr w6, [x1, w4, uxtw #2]
    tbnz w6, #31, .Lskip
    cmp w6, w5
    csel w5, w6, w5, lo
    csel w3, w4, w3, lo
.Lskip:
    add w4, w4, #1
    cmp w4, w2
    b.lo .Lfind
    tbnz w3, #31, .Ldone
    add x0, x0, w3, uxtw #2
    add x1, x1, w3, uxtw #2
    ldp w5, w6, [x0]
    add w5, w5, w6
    str w5, [x0]
    mov w6, #-1
    str w6, [x1]
    sub w2, w2, w3
.Lshift:
    subs w2, w2, #1
    b.eq .Ldone
    ldr w5, [x0, #8]
    ldr w6, [x1, #8]
    str w5, [x0, #4]!
    str w6, [x1, #4]!
    b .Lshift
.Ldone:
    mov w0, w3
    ret
#ifdef __ELF__
.section .note.GNU-stack,"",%progbits
#endif
