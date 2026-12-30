// Link-only interposer for Phase 08's shared down projection patch site.
// One private socket, fd 198. No patch loaded => no call. Only use through link.py.
.include "constants.inc"
.text
.global __wrap_patch_apply_shared_down
__wrap_patch_apply_shared_down:
    ldr w9, [x0, #CTX_N_LAYERS]
    sub w9, w9, #1
    cmp w9, w1
    b.ne .Lbad
    ldr w9, [x0, #CTX_MOE_INTER]
    ldr w10, [x0, #CTX_N_SHARED_EXP]
    umull x9, w9, w10
    cbz x9, .Lbad
    cmp x9, #2048
    b.hi .Lbad
    stp x0, x1, [sp, #-48]!
    stp x2, x3, [sp, #16]
    str x30, [sp, #32]
    mov x0, #198
    mov x1, x3
    lsl x2, x9, #2
    bl sys_write_all
    cbnz x0, .Lbad
    mov x0, #198
    add x1, sp, #40
    mov x2, #1
    bl sys_read_exact
    cbnz x0, .Lbad
    ldrb w9, [sp, #40]
    ldr x30, [sp, #32]
    ldp x2, x3, [sp, #16]
    ldp x0, x1, [sp], #48
    cbz w9, .Lbypass
    cmp w9, #1
    b.eq __real_patch_apply_shared_down
.Lbad:
    mov x0, #91
    b sys_exit
.Lbypass:
    ret
.section .note.GNU-stack,"",%progbits
