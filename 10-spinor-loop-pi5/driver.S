// No libc in either mode. Use Phase 2 EL1 boot, PL011 and PSCI in the guest.
.bss
.balign 64
.Llogits: .skip 64*256*8
.Lresult: .skip 16
.text
.ifdef GUEST
.global kernel_main,worker_main
worker_main:
    mov x0,#1
    b poweroff
kernel_main:
    mrs x1,CurrentEL
    lsr x1,x1,#2
.else
.global _start
_start:
    mov x1,#0
.endif
    bl write_u64
    mrs x1,cntfrq_el0
    bl write_u64
    adr x1,.Lnl
    bl write_cstr
    mov x19,#0                  // schedule round
.Lround:
    adr x0,.Ldepths
    ldrb w20,[x0,x19]
    mov x21,#0
.Larm:
    add x22,x19,x21
    mov x0,#3
    udiv x1,x22,x0
    msub x22,x1,x0,x22         // (arm + round) % 3
    mov x23,#0                  // sample
    mov x24,#0                  // elapsed ticks
    mov x25,#0                  // correct bytes
    fmov d8,xzr                 // total bits
    ldr x26,=payload
    ldr x0,=471808
    add x26,x26,x0              // first 65-byte window
.Lsample:
    ldr x1,=payload
    ldr x0,=155904
    madd x0,x22,x0,x1
    ldr x2,=467712
    add x1,x1,x2                // rope
    mov x2,x26
    mov w3,w22
    mov w4,w20
    ldr x5,=.Llogits
    isb
    mrs x27,cntvct_el0
    isb
    bl forward
    isb
    mrs x0,cntvct_el0
    sub x0,x0,x27
    add x24,x24,x0
    ldr x0,=.Llogits
    add x1,x26,#1
    ldr x2,=.Lresult
    bl score
    ldr x2,=.Lresult
    ldr d0,[x2]
    ldr x0,[x2,#8]
    fadd d8,d8,d0
    add x25,x25,x0
    add x26,x26,#65
    add x23,x23,#1
    cmp x23,#128
    b.lo .Lsample
    mov x1,x19
    bl write_u64
    mov x1,x22
    bl write_u64
    mov x1,x20
    bl write_u64
    mov x1,x24
    bl write_u64
    mov x1,x25
    bl write_u64
    fmov x1,d8
    bl write_u64
    adr x1,.Lnl
    bl write_cstr
    add x21,x21,#1
    cmp x21,#3
    b.lo .Larm
    add x19,x19,#1
    cmp x19,#6
    b.lo .Lround
.ifdef GUEST
    mov x0,#0
    b poweroff
.else
    adr x1,.Ldone
    bl write_cstr
    mov x0,#0
    mov x8,#93
    svc #0
.endif
.Lnl: .asciz "\n"
.Ldone: .asciz "DONE\n"
.Ldepths: .byte 1,3,3,3,6,12
.Lhex: .ascii "0123456789abcdef"
.balign 4
// x1 = unsigned number. Emit fixed-width hex incl. loss as raw IEEE bits.
.global write_u64,write_cstr
write_u64:
    sub sp,sp,#32
    mov x0,x1
    mov x1,sp
    adr x2,.Lhex
    mov x3,#16
1:  and x4,x0,#15
    ldrb w4,[x2,x4]
    lsr x0,x0,#4
    sub x3,x3,#1
    strb w4,[x1,x3]
    cbnz x3,1b
    mov w4,#32
    strb w4,[x1,#16]
    mov x2,#17
    str x30,[sp,#24]
    bl .Lprint
    ldr x30,[sp,#24]
    add sp,sp,#32
    ret
write_cstr:
    mov x2,#0
1:  ldrb w3,[x1,x2]
    cbz w3,.Lprint
    add x2,x2,#1
    b 1b
.Lprint:
.ifdef GUEST
    mov x3,#0x09000000
1:  ldr w4,[x3,#24]
    tbnz w4,#5,1b
    ldrb w4,[x1],#1
    str w4,[x3]
    subs x2,x2,#1
    b.ne 1b
.else
    mov x8,#64
1:  mov x0,#1
    svc #0
    cmn x0,#4                   // EINTR
    b.eq 1b
    cmp x0,#0
    b.le 2f
    add x1,x1,x0
    subs x2,x2,x0
    b.ne 1b
    ret
2:  mov x8,#93
    mov x0,#1
    svc #0
.endif
    ret
.section .note.GNU-stack,"",%progbits
