// Three weight-tied causal byte predictors. D=24, H=3, T=64, vocab=256.
// Single-core, private static scratch. Only called on the fixed trusted layout
// from train.py. All three arms use the same attention and projection kernels.
.macro ptr reg, label
    adrp \reg, \label
    add \reg, \reg, :lo12:\label
.endm
.macro weight off
    add x0, x19, #(\off / 4096), lsl #12
    add x0, x0, #(\off % 4096)
.endm
.bss
.balign 64
.Lstate:  .skip 64*24*8
.Lqkv:    .skip 64*72*8
.Lscores: .skip 64*8
.Lctx:    .skip 24*8
.Lfield:  .skip 24*8
.Lhidden: .skip 136*8
.text
// matvec(matrix, input, output, rows, cols). All widths multiples of four.
.Lmv:
1:  movi v0.2d, #0
    movi v1.2d, #0
    mov x5, x1
    mov x6, x4
2:  ldp q2,q3,[x0], #32
    ldp q4,q5,[x5], #32
    fmla v0.2d,v2.2d,v4.2d
    fmla v1.2d,v3.2d,v5.2d
    subs x6,x6,#4
    b.ne 2b
    fadd v0.2d,v0.2d,v1.2d
    faddp d0,v0.2d
    str d0,[x2],#8
    subs x3,x3,#1
    b.ne 1b
    ret

// Post-RMSNorm control, expressed in unit coordinates s=x/sqrt(D).
.Lupdate:
    cmp w22,#2
    b.eq spin_step
    mov x2,#0
    fmov d0,#0.5
    movi v1.2d,#0
1:  ldr q2,[x0,x2]
    ldr q3,[x1,x2]
    fmla v2.2d,v3.2d,v0.d[0]
    fmla v1.2d,v2.2d,v2.2d
    str q2,[x0,x2]
    add x2,x2,#16
    cmp x2,#192
    b.lo 1b
    faddp d1,v1.2d
    fsqrt d1,d1
    fmov d0,#1.0
    fdiv d0,d0,d1
    mov x2,#0
2:  ldr q2,[x0,x2]
    fmul v2.2d,v2.2d,v0.d[0]
    str q2,[x0,x2]
    add x2,x2,#16
    cmp x2,#192
    b.lo 2b
    ret

// QK-RMSNorm followed by four RoPE planes per head. V unchanged.
.Lproject:
    add x1,x20,x27,lsl #6
    mov x0,x26
    mov x2,#6
    fmov d6,#0.125
    ldr d7,.Leps
1:  ldp q0,q1,[x0]
    ldp q2,q3,[x0,#32]
    fmul v0.2d,v0.2d,v0.2d
    fmla v0.2d,v1.2d,v1.2d
    fmla v0.2d,v2.2d,v2.2d
    fmla v0.2d,v3.2d,v3.2d
    faddp d0,v0.2d
    fmadd d0,d0,d6,d7
    fsqrt d0,d0
    fmov d1,#1.0
    fdiv d0,d1,d0
    mov x3,#0
2:  ldp d1,d2,[x0]
    ldr q3,[x1,x3]
    // [x,y] rotates to [x*cos-y*sin, x*sin+y*cos].
    fmul v4.2d,v3.2d,v1.d[0]
    fneg d5,d2
    ins v5.d[1],v2.d[0]
    ext v3.16b,v3.16b,v3.16b,#8
    fmla v4.2d,v3.2d,v5.2d
    fmul v4.2d,v4.2d,v0.d[0]
    str q4,[x0],#16
    add x3,x3,#16
    cmp x3,#64
    b.lo 2b
    subs x2,x2,#1
    b.ne 1b
    ret
.balign 8
.Leps: .double 1e-8
.Lscale: .double 0.35355339059327373

// One query row. All Q/K/V materialized before any state changes.
.Lattention:
    stp x28,x30,[sp,#-16]!
    mov x28,#0
.Lhead:
    add x0,x26,x28
    ldp q0,q1,[x0]
    ldp q2,q3,[x0,#32]
    ptr x1,.Lqkv
    add x1,x1,x28
    add x1,x1,#192
    ptr x2,.Lscores
    add x3,x27,#1
    ldr d16,.Lscale
1:  ldp q4,q5,[x1]
    ldp q6,q7,[x1,#32]
    fmul v4.2d,v0.2d,v4.2d
    fmla v4.2d,v1.2d,v5.2d
    fmla v4.2d,v2.2d,v6.2d
    fmla v4.2d,v3.2d,v7.2d
    faddp d4,v4.2d
    fmul d4,d4,d16
    str d4,[x2],#8
    add x1,x1,#576
    subs x3,x3,#1
    b.ne 1b
    ptr x0,.Lscores
    add x1,x27,#1
    bl wsp_softmax_f64
    ptr x1,.Lqkv
    add x1,x1,x28
    add x1,x1,#384
    ptr x2,.Lscores
    add x3,x27,#1
    movi v0.2d,#0
    movi v1.2d,#0
    movi v2.2d,#0
    movi v3.2d,#0
2:  ldr d16,[x2],#8
    ldp q4,q5,[x1]
    ldp q6,q7,[x1,#32]
    fmla v0.2d,v4.2d,v16.d[0]
    fmla v1.2d,v5.2d,v16.d[0]
    fmla v2.2d,v6.2d,v16.d[0]
    fmla v3.2d,v7.2d,v16.d[0]
    add x1,x1,#576
    subs x3,x3,#1
    b.ne 2b
    ptr x0,.Lctx
    add x0,x0,x28
    stp q0,q1,[x0]
    stp q2,q3,[x0,#32]
    add x28,x28,#64
    cmp x28,#192
    b.lo .Lhead
    ldp x28,x30,[sp],#16
    ret

// In: row-major FP64 weights, phase table, 64 bytes, arm, R, output[64][256].
.global forward
forward:
    stp x19,x20,[sp,#-96]!
    stp x21,x22,[sp,#16]
    stp x23,x24,[sp,#32]
    stp x25,x26,[sp,#48]
    stp x27,x28,[sp,#64]
    stp x29,x30,[sp,#80]
    mov x19,x0
    mov x20,x1
    mov x21,x2
    mov w22,w3
    mov w23,w4
    mov x24,x5
    ptr x25,.Lstate
    mov x0,#0
    mov x1,#192
.Lembed:
    ldrb w2,[x21,x0]
    madd x2,x2,x1,x19
    mov x3,#6
1:  ldp q0,q1,[x2],#32
    stp q0,q1,[x25],#32
    subs x3,x3,#1
    b.ne 1b
    add x0,x0,#1
    cmp x0,#64
    b.lo .Lembed
.Lloop:
    ptr x25,.Lstate
    ptr x26,.Lqkv
    mov x27,#0
.Lprepare:
    weight 49152
    mov x1,x25
    mov x2,x26
    mov x3,#72
    mov x4,#24
    bl .Lmv
    bl .Lproject
    add x25,x25,#192
    add x26,x26,#576
    add x27,x27,#1
    cmp x27,#64
    b.lo .Lprepare
    ptr x25,.Lstate
    ptr x26,.Lqkv
    mov x27,#0
.Ltoken:
    bl .Lattention
    weight 62976
    ptr x1,.Lctx
    ptr x2,.Lfield
    mov x3,#24
    mov x4,#24
    bl .Lmv
    mov x0,x25
    ptr x1,.Lfield
    bl .Lupdate
    weight 67584
    mov x1,x25
    ptr x2,.Lhidden
    mov x3,#120
    cbnz w22,1f
    mov x3,#136
1:  mov x4,#24
    bl .Lmv
    ptr x28,.Lhidden
    cbnz w22,.Lbilinear
    // SwiGLU: 68 hidden positions. wsp_exp_f64 preserves x0-x8.
    mov x6,#68
2:  ldr d0,[x28]
    fneg d0,d0
    bl wsp_exp_f64
    fmov d1,#1.0
    fadd d0,d0,d1
    ldr d1,[x28]
    ldr d2,[x28,#544]
    fdiv d1,d1,d0
    fmul d1,d1,d2
    str d1,[x28],#8
    subs x6,x6,#1
    b.ne 2b
    weight 93696
    ptr x1,.Lhidden
    ptr x2,.Lfield
    mov x3,#24
    mov x4,#68
    bl .Lmv
    b .Lapply
.Lbilinear:
    mov x6,#30
3:  ldr q0,[x28]
    ldr q1,[x28,#480]
    fmul v0.2d,v0.2d,v1.2d
    str q0,[x28],#16
    subs x6,x6,#1
    b.ne 3b
    weight 90624
    ptr x1,.Lhidden
    ptr x2,.Lfield
    mov x3,#24
    mov x4,#60
    bl .Lmv
    weight 102144
    mov x1,x25
    ptr x2,.Lctx
    mov x3,#24
    mov x4,#24
    bl .Lmv
    ptr x0,.Lfield
    ptr x1,.Lctx
    mov x2,#12
4:  ldr q0,[x0]
    ldr q1,[x1],#16
    fadd v0.2d,v0.2d,v1.2d
    str q0,[x0],#16
    subs x2,x2,#1
    b.ne 4b
.Lapply:
.ifdef ANCHOR
    // Eq. 6.3: pin the local field to the original unit embedding.
    ldrb w0,[x21,x27]
    mov x1,#192
    madd x0,x0,x1,x19
    ptr x1,.Lfield
    mov x2,#12
    fmov d2,#0.5
5:  ldr q0,[x0],#16
    ldr q1,[x1]
    fmla v1.2d,v0.2d,v2.d[0]
    str q1,[x1],#16
    subs x2,x2,#1
    b.ne 5b
.endif
    mov x0,x25
    ptr x1,.Lfield
    bl .Lupdate
    add x25,x25,#192
    add x26,x26,#576
    add x27,x27,#1
    cmp x27,#64
    b.lo .Ltoken
    subs w23,w23,#1
    b.ne .Lloop
    ptr x25,.Lstate
    mov x27,#64
.Llogits:
    weight 106752
    mov x1,x25
    mov x2,x24
    mov x3,#256
    mov x4,#24
    bl .Lmv
    add x25,x25,#192
    add x24,x24,#2048
    subs x27,x27,#1
    b.ne .Llogits
    ldp x29,x30,[sp,#80]
    ldp x27,x28,[sp,#64]
    ldp x25,x26,[sp,#48]
    ldp x23,x24,[sp,#32]
    ldp x21,x22,[sp,#16]
    ldp x19,x20,[sp],#96
    ret
.section .note.GNU-stack,"",%progbits
