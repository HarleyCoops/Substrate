// Compute summed cross entropy in bits without libm and count top-1 hits.
// score(double logits[64][256], uint8_t targets[64], {double bits; u64 hits}*)
.text
.global score
score:
    stp x19,x20,[sp,#-80]!
    stp x21,x22,[sp,#16]
    stp x23,x30,[sp,#32]
    stp d8,d9,[sp,#48]
    stp d10,d11,[sp,#64]
    mov x19,x0
    mov x20,x1
    mov x21,x2
    mov x22,#64
    mov x23,#0
    fmov d8,xzr
.Ltoken:
    mov x0,x19
    mov x1,#256
    bl wsp_argmax_f64
    ldrb w1,[x20],#1
    cmp x0,x1
    cinc x23,x23,eq
    ldr d9,[x19,x0,lsl #3]
    ldr d10,[x19,x1,lsl #3]
    fsub d10,d9,d10
    fmov d11,xzr
    // exp from 09 uses x9-x10 and d0-d5. The sum is in [1,256].
    mov x6,#256
1:  ldr d0,[x19],#8
    fsub d0,d0,d9
    bl wsp_exp_f64
    fadd d11,d11,d0
    subs x6,x6,#1
    b.ne 1b
    // log(sum) = e ln(2) + 2 atanh((m-1)/(m+1)), 1<=m<2.
    fmov x0,d11
    lsr x1,x0,#52
    sub x1,x1,#1023
    scvtf d1,x1
    mov x2,#1023
    bfi x0,x2,#52,#11
    fmov d2,x0
    fmov d3,#1.0
    fsub d4,d2,d3
    fadd d5,d2,d3
    fdiv d4,d4,d5
    fmul d5,d4,d4
    fmov d6,xzr
    adr x0,.Lcoeff
    mov x1,#16
2:  ldr d7,[x0],#8
    fmadd d6,d6,d5,d7
    subs x1,x1,#1
    b.ne 2b
    fadd d4,d4,d4
    fmadd d10,d6,d4,d10
    ldr d2,.Llog2e
    fmadd d1,d10,d2,d1
    fadd d8,d8,d1
    subs x22,x22,#1
    b.ne .Ltoken
    str d8,[x21]
    str x23,[x21,#8]
    ldp d10,d11,[sp,#64]
    ldp d8,d9,[sp,#48]
    ldp x23,x30,[sp,#32]
    ldp x21,x22,[sp,#16]
    ldp x19,x20,[sp],#80
    ret
.balign 8
.Llog2e: .double 1.4426950408889634
.Lcoeff:
    .double 0.03225806451612903, 0.034482758620689655, 0.037037037037037035, 0.04
    .double 0.043478260869565216, 0.047619047619047616, 0.05263157894736842, 0.058823529411764705
    .double 0.06666666666666667, 0.07692307692307693, 0.09090909090909091, 0.1111111111111111
    .double 0.14285714285714285, 0.2, 0.3333333333333333, 1.0
.section .note.GNU-stack,"",%progbits
