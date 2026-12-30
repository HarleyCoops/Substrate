// void spin_step(double s[24], const double b[24]); AAPCS64. No norm repair.
// J maps each (x,y) to (-y,x).  Use v0-v7 and v16-v31 only.
.macro JPAIR out, in
    fneg v\out\().2d, v\in\().2d
    ins v\out\().d[0], v\out\().d[1]
    ins v\out\().d[1], v\in\().d[0]
.endm
.text
.global spin_step
spin_step:
    movi v0.2d, #0
    movi v1.2d, #0
    movi v2.2d, #0
    mov x2, #0
1:  ldr q3, [x0,x2]
    ldr q4, [x1,x2]
    JPAIR 5,4
    fmla v0.2d, v4.2d, v4.2d
    fmla v1.2d, v3.2d, v4.2d
    fmla v2.2d, v3.2d, v5.2d
    add x2, x2, #16
    cmp x2, #192
    b.lo 1b
    faddp d0, v0.2d             // n = b.b
    faddp d1, v1.2d             // b.s
    faddp d2, v2.2d             // Jb.s
    ldr d3, .Leps2
    fadd d3, d0, d3
    fsqrt d3, d3
    ldr d4, .Lhalf_omega
    fdiv d3, d4, d3             // a = (omega*dt/2)/sqrt(n+eps^2)
    fmul d16, d3, d0            // t = a*n
    fmov d4, #1.0
    fmadd d5, d16, d16, d4
    fadd d3, d3, d3
    fdiv d17, d3, d5            // 2a/(1+t^2)

    // p = scale*b, vmax obtained by inverting the effective cap 0.40.
    ldr d3, .Linv_vmax_sq
    fmov d5, #16.0
    fmadd d3, d0, d3, d5
    fsqrt d3, d3
    fdiv d3, d4, d3
    fmul d5, d3, d3
    fmul d5, d5, d0             // p.p
    fmov d6, #0.25
    fmadd d6, d6, d5, d4        // p0
    fmul d7, d1, d3             // p.s_rot = p.s
    fmul d18, d6, d6
    fadd d20, d18, d5
    fsub d18, d18, d5
    fadd d19, d6, d7
    fadd d3, d3, d3
    fmul d19, d19, d3
    fadd d7, d7, d7
    fmadd d20, d6, d7, d20
    fdiv d20, d4, d20
    fmul d18, d18, d20          // coefficient of s_rot
    fmul d19, d19, d20          // coefficient of b

    mov x2, #0
2:  ldr q3, [x0,x2]
    ldr q4, [x1,x2]
    JPAIR 5,4
    fmul v6.2d, v3.2d, v0.d[0]
    fmls v6.2d, v4.2d, v1.d[0]
    fmls v6.2d, v5.2d, v2.d[0]   // u = n*s - b*(b.s) - Jb*(Jb.s)
    JPAIR 7,6
    fmls v7.2d, v6.2d, v16.d[0]
    fmla v3.2d, v7.2d, v17.d[0]  // Cayley s_rot
    fmul v3.2d, v3.2d, v18.d[0]
    fmla v3.2d, v4.2d, v19.d[0]
    str q3, [x0,x2]
    add x2, x2, #16
    cmp x2, #192
    b.lo 2b
    ret
.balign 8
.Lhalf_omega: .double 0.0625
.Leps2: .double 1e-12
.Linv_vmax_sq: .double 5.739109809347398
.section .note.GNU-stack,"",%progbits
