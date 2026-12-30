// Same trusted payload goes into both executables, never parsed at runtime.
.section .rodata
.balign 64
.global payload
payload:
.altmacro
.macro loadseed n
    .incbin "seed\n\().bin"
.endm
loadseed %SEED
.if (. - payload) != (3*19488*8 + 64*8*8 + 128*65)
    .error "payload size mismatch"
.endif
.section .note.GNU-stack,"",%progbits
