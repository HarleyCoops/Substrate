// x86-64 SysV, Intel syntax. Arguments validated by the GGUF graph builder.
.intel_syntax noprefix
.text
.globl mini_schedule
// (uint32_t rows[][3], physical_count, start, end, passes)
// Row = physical weight index, persistent cache slot, pass (zero outside core).
mini_schedule:
    xor eax,eax
    xor r9d,r9d
    mov r10d,esi
.Lvisit:
    mov [rdi],eax
    mov [rdi+8],r9d
    test r9d,r9d
    jnz .Lextra
    mov [rdi+4],eax
    jmp .Lnext
.Lextra:
    mov [rdi+4],r10d
    inc r10d
.Lnext:
    add rdi,12
    inc eax
    cmp eax,ecx
    jne .Lcheck
    inc r9d
    cmp r9d,r8d
    jae .Ltail
    mov eax,edx
    jmp .Lvisit
.Ltail:
    xor r9d,r9d
.Lcheck:
    cmp eax,esi
    jb .Lvisit
    ret

.globl mini_merge
// (uint32_t *byte_lengths, int32_t *pair_ranks, int count)
// Merge the leftmost minimum valid rank, compact both tables. Caller
// refreshes only the two adjacent ranks. Final rank is a -1 sentinel.
mini_merge:
    mov eax,-1
    xor ecx,ecx
    dec edx
    jle .Ldone
    mov r8d,-1
.Lfind:
    mov r9d,[rsi+rcx*4]
    test r9d,r9d
    js .Lskip
    cmp r9d,r8d
    jae .Lskip
    mov r8d,r9d
    mov eax,ecx
.Lskip:
    inc ecx
    cmp ecx,edx
    jb .Lfind
    test eax,eax
    js .Ldone
    mov ecx,eax
    mov r9d,[rdi+rcx*4+4]
    add [rdi+rcx*4],r9d
    mov dword ptr [rsi+rcx*4],-1
.Lshift:
    inc ecx
    cmp ecx,edx
    jae .Ldone
    mov r9d,[rdi+rcx*4+4]
    mov [rdi+rcx*4],r9d
    mov r9d,[rsi+rcx*4+4]
    mov [rsi+rcx*4],r9d
    jmp .Lshift
.Ldone:
    ret
#ifdef __ELF__
.section .note.GNU-stack,"",@progbits
#endif
