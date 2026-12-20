// NaN-safe greedy argmax sampler and dual-EOS check for INTELLECT-4.

.include "constants.inc"

    .text

// ============================================================================
// uint32_t argmax_f32(const float *logits x0, uint32_t n_vocab w1)
// Returns index of strictly first maximum finite/non-NaN logit in w0.
// ============================================================================
    .global argmax_f32
argmax_f32:
    mov     w2, #0                  // best_idx = 0
    cbz     w1, .Lamx_done
    mov     w3, #0                  // have_valid = 0
    movz    w4, #0x8000, lsl #16
    orr     w4, w4, #0x7f800000     // 0xff800000 = -INFINITY
    fmov    s0, w4                  // best_val = -INF
    mov     w5, #0                  // i = 0..n_vocab-1

.Lamx_lp:
    cmp     w5, w1
    b.hs    .Lamx_done
    ldr     s1, [x0, w5, uxtw #2]
    fcmp    s1, s1                  // unordered (V=1) iff s1 is NaN
    b.vs    .Lamx_next
    cbz     w3, .Lamx_take
    fcmp    s1, s0
    b.ls    .Lamx_next
.Lamx_take:
    fmov    s0, s1
    mov     w2, w5
    mov     w3, #1
.Lamx_next:
    add     w5, w5, #1
    b       .Lamx_lp

.Lamx_done:
    mov     w0, w2
    ret

// ============================================================================
// uint32_t is_eos_token(const void *ctx x0, uint32_t token_id w1)
// Returns 1 if token_id matches eos_token_id_0 or eos_token_id_1, else 0.
// ============================================================================
    .global is_eos_token
is_eos_token:
    ldr     w2, [x0, #CTX_EOS_ID_0]
    cmp     w1, w2
    b.eq    .Leos_yes
    ldr     w2, [x0, #CTX_EOS_ID_1]
    cmp     w1, w2
    b.eq    .Leos_yes
    mov     w0, #0
    ret
.Leos_yes:
    mov     w0, #1
    ret
