// Fixed-RAM-budget 4 KiB-aligned LRU expert cache with power-of-two chained hash table,
// intrusive doubly-linked LRU eviction, batched io_uring miss loading, and hash-layer prefetch.

.include "constants.inc"

    .text

// ============================================================================
// int64_t cache_init(void *ctx x0, uint64_t budget_mib x1)
// ============================================================================
    .global cache_init
cache_init:
    stp     x19, x20, [sp, #-48]!
    stp     x21, x22, [sp, #16]
    stp     x23, x30, [sp, #32]

    mov     x19, x0                 // ctx
    str     x1, [x19, #CTX_CACHE_BUDGET_MIB]

    ldr     w20, [x19, #CTX_MAX_EXP_BYTES]
    str     w20, [x19, #CTX_CACHE_SLOT_STRIDE]

    // budget_bytes = budget_mib * 1 MiB; ensure at least 2 * top_k slots so pinning never starves.
    lsl     x2, x1, #20
    uxtw    x3, w20
    udiv    x21, x2, x3             // n_slots from budget
    ldr     w4, [x19, #CTX_N_EXP_USED]
    lsl     w4, w4, #1              // min_slots = 2 * top_k
    uxtw    x4, w4
    cmp     x21, x4
    csel    x21, x4, x21, lo
    // Cap n_slots to n_layers * n_routed_experts (no need to allocate beyond entire model)
    ldr     w5, [x19, #CTX_N_LAYERS]
    ldr     w6, [x19, #CTX_N_ROUTED_EXP]
    mul     w5, w5, w6
    uxtw    x5, w5
    cmp     x21, x5
    csel    x21, x5, x21, hi
    str     w21, [x19, #CTX_CACHE_SLOTS]

    // Allocate 4 KiB-aligned expert slab via anonymous mmap
    mul     x22, x21, x3
    str     x22, [x19, #CTX_CACHE_SLAB_BYTES]
    mov     x0, x22
    bl      sys_mmap_anon
    cmn     x0, #4095
    b.hi    .Lci_err
    str     x0, [x19, #CTX_CACHE_SLAB_PTR]

    // Allocate cnode[n_slots] (32 B each)
    lsl     x0, x21, #5
    bl      sys_mmap_anon
    cmn     x0, #4095
    b.hi    .Lci_err
    str     x0, [x19, #CTX_CACHE_NODES_PTR]

    // Choose power-of-two n_buckets >= 2 * n_slots (at least 64)
    mov     x23, #64
    lsl     x2, x21, #1
.Lci_pow2:
    cmp     x23, x2
    b.hs    .Lci_alloc_buckets
    lsl     x23, x23, #1
    b       .Lci_pow2

.Lci_alloc_buckets:
    sub     w3, w23, #1
    str     w3, [x19, #CTX_CACHE_BUCKET_MASK]
    lsl     x0, x23, #2
    bl      sys_mmap_anon
    cmn     x0, #4095
    b.hi    .Lci_err
    str     x0, [x19, #CTX_CACHE_BUCKETS_PTR]

    mov     x0, x19
    bl      cache_clear

    mov     x0, #0
    b       .Lci_ret
.Lci_err:
    mov     x0, #-12
.Lci_ret:
    ldp     x23, x30, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #48
    ret

// ============================================================================
// void cache_clear(void *ctx x0)
// Resets all cache slots to empty, rebuilds free LRU chain 0..n_slots-1, zeros stats.
// ============================================================================
    .global cache_clear
cache_clear:
    ldr     w1, [x0, #CTX_CACHE_BUCKET_MASK]
    add     w1, w1, #1              // n_buckets
    ldr     x2, [x0, #CTX_CACHE_BUCKETS_PTR]
    mov     w3, #-1
.Lcc_bkt:
    cbz     w1, .Lcc_nodes
    str     w3, [x2], #4
    sub     w1, w1, #1
    b       .Lcc_bkt

.Lcc_nodes:
    ldr     w1, [x0, #CTX_CACHE_SLOTS]
    ldr     x2, [x0, #CTX_CACHE_NODES_PTR]
    mov     w4, #0                  // i = 0..n_slots-1
    mov     x5, #-1
.Lcc_nd:
    cmp     w4, w1
    b.hs    .Lcc_links
    uxtw    x6, w4
    add     x6, x2, x6, lsl #5
    str     x5, [x6, #CNODE_KEY]
    sub     w7, w4, #1              // prev = i - 1 (-1 for 0)
    str     w7, [x6, #CNODE_PREV]
    add     w7, w4, #1
    cmp     w7, w1
    csinv   w7, w7, wzr, lo         // next = (i+1 < n_slots) ? i+1 : -1
    str     w7, [x6, #CNODE_NEXT]
    str     w3, [x6, #CNODE_HASH_NEXT]
    str     wzr, [x6, #CNODE_PINNED]
    add     w4, w4, #1
    b       .Lcc_nd

.Lcc_links:
    str     wzr, [x0, #CTX_CACHE_LRU_HEAD]
    sub     w1, w1, #1
    str     w1, [x0, #CTX_CACHE_LRU_TAIL]
    str     xzr, [x0, #CTX_CACHE_HITS]
    str     xzr, [x0, #CTX_CACHE_MISSES]
    str     xzr, [x0, #CTX_CACHE_EVICTIONS]
    str     xzr, [x0, #CTX_CACHE_BYTES_READ]
    str     xzr, [x0, #CTX_CACHE_PREFETCHES]
    str     wzr, [x0, #CTX_CACHE_PINNED_CNT]
    str     xzr, [x0, #CTX_CACHE_WARMED_TOT]
    ret

// ============================================================================
// Internal helper: lru_move_to_head(void *ctx x0, int32_t slot w1)
// Preserves x19-x28; clobbers x2-x7.
// ============================================================================
lru_move_to_head:
    ldr     w2, [x0, #CTX_CACHE_LRU_HEAD]
    cmp     w1, w2
    b.eq    .Lmth_ret

    ldr     x3, [x0, #CTX_CACHE_NODES_PTR]
    uxtw    x4, w1
    add     x4, x3, x4, lsl #5      // &nodes[slot]
    ldr     w5, [x4, #CNODE_PREV]
    ldr     w6, [x4, #CNODE_NEXT]

    // Unlink from prev (prev >= 0 guaranteed since slot != head)
    uxtw    x7, w5
    add     x7, x3, x7, lsl #5
    str     w6, [x7, #CNODE_NEXT]

    // Unlink from next (or update tail if slot == tail)
    cmp     w6, #0
    b.lt    .Lmth_was_tail
    uxtw    x7, w6
    add     x7, x3, x7, lsl #5
    str     w5, [x7, #CNODE_PREV]
    b       .Lmth_insert
.Lmth_was_tail:
    str     w5, [x0, #CTX_CACHE_LRU_TAIL]

.Lmth_insert:
    mov     w7, #-1
    str     w7, [x4, #CNODE_PREV]
    str     w2, [x4, #CNODE_NEXT]
    uxtw    x7, w2
    add     x7, x3, x7, lsl #5      // old head
    str     w1, [x7, #CNODE_PREV]
    str     w1, [x0, #CTX_CACHE_LRU_HEAD]
.Lmth_ret:
    ret

// ============================================================================
// Internal helper: hash_bucket_idx(uint64_t key x1, uint32_t mask w2) -> w3
// ============================================================================
.macro HASH_KEY key_reg, mask_wreg, out_wreg
    movz    \out_wreg, #0x79b1
    movk    \out_wreg, #0x9e37, lsl #16
    mul     \out_wreg, \key_reg, \out_wreg
    lsr     \out_wreg, \out_wreg, #11
    and     \out_wreg, \out_wreg, \mask_wreg
.endm

// ============================================================================
// int64_t cache_ensure_experts(void *ctx x0, uint32_t layer w1, const int32_t *eids x2,
//                              uint32_t k w3, void **slot_ptrs_out x4, uint32_t is_prefetch w5)
// Ensures all k experts for `layer` reside in the fixed-budget LRU slab, batching any
// misses into a single uring_read_batch call. If is_prefetch != 0, does not increment
// hit/miss counters (increments CTX_CACHE_PREFETCHES on loaded misses instead).
// ============================================================================
    .global cache_ensure_experts
cache_ensure_experts:
    cbz     w3, .Lcee_zero
    // Stack frame: 112 B saved regs + 32 * 24 B (768 B) io_req_t + 32 * 4 B (128 B) slot_ids = 1008 B
    sub     sp, sp, #1008
    stp     x19, x20, [sp, #0]
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    stp     x25, x26, [sp, #48]
    stp     x27, x28, [sp, #64]
    str     x30,      [sp, #80]
    str     w5,       [sp, #96]     // is_prefetch
    // [sp, #112 .. #879] = io_req_t[32] (768 B)
    // [sp, #880 .. #1007] = pinned_slots[32] (128 B)

    mov     x19, x0                 // ctx
    mov     w20, w1                 // layer
    mov     x21, x2                 // eids
    mov     w22, w3                 // k
    mov     x23, x4                 // slot_ptrs_out
    mov     w24, #0                 // miss_count = 0
    mov     w25, #0                 // j = 0..k-1

.Lcee_loop:
    cmp     w25, w22
    b.hs    .Lcee_issue_io

    ldr     w26, [x21, w25, uxtw #2] // eid = eids[j]
    orr     w2, w26, w20, lsl #16
    uxtw    x27, w2                 // key = (layer << 16) | eid

    ldr     w3, [x19, #CTX_CACHE_BUCKET_MASK]
    HASH_KEY w2, w3, w4             // w4 = bucket
    ldr     x5, [x19, #CTX_CACHE_BUCKETS_PTR]
    ldr     w6, [x5, w4, uxtw #2]   // slot = buckets[bucket]
    ldr     x7, [x19, #CTX_CACHE_NODES_PTR]

.Lcee_probe:
    cmp     w6, #0
    b.lt    .Lcee_miss
    uxtw    x8, w6
    add     x8, x7, x8, lsl #5
    ldr     x9, [x8, #CNODE_KEY]
    cmp     x9, x27
    b.eq    .Lcee_hit
    ldr     w6, [x8, #CNODE_HASH_NEXT]
    b       .Lcee_probe

.Lcee_hit:
    ldr     w9, [x8, #CNODE_PINNED]
    orr     w9, w9, #CNODE_PIN_TRANSIENT
    str     w9, [x8, #CNODE_PINNED]
    add     x9, sp, #880
    str     w6, [x9, w25, uxtw #2]  // record slot to unpin later

    ldr     w9, [sp, #96]
    cbnz    w9, .Lcee_hit_mru
    ldr     x9, [x19, #CTX_CACHE_HITS]
    add     x9, x9, #1
    str     x9, [x19, #CTX_CACHE_HITS]

.Lcee_hit_mru:
    mov     x0, x19
    mov     w1, w6
    mov     w28, w6                 // save slot
    bl      lru_move_to_head

    cbz     x23, .Lcee_next_j
    ldr     x0, [x19, #CTX_CACHE_SLAB_PTR]
    ldr     w1, [x19, #CTX_CACHE_SLOT_STRIDE]
    umaddl  x0, w28, w1, x0
    str     x0, [x23, w25, uxtw #3]
    b       .Lcee_next_j

.Lcee_miss:
    ldr     w9, [sp, #96]
    cbnz    w9, .Lcee_find_victim_init
    ldr     x9, [x19, #CTX_CACHE_MISSES]
    add     x9, x9, #1
    str     x9, [x19, #CTX_CACHE_MISSES]

.Lcee_find_victim_init:
    // Walk backward from LRU_TAIL for first unpinned slot
    ldr     w28, [x19, #CTX_CACHE_LRU_TAIL]
    ldr     x7, [x19, #CTX_CACHE_NODES_PTR]
.Lcee_victim_lp:
    cmp     w28, #0
    b.lt    .Lcee_err_starved
    uxtw    x8, w28
    add     x8, x7, x8, lsl #5
    ldr     w9, [x8, #CNODE_PINNED]
    cbz     w9, .Lcee_got_victim
    ldr     w28, [x8, #CNODE_PREV]
    b       .Lcee_victim_lp

.Lcee_got_victim:
    // If victim currently holds a valid key, remove it from its old hash bucket
    ldr     x9, [x8, #CNODE_KEY]
    cmp     x9, #0
    b.lt    .Lcee_install_key

    ldr     x10, [x19, #CTX_CACHE_EVICTIONS]
    add     x10, x10, #1
    str     x10, [x19, #CTX_CACHE_EVICTIONS]

    ldr     w3, [x19, #CTX_CACHE_BUCKET_MASK]
    HASH_KEY w9, w3, w10            // old_bucket
    ldr     x5, [x19, #CTX_CACHE_BUCKETS_PTR]
    add     x11, x5, w10, uxtw #2   // int32 *link_ptr = &buckets[old_bucket]
.Lcee_unlink_hash:
    ldr     w12, [x11]
    cmp     w12, #0
    b.lt    .Lcee_install_key
    cmp     w12, w28
    b.eq    .Lcee_found_hash_link
    uxtw    x13, w12
    add     x13, x7, x13, lsl #5
    add     x11, x13, #CNODE_HASH_NEXT
    b       .Lcee_unlink_hash
.Lcee_found_hash_link:
    ldr     w13, [x8, #CNODE_HASH_NEXT]
    str     w13, [x11]

.Lcee_install_key:
    // Insert victim (w28) into new hash bucket for x27
    str     x27, [x8, #CNODE_KEY]
    mov     w9, #1
    str     w9, [x8, #CNODE_PINNED]

    ldr     w3, [x19, #CTX_CACHE_BUCKET_MASK]
    mov     w2, w27
    HASH_KEY w2, w3, w4
    ldr     x5, [x19, #CTX_CACHE_BUCKETS_PTR]
    ldr     w10, [x5, w4, uxtw #2]
    str     w10, [x8, #CNODE_HASH_NEXT]
    str     w28, [x5, w4, uxtw #2]

    add     x9, sp, #880
    str     w28, [x9, w25, uxtw #2]

    mov     x0, x19
    mov     w1, w28
    bl      lru_move_to_head

    // Compute slot buffer pointer
    ldr     x0, [x19, #CTX_CACHE_SLAB_PTR]
    ldr     w1, [x19, #CTX_CACHE_SLOT_STRIDE]
    umaddl  x14, w28, w1, x0        // slot_ptr
    cbz     x23, .Lcee_queue_req
    str     x14, [x23, w25, uxtw #3]

.Lcee_queue_req:
    // Lookup expert extent offset & aligned length
    mov     x0, x19
    mov     w1, w20
    mov     w2, w26
    sub     sp, sp, #16
    str     x14, [sp]
    bl      store_get_expert_desc
    ldr     x14, [sp], #16

    ldr     x10, [x0, #BIND_E_EXT_OFF]
    ldr     w11, [x0, #BIND_E_EXT_LEN]
    uxtw    x11, w11

    // Append io_req_t at sp + 112 + miss_count * 24
    add     x12, sp, #112
    mov     x13, #24
    umaddl  x12, w24, w13, x12
    str     x10, [x12, #0]          // file_offset
    str     x14, [x12, #8]          // dst_buf
    str     x11, [x12, #16]         // length
    add     w24, w24, #1

    ldr     x13, [x19, #CTX_CACHE_BYTES_READ]
    add     x13, x13, x11
    str     x13, [x19, #CTX_CACHE_BYTES_READ]

    ldr     w9, [sp, #96]
    cbz     w9, .Lcee_next_j
    ldr     x13, [x19, #CTX_CACHE_PREFETCHES]
    add     x13, x13, #1
    str     x13, [x19, #CTX_CACHE_PREFETCHES]

.Lcee_next_j:
    add     w25, w25, #1
    b       .Lcee_loop

.Lcee_issue_io:
    mov     x26, #0                 // rc = 0
    cbz     w24, .Lcee_unpin
    mov     x0, x19
    add     x1, sp, #112
    mov     w2, w24
    bl      uring_read_batch
    mov     x26, x0

.Lcee_unpin:
    ldr     x7, [x19, #CTX_CACHE_NODES_PTR]
    add     x9, sp, #880
    mov     w25, #0
.Lcee_unpin_lp:
    cmp     w25, w22
    b.hs    .Lcee_done
    ldr     w6, [x9, w25, uxtw #2]
    uxtw    x8, w6
    add     x8, x7, x8, lsl #5
    ldr     w10, [x8, #CNODE_PINNED]
    bic     w10, w10, #CNODE_PIN_TRANSIENT
    str     w10, [x8, #CNODE_PINNED]
    add     w25, w25, #1
    b       .Lcee_unpin_lp

.Lcee_err_starved:
    mov     x26, #-28               // -ENOSPC
.Lcee_done:
    mov     x0, x26
    ldr     x30,      [sp, #80]
    ldp     x27, x28, [sp, #64]
    ldp     x25, x26, [sp, #48]
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp, #0]
    add     sp, sp, #1008
    ret
.Lcee_zero:
    mov     x0, #0
    ret

// ============================================================================
// void cache_prefetch_hash_token(void *ctx x0, uint32_t layer w1, int32_t next_token_id w2)
// On hash-routed layers (0 .. n_hash_layers - 1), uses the static tid2eid table to
// prefetch the next prompt token's top-k experts when spare cache capacity exists.
// ============================================================================
    .global cache_prefetch_hash_token
cache_prefetch_hash_token:
    cmp     w2, #0
    b.lt    .Lcpht_ret
    ldr     w3, [x0, #CTX_N_HASH_LAYERS]
    cmp     w1, w3
    b.hs    .Lcpht_ret
    ldr     w3, [x0, #CTX_VOCAB_SIZE]
    cmp     w2, w3
    b.hs    .Lcpht_ret
    // Only prefetch when cache has >= 3 * top_k slots so current token never thrashes itself
    ldr     w3, [x0, #CTX_CACHE_SLOTS]
    ldr     w4, [x0, #CTX_N_EXP_USED]
    add     w5, w4, w4, lsl #1      // 3 * top_k
    cmp     w3, w5
    b.lo    .Lcpht_ret

    stp     x19, x20, [sp, #-32]!
    stp     x21, x30, [sp, #16]
    mov     x19, x0
    mov     w20, w1
    mov     w21, w2

    mov     w2, #LSLOT_FFN_TID2EID
    bl      store_get_layer_ptr
    cbz     x0, .Lcpht_out

    ldr     w3, [x19, #CTX_N_EXP_USED]
    umull   x4, w21, w3
    add     x2, x0, x4, lsl #2      // &tid2eid[next_token_id * top_k]
    mov     x0, x19
    mov     w1, w20
    mov     x4, #0                  // slot_ptrs_out = NULL
    mov     w5, #1                  // is_prefetch = 1
    bl      cache_ensure_experts

.Lcpht_out:
    ldp     x21, x30, [sp, #16]
    ldp     x19, x20, [sp], #32
.Lcpht_ret:
    ret

// ============================================================================
// int64_t cache_unpin_all(void *ctx x0)
// Clears persistent pin flag (CNODE_PIN_PERSISTENT) on all cache slots and resets
// CTX_CACHE_PINNED_CNT to 0.
// ============================================================================
    .global cache_unpin_all
cache_unpin_all:
    ldr     w1, [x0, #CTX_CACHE_SLOTS]
    ldr     x2, [x0, #CTX_CACHE_NODES_PTR]
    mov     w3, #0
.Lcua_lp:
    cmp     w3, w1
    b.hs    .Lcua_done
    uxtw    x4, w3
    add     x4, x2, x4, lsl #5
    ldr     w5, [x4, #CNODE_PINNED]
    bic     w5, w5, #CNODE_PIN_PERSISTENT
    str     w5, [x4, #CNODE_PINNED]
    add     w3, w3, #1
    b       .Lcua_lp
.Lcua_done:
    str     wzr, [x0, #CTX_CACHE_PINNED_CNT]
    mov     x0, #0
    ret

// ============================================================================
// int64_t cache_steer_bricks(void *ctx x0, const char *spec x1, uint32_t do_pin w2)
// Parses "<layer>:<expert>[,<layer>:<expert>...]" and pre-loads non-resident bricks
// in batched 32-SQE io_uring O_DIRECT reads (or active fallback).
// - When do_pin == 0 (WARM): returns loaded_count (>= 0), or negative errno.
// - When do_pin != 0 (PIN): persistently pins bricks up to 50% of CTX_CACHE_SLOTS
//   and returns total active CTX_CACHE_PINNED_CNT (>= 0), or negative errno.
// ============================================================================
    .global cache_steer_bricks
cache_steer_bricks:
    // Stack frame: 112 B saved regs/locals + 32*24 B (768 B) io_req_t + 32*4 B (128 B) batch_slots = 1008 B
    sub     sp, sp, #1008
    stp     x19, x20, [sp, #0]
    stp     x21, x22, [sp, #16]
    stp     x23, x24, [sp, #32]
    stp     x25, x26, [sp, #48]
    stp     x27, x28, [sp, #64]
    str     x30,      [sp, #80]

    mov     x19, x0                 // ctx
    mov     x20, x1                 // cursor
    mov     w21, w2                 // do_pin
    mov     w22, #0                 // batch_n = 0..32
    mov     x23, #0                 // loaded_count = 0
    mov     w24, #0                 // parsed_pairs = 0
    ldr     w25, [x19, #CTX_CACHE_SLOTS]
    lsr     w25, w25, #1            // max_pin = n_slots / 2 (50% cap)

.Lcsb_skip_sep:
    ldrb    w0, [x20]
    cbz     w0, .Lcsb_parse_end
    cmp     w0, #44                 // ','
    b.eq    .Lcsb_adv_sep
    cmp     w0, #32                 // ' '
    b.eq    .Lcsb_adv_sep
    cmp     w0, #9                  // '\t'
    b.eq    .Lcsb_adv_sep
    b       .Lcsb_parse_pair
.Lcsb_adv_sep:
    add     x20, x20, #1
    b       .Lcsb_skip_sep

.Lcsb_parse_pair:
    mov     x0, x20
    bl      parse_u64
    cmp     x1, x20
    b.eq    .Lcsb_einval            // missing layer digits
    ldrb    w2, [x1]
    cmp     w2, #58                 // ':'
    b.ne    .Lcsb_einval
    mov     w26, w0                 // layer
    ldr     w3, [x19, #CTX_N_LAYERS]
    cmp     x0, x3
    b.hs    .Lcsb_einval

    add     x20, x1, #1             // skip ':'
    mov     x0, x20
    bl      parse_u64
    cmp     x1, x20
    b.eq    .Lcsb_einval            // missing expert digits
    mov     w27, w0                 // expert
    ldr     w3, [x19, #CTX_N_ROUTED_EXP]
    cmp     x0, x3
    b.hs    .Lcsb_einval
    mov     x20, x1                 // advance cursor

    // Trailing char must be NUL, ',', ' ', or '\t'
    ldrb    w2, [x20]
    cbz     w2, .Lcsb_valid_pair
    cmp     w2, #44
    b.eq    .Lcsb_valid_pair
    cmp     w2, #32
    b.eq    .Lcsb_valid_pair
    cmp     w2, #9
    b.ne    .Lcsb_einval

.Lcsb_valid_pair:
    add     w24, w24, #1
    orr     w2, w27, w26, lsl #16
    uxtw    x28, w2                 // key = (layer << 16) | expert

    ldr     w3, [x19, #CTX_CACHE_BUCKET_MASK]
    HASH_KEY w2, w3, w4
    ldr     x5, [x19, #CTX_CACHE_BUCKETS_PTR]
    ldr     w6, [x5, w4, uxtw #2]
    ldr     x7, [x19, #CTX_CACHE_NODES_PTR]

.Lcsb_probe:
    cmp     w6, #0
    b.lt    .Lcsb_miss
    uxtw    x8, w6
    add     x8, x7, x8, lsl #5
    ldr     x9, [x8, #CNODE_KEY]
    cmp     x9, x28
    b.eq    .Lcsb_hit
    ldr     w6, [x8, #CNODE_HASH_NEXT]
    b       .Lcsb_probe

.Lcsb_hit:
    // Resident hit: optionally mark persistent pin (if under 50% cap) and move to MRU head
    cbz     w21, .Lcsb_hit_mru
    ldr     w9, [x8, #CNODE_PINNED]
    tst     w9, #CNODE_PIN_PERSISTENT
    b.ne    .Lcsb_hit_mru
    ldr     w10, [x19, #CTX_CACHE_PINNED_CNT]
    cmp     w10, w25
    b.hs    .Lcsb_hit_mru
    orr     w9, w9, #CNODE_PIN_PERSISTENT
    str     w9, [x8, #CNODE_PINNED]
    add     w10, w10, #1
    str     w10, [x19, #CTX_CACHE_PINNED_CNT]

.Lcsb_hit_mru:
    mov     x0, x19
    mov     w1, w6
    bl      lru_move_to_head
    b       .Lcsb_skip_sep

.Lcsb_miss:
    // Non-resident brick: if PIN and already at 50% cap, do not evict or pin more
    cbz     w21, .Lcsb_find_victim
    ldr     w10, [x19, #CTX_CACHE_PINNED_CNT]
    cmp     w10, w25
    b.hs    .Lcsb_skip_sep

.Lcsb_find_victim:
    ldr     w6, [x19, #CTX_CACHE_LRU_TAIL]
    ldr     x7, [x19, #CTX_CACHE_NODES_PTR]
.Lcsb_v_lp:
    cmp     w6, #0
    b.lt    .Lcsb_flush_retry
    uxtw    x8, w6
    add     x8, x7, x8, lsl #5
    ldr     w9, [x8, #CNODE_PINNED]
    cbz     w9, .Lcsb_got_victim
    ldr     w6, [x8, #CNODE_PREV]
    b       .Lcsb_v_lp

.Lcsb_flush_retry:
    // All remaining unpinned slots are transiently pinned in the current IO batch; flush batch first
    cbz     w22, .Lcsb_skip_sep
    bl      .Lcsb_flush_sub
    cmp     x0, #0
    b.lt    .Lcsb_ret_err
    b       .Lcsb_find_victim

.Lcsb_got_victim:
    // Unlink old key if slot was occupied
    ldr     x9, [x8, #CNODE_KEY]
    cmp     x9, #0
    b.lt    .Lcsb_install

    ldr     x10, [x19, #CTX_CACHE_EVICTIONS]
    add     x10, x10, #1
    str     x10, [x19, #CTX_CACHE_EVICTIONS]

    ldr     w3, [x19, #CTX_CACHE_BUCKET_MASK]
    HASH_KEY w9, w3, w10
    ldr     x5, [x19, #CTX_CACHE_BUCKETS_PTR]
    add     x11, x5, w10, uxtw #2
.Lcsb_unlink:
    ldr     w12, [x11]
    cmp     w12, #0
    b.lt    .Lcsb_install
    cmp     w12, w6
    b.eq    .Lcsb_unlink_hit
    uxtw    x13, w12
    add     x13, x7, x13, lsl #5
    add     x11, x13, #CNODE_HASH_NEXT
    b       .Lcsb_unlink
.Lcsb_unlink_hit:
    ldr     w13, [x8, #CNODE_HASH_NEXT]
    str     w13, [x11]

.Lcsb_install:
    str     x28, [x8, #CNODE_KEY]
    mov     w9, #CNODE_PIN_TRANSIENT
    cbz     w21, .Lcsb_store_pin
    orr     w9, w9, #CNODE_PIN_PERSISTENT
    ldr     w10, [x19, #CTX_CACHE_PINNED_CNT]
    add     w10, w10, #1
    str     w10, [x19, #CTX_CACHE_PINNED_CNT]
.Lcsb_store_pin:
    str     w9, [x8, #CNODE_PINNED]

    ldr     w3, [x19, #CTX_CACHE_BUCKET_MASK]
    mov     w2, w28
    HASH_KEY w2, w3, w4
    ldr     x5, [x19, #CTX_CACHE_BUCKETS_PTR]
    ldr     w10, [x5, w4, uxtw #2]
    str     w10, [x8, #CNODE_HASH_NEXT]
    str     w6, [x5, w4, uxtw #2]

    add     x9, sp, #880
    str     w6, [x9, w22, uxtw #2]

    str     w6, [sp, #96]           // save victim slot across calls
    mov     x0, x19
    mov     w1, w6
    bl      lru_move_to_head
    ldr     w6, [sp, #96]

    ldr     x0, [x19, #CTX_CACHE_SLAB_PTR]
    ldr     w1, [x19, #CTX_CACHE_SLOT_STRIDE]
    umaddl  x14, w6, w1, x0         // slot_ptr
    str     x14, [sp, #104]

    mov     x0, x19
    mov     w1, w26
    mov     w2, w27
    bl      store_get_expert_desc
    ldr     x14, [sp, #104]
    ldr     x10, [x0, #BIND_E_EXT_OFF]
    ldr     w11, [x0, #BIND_E_EXT_LEN]
    uxtw    x11, w11

    add     x12, sp, #112
    mov     x13, #24
    umaddl  x12, w22, w13, x12
    str     x10, [x12, #0]
    str     x14, [x12, #8]
    str     x11, [x12, #16]

    add     w22, w22, #1
    add     x23, x23, #1

    ldr     x13, [x19, #CTX_CACHE_BYTES_READ]
    add     x13, x13, x11
    str     x13, [x19, #CTX_CACHE_BYTES_READ]

    ldr     x13, [x19, #CTX_CACHE_PREFETCHES]
    add     x13, x13, #1
    str     x13, [x19, #CTX_CACHE_PREFETCHES]

    ldr     x13, [x19, #CTX_CACHE_WARMED_TOT]
    add     x13, x13, #1
    str     x13, [x19, #CTX_CACHE_WARMED_TOT]

    cmp     w22, #32
    b.lo    .Lcsb_skip_sep
    bl      .Lcsb_flush_sub
    cmp     x0, #0
    b.lt    .Lcsb_ret_err
    b       .Lcsb_skip_sep

.Lcsb_parse_end:
    cbz     w24, .Lcsb_einval
    cbz     w22, .Lcsb_ok
    bl      .Lcsb_flush_sub
    cmp     x0, #0
    b.lt    .Lcsb_ret_err

.Lcsb_ok:
    cmp     w21, #0
    ldr     w9, [x19, #CTX_CACHE_PINNED_CNT]
    uxtw    x9, w9
    csel    x0, x9, x23, ne
    b       .Lcsb_exit

.Lcsb_einval:
    // Flush any uncommitted partial batch so installed keys have valid disk data and transient pins clear
    cbz     w22, .Lcsb_ret_einval
    bl      .Lcsb_flush_sub
.Lcsb_ret_einval:
    mov     x0, #-22
    b       .Lcsb_exit

.Lcsb_ret_err:
    b       .Lcsb_exit

// Internal local subroutine: flushes w22 queued requests at caller's [sp+112] and clears transient pins
.Lcsb_flush_sub:
    str     x30, [sp, #88]
    mov     x0, x19
    add     x1, sp, #112
    mov     w2, w22
    bl      uring_read_batch
    ldr     x7, [x19, #CTX_CACHE_NODES_PTR]
    add     x9, sp, #880
    mov     w10, #0
.Lcsb_unpin_b:
    cmp     w10, w22
    b.hs    .Lcsb_flush_done
    ldr     w6, [x9, w10, uxtw #2]
    uxtw    x8, w6
    add     x8, x7, x8, lsl #5
    ldr     w11, [x8, #CNODE_PINNED]
    bic     w11, w11, #CNODE_PIN_TRANSIENT
    str     w11, [x8, #CNODE_PINNED]
    add     w10, w10, #1
    b       .Lcsb_unpin_b
.Lcsb_flush_done:
    mov     w22, #0
    ldr     x30, [sp, #88]
    ret

.Lcsb_exit:
    ldr     x30,      [sp, #80]
    ldp     x27, x28, [sp, #64]
    ldp     x25, x26, [sp, #48]
    ldp     x23, x24, [sp, #32]
    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp, #0]
    add     sp, sp, #1008
    ret
