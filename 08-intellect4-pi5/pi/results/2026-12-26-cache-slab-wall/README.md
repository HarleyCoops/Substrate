# The 16 GB Cache-Slab Wall on Raspberry Pi 5
**Substrate · INTELLECT-4 · Track 2 Replay & Direction 3.1 Hardware Verification · 26 December 2026**

[Complete summary](summary.json) · [Completed hardware trials](trials.jsonl) · [Scaling benchmark script](track3_1_cache_scaling_pi5.py) · [Safe `io_uring` harness](track3_1_safe_uring_pi5.py)

This experiment answers the open question in [GPU-TRACE-EXPERIMENT.md](../../../agent/GPU-TRACE-EXPERIMENT.md): **can offline GPU traces or larger RAM expert slabs speed up `INTELLECT-4` (`67.91 GB` store) on a `16 GB` Raspberry Pi 5 without changing outputs?**

---

## 1. Track 2 Exact Replay of the 12 Held-Out Pi Tasks (`measured`)

After collecting `584` GPU sessions (`444,637` positions, `114,716,346` expert selections, `74.14%` pass rate) across the `48` training/validation families and freezing `frozen_policy_C_D.json` (`SHA-256 b65cbd0d5842c0dd5ccb9396fb293cb86e971494d4f2a3956b20f757326e09a9`), we validated `Pi5CacheSimulator(slots=394, prefill_batch=64)` against all `12 / 12` hardware Condition A Pi runs (`2,806,782` selections). The simulator reproduced every single task to **`0` blocks and `0` bytes** (`all_12_tasks_exact_0_block_hw_match = true` `measured`).

Replaying Conditions `A`, `B`, `C`, and `D` at `2 GiB` (`394` slots) on the `12` held-out Pi tasks falsified the offline GPU-trace prefetch hypothesis at `2 GiB`:

| Condition (`2 GiB`, `394` slots, boundaries-only) | Demand hit rate | Total engine reads | Delta vs Condition A | Prefetch useful rate |
|---|---:|---:|---:|---:|
| **A** (LRU baseline, no steering) | `43.31%` (`measured`) | `7.8717 TiB` (`measured`) | `0.00%` | `0.0%` |
| **B** (Online behavioral residency) | `45.76%` (`measured`) | **`7.5454 TiB`** (`measured`) | **`-4.15%`** | `46.3%` |
| **C** (Offline global pin) | `44.82%` (`measured`) | `7.6711 TiB` (`measured`) | `-2.55%` | `26.6%` |
| **D** (Offline context prefetch + short pin) | `44.54%` (`measured`) | `7.7192 TiB` (`measured`) | `-1.94%` | `64.0%` |

- Enabling pre-prefill `L0..2` hash lookahead under `prefill_batch = 64` wasted `+17,629` extra reads (`+91.4 GiB`, `0` hits) across `B/C/D` because `batch=64` prefill already deduplicates layer-by-layer (`measured`).
- Although `Condition D` achieved `5.25x` more used prefetches than `C` (`2,349` vs `447`, `64.0%` useful rate), short-horizon pinning hurt LRU eviction more than prefetching saved.
- By contrast, simulator RAM scaling alone (plain LRU, Condition A) cut logical expert reads nearly in half: `7.8717 TiB` (`2 GiB`, `43.31%` hit) -> `4.5237 TiB` (`8 GiB`, `67.42%` hit) -> `3.9653 TiB` (`10 GiB`, `71.44%` hit, `-49.63%` logical bytes `estimated` before hardware verification).

---

## 2. Direction 3.1 Hardware Verification: The `7.48 GiB` Shared-Weight Page-Cache Wall (`measured`)

Testing RAM slab scaling directly on the physical Raspberry Pi 5 (`16,210 MiB` RAM, `wa-pi5`, exact `103`-token `multiply(17, 23)` prompt + `46` decode tokens, `--prefill-batch 64 --kv-f32 --io-mode pread --max-seq 256`) revealed a physical operating-system wall that a logical cache simulator cannot see:

| Trial (`--prefill-batch 64`, `n=46`) | Slots | Prompt (`s`) | Gen (`s`) | Decode (`s/tok`) | Slab hit rate | Logical reads (`GiB`) | Physical NVMe (`GiB`) | Overhead (`GiB`) | `0`-byte parity |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `b64_n46_c2048m_pread` (`2048 MiB`) | `394` | `378.34` (`measured`) | `233.54` (`measured`) | **`5.19`** (`measured`) | `60.71%` (`measured`) | `76.01` (`measured`) | **`85.59`** (`measured`) | `+9.58` | `True` |
| `b64_n46_c6144m_pread` (`6144 MiB`) | `1,184` | `401.19` (`measured`) | `884.68` (`measured`) | **`19.66` (`3.79x` slower)** (`measured`) | `69.91%` (`measured`) | `58.20` (`-23.4%`) (`measured`) | **`397.18` (`4.64x`)** (`measured`) | **`+338.98`** | `True` |
| `b64_n46_c8192m_pread` (`8192 MiB`) | `1,579` | — | — | Aborted (`~5 min`) | — | — | — | Only `33.81%` shared mmap resident | — |

Both completed trials produced byte-identical dumped logits (`SHA-256 28457967f69b5bc139ae8e7cf09f6e6869ededf7244db16d1fca346dc1ab1f70`), byte-identical routing traces (`0aae06a2276766326fb6341d416d1cc4a94e452dc45515a4f95e6ce31d0c61e4`), and identical `46` generated token IDs (`measured`).

### Root cause from `/proc/PID/maps` and `smaps_rollup` (`measured`)

1. **`intellect4-pi5` mmaps `8,034,746,368` B (`7,662.53 MiB` = `7.4829 GiB`) of shared weights** (embeddings, attention projections, dense shared experts, norms, LM head) and sweeps all `7.48 GiB` on every single decode token (`measured`).
2. Because shared weights live in file-backed Linux page cache while `--cache-mib` allocates anonymous RAM (`Pss_Anon`), any configuration where `Non-evictable RAM + Expert Slab + 7.483 GiB > 16.21 GiB` forces Linux to evict the shared-weight pages and re-fault gigabytes of shared tensors from NVMe on every token.
3. At `6144 MiB` with `~5.06 GiB` of desktop/agent processes resident (`MemAvailable_idle = 11,192 MiB`), logical expert reads fell by `17.81 GiB` (`76.01 -> 58.20 GiB`), **yet physical NVMe reads jumped by `+311.59 GiB` (`85.59 -> 397.18 GiB`, `4.64x`)** and decode latency degraded `3.79x` (`5.19 -> 19.66 s/tok` `measured`).
4. At `8192 MiB`, `/proc/PID/smaps_rollup` confirmed `Pss_Anon = 8,218.7 MiB` while `Pss_File = 2,590.6 MiB` — leaving only **`33.81%`** of the `7.48 GiB` shared weights in RAM — so the trial was aborted early to avoid unnecessary NVMe wear (`measured`).

### Safe operating law on a `16 GB` Raspberry Pi 5

$$\text{Slab}_{\text{safe}} \le \text{MemAvailable}_{\text{idle}} - 7.483\,\text{GiB}_{\text{shared}} - \text{Headroom}$$

- **With active desktop/agent apps (`~5–7 GiB` non-evictable):** stay at **`--cache-mib 2048`** (`5.19 s/tok`, `85.59 GiB` NVMe `measured`).
- **Headless Pi 5 (`MemAvailable_idle >= 14.5 GiB`):** the physical ceiling before shared-weight thrashing is **`~6.5 GiB`** (not `10 GiB`), paired with `--io-mode uring` (`O_DIRECT`) so expert reads do not pollute the page cache holding the `7.48 GiB` shared weights.
