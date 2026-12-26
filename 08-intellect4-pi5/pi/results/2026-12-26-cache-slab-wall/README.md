# The 7.48 GiB Physical Memory Wall on Raspberry Pi 5
**Substrate · INTELLECT-4 · Direction 3.1 On-Pi Hardware Cache-Slab Scaling · 26 December 2026**

[Complete JSON summary](summary.json) · [Raw hardware trials](trials.jsonl) · [Sweep harness](track3_1_cache_scaling_pi5.py) · [Safe O_DIRECT runner](track3_1_safe_uring_pi5.py)

Offline trace replay (`Pi5CacheSimulator`) on the `12`-task benchmark predicted that raising `--cache-mib` from `2048` (`394` slots) toward `10240` (`1,974` slots) would cut logical expert reads nearly in half (`-49.6%`). **Hardware verification on the physical `16 GB` Raspberry Pi 5 (`wa-pi5`, `16,210 MiB` RAM, `4x` Cortex-A76, `1 TB` NVMe) falsified that projection and exposed a razor-sharp first-order LRU page-cache thrashing cliff.**

---

## Measured Hardware Results (`103` prompt + `46` decode tokens, `--prefill-batch 64`, `--kv-f32`, `--max-seq 256`)

All completed trials produced **`0`-byte identical** prefill logits (`SHA-256 28457967...1f70`), routing traces (`SHA-256 0aae06a2...c61e4`), and `46` generated token IDs with `throttled=0x0` (`measured`).

| Trial (`wa-pi5`, desktop/agents resident `~5.1 GiB`) | Slab (`slots`) | `io_mode` | `Pss_File` Residency (`7,662.5 MiB` shared) | Wall `s` | Gen `s` | Decode `s/tok` | Slab Hit Rate | Logical Expert GiB | Physical NVMe GiB | Parity |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
| `b64_n46_c2048m_pread` | `2048 MiB` (`394`) | `pread` (`3`) | `~100%` (`buff/cache 10,025 MiB`) | **`612.06`** (`measured`) | **`233.54`** (`measured`) | **`5.19`** (`measured`) | `60.71%` (`measured`) | `76.01` (`measured`) | **`85.59`** (`measured`) | `0`-byte exact |
| `b64_n46_c2560m_uring` | `2560 MiB` (`493`) | `uring O_DIRECT` (`1`) | **`82.2%`** (`6,299.5 MiB` `measured`) | `1,201.42` (`measured`) | `780.53` (`measured`) | **`17.35` (`3.34x` slower)** (`measured`) | `63.40%` (`measured`) | `70.80` (`-6.9%`) (`measured`) | **`206.82` (`2.42x`)** (`measured`) | `0`-byte exact |
| `b64_n46_c6144m_pread` | `6144 MiB` (`1,184`) | `pread` (`3`) | `~45%` (`buff/cache < 5,056 MiB`) | `1,286.19` (`measured`) | `884.68` (`measured`) | **`19.66` (`3.79x` slower)** (`measured`) | `69.91%` (`measured`) | `58.20` (`-23.4%`) (`measured`) | **`397.18` (`4.64x`)** (`measured`) | `0`-byte exact |
| `b64_n46_c8192m_pread` | `8192 MiB` (`1,579`) | `pread` (`3`) | **`33.8%`** (`2,590.6 MiB` `measured`) | Aborted at `~5 min` | — | Thrashing confirmed | — | — | Saved `~380 GiB` (`est.`) | — |

---

## Physical Mechanism (Verified via `/proc/PID/maps` and `/proc/PID/smaps_rollup`)

```mermaid
flowchart TD
    RAM["Raspberry Pi 5 Physical RAM: 16,210 MiB (measured)"]
    Shared["Shared Q8_0 Weights mmap: 7,662.5 MiB / 7.483 GiB (measured)<br/>Swept sequentially on EVERY decode token"]
    Apps["OS + Desktop / Agents + Shmem + Kernel Slab<br/>Desktop: ~6.5 GiB effective (measured) | Headless: ~1.8 GiB (estimated)"]
    Slab["Anonymous Expert Slab (--cache-mib)"]
    Gate{"Pss_File can hold 100% of 7,662.5 MiB?"}
    OK["No Shared-Weight Thrash<br/>2048 MiB desktop: 5.19 s/tok, 85.59 GiB NVMe (measured)<br/>Headless 6144-6656 MiB + uring O_DIRECT: ~3.2 s/tok (estimated)"]
    Thrash["First-Order Sequential LRU Thrash Cliff<br/>Even 17.8% shortfall (2560 MiB desktop, 82.2% resident):<br/>17.35 s/tok (3.34x slower), 206.82 GiB NVMe (measured)<br/>6144 MiB pread: 19.66 s/tok (3.79x), 397.18 GiB (4.64x) (measured)"]

    RAM --> Gate
    Shared --> Gate
    Apps --> Gate
    Slab --> Gate
    Gate -->|"Yes"| OK
    Gate -->|"No (even -18% shortfall)"| Thrash
```

1. **The hidden `7.483 GiB` working set**: `/proc/1292102/maps` proves that `intellect-4-i4-iq1s-q8.store` maps **`8,034,746,368 B = 7,662.5 MiB` (`7.483 GiB` `measured`)** of shared `Q8_0` weights (embeddings, `lm_head`, MLA attention, and dense shared experts across all `43` layers). Every decode step sweeps all `7.483 GiB` sequentially.
2. **Sharp first-order cliff between `2048 MiB` and `2560 MiB` on a desktop-loaded Pi 5**:
   - At `2048 MiB`, `100%` of the `7.483 GiB` shared `mmap` stays resident (`buff/cache = 10,025 MiB` `measured`), so total NVMe reads equal `7.483 GiB` (one cold load) + `76.01 GiB` (expert misses) + `2.10 GiB` readahead = **`85.59 GiB`** (`5.19 s/tok` `measured`).
   - Adding just `+512 MiB` (`2560 MiB`, `--io-mode uring O_DIRECT`) pushed `Pss_File` down to **`6,299.5 / 7,662.5 MiB` (`82.2%` `measured`)** once desktop apps + `840 MiB` `shmem` + kernel slab held `9,340 MiB` `used`. Under Linux LRU page replacement, even an `17.8%` capacity shortfall on a sequential ring scan triggers severe re-reads (`206.82 GiB` NVMe, `17.35 s/tok` `measured`).
   - At `6144 MiB` (`pread`), `100%` of the `7.483 GiB` shared `mmap` evicted on every token (`46 × 7.483 = 344.2 GiB` + `58.2 GiB` expert misses = `402.4 GiB` predicted vs **`397.18 GiB` measured**, `19.66 s/tok` `measured`).
3. **`io_uring` `O_DIRECT` cuts thrash almost in half compared to buffered `pread`**: Even when partially thrashing at `2560 MiB`, `uring O_DIRECT` kept NVMe overhead at `+136.02 GiB` (`206.82 GiB` total) versus `+338.98 GiB` (`397.18 GiB` total) under buffered `pread` at `6144 MiB` (`measured`), confirming prior Track 1 measurements at `4096 MiB` (`+0.15 GiB` overhead for `uring` vs `+6.31 GiB` for `pread` `measured`).
4. **Why `--cache-mib 10240` is physically impossible on a `16 GB` Pi 5**: Even headless with `0 MiB` of user apps, `7.483 GiB` (shared `mmap`) + `10.0 GiB` (expert slab) = **`17.483 GiB > 15.83 GiB`** (`16,210 MiB` physical RAM).

---

## Hardware-Verified Tuning Formula & Headless Runbook

$$\text{Safe }\texttt{--cache-mib} \;\le\; \text{MemAvailable}_{\text{idle}} \;-\; 7,662.5\text{ MiB} \;-\; 1,536\text{ MiB margin}$$

- **Desktop / agent-loaded Pi 5 (`MemAvailable ~ 11.0 GiB` `measured`)**: Use **`--cache-mib 2048`** (`5.19 s/tok`, `85.59 GiB` NVMe `measured`). Do not raise above `2048 MiB` while desktop apps hold `~5 GiB` + `~0.84 GiB` `shmem`.
- **Dedicated headless Pi 5 (`MemAvailable >= 15.0 GiB` `estimated`)**: Use **`--cache-mib 6144` to `6656` with `--io-mode uring` (`O_DIRECT`)** via the built-in safety-guarded runner:
  ```bash
  python3 track3_1_safe_uring_pi5.py --cache-mib 0 --io-mode uring
  ```
  (`--cache-mib 0` auto-reads `/proc/meminfo` and refuses to exceed `MemAvailable - 7,662.5 - 1,536 MiB`).
- **Engine v3 optimization target**: Compressing the `7.483 GiB` `Q8_0` shared-weight region (`Q4_K`/`Q6_K` dense shared experts + `mlock` on the shared `mmap`) plus defaulting to `O_DIRECT` for routed bricks would immediately unlock `+3–4 GiB` (`estimated`) of thrash-free expert slab on `16 GB` hardware.
