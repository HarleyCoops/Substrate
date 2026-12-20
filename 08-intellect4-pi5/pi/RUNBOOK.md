# Gate 3 On-Pi Runbook: INTELLECT-4 ARM64 Assembly Engine

This runbook executes the handwritten ARMv8.2-A (`NEON` + `dotprod`, freestanding static ELF, zero `libc`) inference engine on an offline Raspberry Pi 5 (16 GB RAM, 4x Cortex-A76, 1 TB external NVMe, Linux AArch64) and verifies greedy token-ID agreement and MoE route agreement against the pinned `llama.cpp` reference oracle (`165d8a2fefaffe02335ca2c98a225c6b1158b04a`).

Every numerical figure below is explicitly labeled as `measured` or `estimated`.

---

## 1. End-to-End Offline Staging and Execution Flow

```mermaid
flowchart LR
    HF["Large Host: INTELLECT-4-BF16"] --> CONV["store/convert_intellect4.py (I4-IQ1S-Q8 GGUF)"]
    CONV --> PACK["store/pack.py (.store)"]
    PACK --> VER["store/verify.py (SHA-256 check)"]
    VER --> NVME["1 TB External NVMe (/mnt/nvme/intellect4)"]
    NVME --> BUILD["Offline Pi 5: make all check + baseline/build.sh"]
    BUILD --> EXP["Offline Pi 5: pi/experiment.py"]
    EXP --> JSON["pi5-gate3-result.json + PASS token agreement"]
```

---

## 2. Step A (Connected Workstation, Not the Pi): Build and Verify the Store

Run these commands on a connected workstation with at least `300 GB` free NVMe space (`estimated`) before moving the external 1 TB NVMe SSD to the offline Raspberry Pi 5:

```bash
# 1. Stage pinned llama.cpp source tarball for offline compilation on the Pi
mkdir -p /mnt/nvme/intellect4/vendor
git clone https://github.com/ggml-org/llama.cpp.git /tmp/llama-src
git -C /tmp/llama-src checkout 165d8a2fefaffe02335ca2c98a225c6b1158b04a
tar -C /tmp -czf /mnt/nvme/intellect4/vendor/llama.cpp-165d8a2f.tar.gz \
    --transform 's,^llama-src,llama.cpp-165d8a2f,' llama-src

# 2. Convert PrimeIntellect/INTELLECT-4-BF16 to the I4-IQ1S-Q8 oracle GGUF
python3 08-intellect4-pi5/store/convert_intellect4.py \
    --hf-dir /path/to/INTELLECT-4-BF16 \
    --llama-dir /tmp/llama-src \
    --out-gguf /mnt/nvme/intellect4/intellect-4-i4-iq1s-q8.gguf

# 3. Stream-repack GGUF tensors byte-for-byte into 4 KiB-aligned SUBI4ST v1 .store
python3 08-intellect4-pi5/store/pack.py \
    --gguf /mnt/nvme/intellect4/intellect-4-i4-iq1s-q8.gguf \
    --out /mnt/nvme/intellect4/intellect-4-i4-iq1s-q8.store

# 4. Verify every tensor SHA-256 and 4 KiB extent alignment against the source GGUF
python3 08-intellect4-pi5/store/verify.py \
    --store /mnt/nvme/intellect4/intellect-4-i4-iq1s-q8.store \
    --gguf /mnt/nvme/intellect4/intellect-4-i4-iq1s-q8.gguf

# 5. Copy repository checkout onto the NVMe drive and unmount cleanly
rsync -a ./ /mnt/nvme/intellect4/Substrate/
sync
```

| Artifact on External 1 TB NVMe | Expected Size | Label |
|---|---|---|
| `intellect-4-i4-iq1s-q8.gguf` | `67.76 GB` (`63.11 GiB`) | `estimated` |
| `intellect-4-i4-iq1s-q8.store` (with 4 KiB alignment padding across 11,008 extents) | `67.81 GB` (`63.15 GiB`) | `estimated` |
| `vendor/llama.cpp-165d8a2f.tar.gz` | `26.4 MB` | `measured` |

---

## 3. 16 GB Raspberry Pi 5 Memory Budget

With `--cache-mib 6656` (`6.50 GiB`) and `--max-seq 2048` (`FP16` KV cache), the assembly engine operates inside a strict fixed RAM budget using `O_DIRECT` + `io_uring` so expert reads bypass the Linux page cache and never trigger swap thrashing:

| Resident Component | Footprint | Label |
|---|---|---|
| Header + JSON manifest + binary descriptor table (`mmap` read-only) | `12.5 MiB` | `estimated` |
| Shared tensors: embeddings, `output.weight`, 42x MLA/compressor/LID/mHC/router/shared-expert (`mmap` resident) | `4,393 MiB` (`4.29 GiB`) | `estimated` |
| Fixed-budget LRU routed-expert slab (`--cache-mib 6656`, `~1,134` cached `(layer, expert)` extents out of `10,752`) | `6,656 MiB` (`6.50 GiB`) | `estimated` (configured cap) |
| 3-tier KV cache (`SWA` + `CSA` + `HCA` + `LID`) + overlap/HCA compressor staging + scratch (`--max-seq 2048`) | `148 MiB` | `estimated` |
| Linux kernel, rootfs daemons, and Python `experiment.py` harness | `550 MiB` | `estimated` |
| **Total Peak Resident RAM on 16 GB (`16,384 MiB`) Pi 5** | **`11,760 MiB` (`11.48 GiB`)** | **`estimated`** |
| **Unallocated RAM Headroom (Zero Swap Target)** | **`4,624 MiB` (`4.52 GiB`)** | **`estimated`** |

---

## 4. Step B (On the Offline Raspberry Pi 5): Build and Run

Attach the external NVMe SSD at `/mnt/nvme`, confirm offline operation, build both the handwritten ARM64 assembly binary and the reference `i4-oracle` binary, and execute the single-command experiment:

```bash
cd /mnt/nvme/intellect4/Substrate

# 1. Assemble and statically link the freestanding ARMv8.2-A + dotprod engine
make -C 08-intellect4-pi5 clean all check
# Expected compile time: < 1 second (measured: 0.28 s on ARM64 Linux)

# 2. Build the CPU-only reference oracle (i4-oracle) from the staged offline tarball
I4_LLAMA_TARBALL=/mnt/nvme/intellect4/vendor/llama.cpp-165d8a2f.tar.gz \
I4_TARGETS=i4-oracle \
bash 08-intellect4-pi5/baseline/build.sh /mnt/nvme/intellect4/oracle-build
# Expected compile time on 4x Cortex-A76: 6 to 10 minutes (estimated)

# 3. Drop clean page cache (optional, requires sudo) for cold NVMe measurement, then run Gate 3
python3 08-intellect4-pi5/pi/experiment.py \
    --store /mnt/nvme/intellect4/intellect-4-i4-iq1s-q8.store \
    --gguf /mnt/nvme/intellect4/intellect-4-i4-iq1s-q8.gguf \
    --engine 08-intellect4-pi5/build/intellect4-pi5 \
    --oracle /mnt/nvme/intellect4/oracle-build/build/bin/i4-oracle \
    --cache-mib 6656 \
    --max-seq 2048 \
    --threads 4 \
    --out /mnt/nvme/intellect4/pi5-gate3-result.json
```

### Expected Terminal Output and Acceptance

When every prompt in the suite produces identical greedy token IDs to `i4-oracle` and NVMe KV save/load resume reproduces bit-identical tokens, `experiment.py` prints:

```text
PASS token agreement
PASS observed route agreement
```

Return `/mnt/nvme/intellect4/pi5-gate3-result.json` to the repository owner.

---

## 5. Expected On-Pi Wall-Clock Runtime

Each token step activates `8` routed experts per layer across `42` layers (`336` expert extents, `336 x 5.87 MiB = 1.97 GiB` worst-case cold reads `estimated`). The first `21` layers are token-ID hash-routed (`tid2eid`), allowing the engine to pre-stage known prompt token experts ahead of execution.

| NVMe Transport on Pi 5 | Cold Step Latency (0% Cache Hit) | Warm / Partial-Hit Step Latency (30-45% Hit) | Full 3-Prompt Suite + Oracle Run | Label |
|---|---|---|---|---|
| PCIe Gen 3 x1 (`~800 MB/s` `O_DIRECT`) | `2.6 - 3.4 s/tok` | `1.7 - 2.3 s/tok` | `12 - 20 minutes` | `estimated` |
| PCIe Gen 2 x1 (`~400 MB/s` `O_DIRECT`) | `5.0 - 6.5 s/tok` | `3.2 - 4.4 s/tok` | `22 - 35 minutes` | `estimated` |
| USB 3.0 UAS enclosure (`~320 MB/s`) | `6.2 - 8.0 s/tok` | `4.0 - 5.5 s/tok` | `28 - 45 minutes` | `estimated` |

---

## 6. How to Abort Cleanly

Press `Ctrl-C` (`SIGINT`) once in the terminal running `pi/experiment.py`.

1. `experiment.py`'s `finally` block terminates the `intellect4-pi5` socket server subprocess, closes all pipes, unlinks `/tmp/i4_pi5_*.sock`, and deletes any temporary `engine_resume.kv` snapshot.
2. Verify no background processes or stale sockets remain:
   ```bash
   pgrep -af 'intellect4-pi5|i4-oracle' || echo "clean"
   rm -f /tmp/i4_pi5_*.sock
   ```
3. Temporary per-run route logs live under `./session-i4-*/` in the working directory and can be removed with `rm -rf ./session-i4-*`.
