# Gate 1 Runbook: Demand-Paged `llama.cpp` Baseline on Raspberry Pi 5

This runbook measures the reference CPU-only `llama.cpp` (`165d8a2fefaffe02335ca2c98a225c6b1158b04a`) baseline on an offline 16 GB Raspberry Pi 5 with a 1 TB external PCIe NVMe SSD. All numbers below are explicitly labeled `measured` or `estimated`.

---

## 1. Prerequisites and Offline Staging (Run on a Networked Staging Machine)

Mount the Pi's 1 TB ext4 NVMe volume on a networked machine (for example at `/mnt/pi-nvme`) and stage three items:

1. **This repository branch** (`pi5-v2-intellect4`):
   ```bash
   git clone -b pi5-v2-intellect4 https://github.com/HarleyCoops/Substrate.git /mnt/pi-nvme/Substrate
   ```
2. **Pinned `llama.cpp` offline source archive** (`165d8a2fefaffe02335ca2c98a225c6b1158b04a`):
   ```bash
   mkdir -p /mnt/pi-nvme/Substrate/08-intellect4-pi5/baseline/vendor
   curl -fL https://github.com/ggml-org/llama.cpp/archive/165d8a2fefaffe02335ca2c98a225c6b1158b04a.tar.gz \
     -o /mnt/pi-nvme/Substrate/08-intellect4-pi5/baseline/vendor/llama.cpp-165d8a2f.tar.gz
   ```
3. **Smallest complete `DeepSeek-V4-Flash` GGUF**:
   - **Default target**: `AtomicChat/DeepSeek-V4-Flash-0731-GGUF` (`AD-IQ1_M`, 4 shards, `70.24 GB` total `measured`, `1,328` tensors across all 43 trunk layers `measured`):
     ```bash
     hf download AtomicChat/DeepSeek-V4-Flash-0731-GGUF \
       --include "DeepSeek-V4-Flash-0731-AD-IQ1_M-*.gguf" \
       --local-dir /mnt/pi-nvme/models/AtomicChat-AD-IQ1_M
     ```
   - **Supported alternatives** (pass shard 1 or single file as argument 1 to `run.sh`):
     - `unsloth/DeepSeek-V4-Flash-0731-GGUF` (`UD-IQ1_S`, 2 shards, `82.54 GB` `measured`).
     - `antirez/deepseek-v4-gguf` (`deepseek-v4-flash-IQ2XXS.gguf`, single file, `86.72 GB` `measured`).
   - Do **not** use `persadian/DeepSeek-V4-Flash-IQ1_S-XL` (`61.54 GB` `measured`): binary GGUF header verification confirmed it terminates at layer 34 (`1,088` tensors `measured`, missing layers 35 through 42) and cannot load.

Ensure the Pi 5 OS (`Debian Bookworm / Trixie AArch64`) has `build-essential`, `cmake`, and `python3` installed before disconnecting network interfaces, and enable PCIe Gen 3 x1 (`8.0 GT/s`) in `/boot/firmware/config.txt` if supported by the NVMe HAT:

```ini
dtparam=pciex1
dtparam=pciex1_gen=3
```

---

## 2. Single-Command Execution on the Offline Raspberry Pi 5

Attach the 1 TB NVMe to the offline Raspberry Pi 5 (assumed mounted at `/mnt/nvme`). Optional cold-cache reset before the run:

```bash
sudo sync && echo 3 | sudo tee /proc/sys/vm/drop_caches
```

Run the single command below as a regular user (no `root` required):

```bash
bash /mnt/nvme/Substrate/08-intellect4-pi5/baseline/run.sh \
  /mnt/nvme/models/AtomicChat-AD-IQ1_M/DeepSeek-V4-Flash-0731-AD-IQ1_M-00001-of-00004.gguf \
  /mnt/nvme/baseline.json
```

What this single command does:
1. If `08-intellect4-pi5/baseline/build/llama-server` does not exist yet, invokes `baseline/build.sh` using the staged `./vendor/llama.cpp-165d8a2f.tar.gz` archive (`-DGGML_NATIVE=OFF -DGGML_CPU_ARM_ARCH=armv8.2-a+dotprod`, CPU only, no OpenMP/GPU/KleidiAI/network).
2. Launches `llama-server` bound only to `127.0.0.1` with `--load-mode mmap --no-repack --no-warmup --fit off -ngl 0` and `I4_NO_PREFETCH=1` (disabling `llama_model_loader::init_mappings` full-file `MADV_WILLNEED` prefetch).
3. Evaluates the fixed greedy prompt (`temperature = 0.0`, `n_predict = 8` tokens) while sampling `/proc/<pid>/stat` (`majflt`), `/proc/<pid>/status` (`VmHWM`, `VmSwap`), `/proc/meminfo`, `/proc/diskstats` on the backing NVMe block device, and PCIe link speed/width from `/sys`.
4. Terminates `llama-server` cleanly and writes one self-contained JSON report to `/mnt/nvme/baseline.json`.

Return **only** `/mnt/nvme/baseline.json`.

---

## 3. Expected Run Time (All Values Estimated)

| Phase | PCIe Gen 3 x1 (~800 MB/s read, `estimated`) | PCIe Gen 2 x1 (~420 MB/s read, `estimated`) | Notes |
|---|---|---|---|
| One-time `llama.cpp` C++ build (`build.sh`, `-j 4`) | 6 to 10 min (`estimated`) | 6 to 10 min (`estimated`) | Skipped automatically on subsequent runs |
| Demand-paged `mmap` startup (`I4_NO_PREFETCH=1`) | 5 to 25 s (`estimated`) | 8 to 40 s (`estimated`) | Metadata + small eager buffers only |
| Prompt prefill (~30 tokens, 43 layers, 6 of 256 experts/tok) | 45 to 120 s (`estimated`, ~1.5 to 4.0 s/tok) | 85 to 220 s (`estimated`, ~2.8 to 7.3 s/tok) | Batched prompt touches ~75 to 110 distinct experts/layer (`estimated`) |
| Greedy decode (`8` tokens, `7` decode steps) | 25 to 75 s (`estimated`, ~3.5 to 10.5 s/tok) | 45 to 140 s (`estimated`, ~6.5 to 20.0 s/tok) | Linux page cache thrashes across the 70.24 GB file in 16 GB RAM (`estimated`) |
| **Total wall time (first run including build)** | **8 to 14 min (`estimated`)** | **10 to 17 min (`estimated`)** | **Subsequent runs: ~1.5 to 4.5 min (`estimated`)** |

---

## 4. How to Abort Cleanly

1. **Interactive terminal**: Press `Ctrl-C` (`SIGINT`) once. `measure.py` traps `SIGINT` and `SIGTERM`, immediately sends `SIGTERM` to the child `llama-server` process, waits up to 5 seconds, escalates to `SIGKILL` if needed, and unmaps the 70.24 GB file cleanly.
2. **Background / SSH / headless**: Send `SIGTERM` to `measure.py`:
   ```bash
   pkill -TERM -f "08-intellect4-pi5/baseline/measure.py"
   ```
3. **Verify zero lingering processes or swap pressure**:
   ```bash
   pgrep -af "llama-server|i4-oracle" || echo "clean"
   free -h
   ```
