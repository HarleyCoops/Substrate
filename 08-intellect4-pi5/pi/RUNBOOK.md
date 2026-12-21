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

Run these commands on a connected workstation with room for the source and intermediate on the host. Each BF16 copy takes about `569 GB` (`estimated`). Allow at least `1.3 TB` (`estimated`) for the checkpoint, intermediate and outputs combined. The external target disk only needs the final artifacts and offline dependencies.

Install the pinned converter's Python dependencies on the host. Supply a calibration importance matrix for this model through `I4_IMATRIX`. The pinned quantizer requires calibration for the low-bit expert tensors. The conversion-only path omits `--oracle-out`, `--quantize-bin` and `--imatrix`. It can produce the intermediate for calibration. Full checkpoint quantization and Pi inference are pending verification.

```bash
# 1. Stage pinned llama.cpp source tarball for offline compilation on the Pi
mkdir -p /mnt/nvme/intellect4/vendor
git clone https://github.com/ggml-org/llama.cpp.git /tmp/llama-src
git -C /tmp/llama-src checkout 165d8a2fefaffe02335ca2c98a225c6b1158b04a
git -C /tmp/llama-src archive --format=tar.gz --prefix=llama-src/ \
    -o /mnt/nvme/intellect4/vendor/llama.cpp-165d8a2f.tar.gz HEAD
cmake -S /tmp/llama-src -B /tmp/llama-build -DGGML_CUDA=OFF
cmake --build /tmp/llama-build --target llama-quantize -j4

# 2. Convert PrimeIntellect/INTELLECT-4-BF16 to the I4-IQ1S-Q8 oracle GGUF
python3 08-intellect4-pi5/store/convert_intellect4.py \
    --hf-dir /path/to/INTELLECT-4-BF16 \
    --llama-cpp /tmp/llama-src \
    --bf16-out /path/to/large-host/intellect4-bf16.gguf \
    --quantize-bin /tmp/llama-build/bin/llama-quantize \
    --imatrix "${I4_IMATRIX:?Set I4_IMATRIX to the model calibration matrix}" \
    --oracle-out /mnt/nvme/intellect4/intellect-4-i4-iq1s-q8.gguf

# 3. Stream-repack GGUF tensors byte-for-byte into 4 KiB-aligned SUBI4ST v1 .store
python3 08-intellect4-pi5/store/pack.py \
    --gguf /mnt/nvme/intellect4/intellect-4-i4-iq1s-q8.gguf \
    --output /mnt/nvme/intellect4/intellect-4-i4-iq1s-q8.store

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

---

### Optional converter smoke test

On the conversion host, use the tokenizer directory staged by [the agent runbook](../agent/RUNBOOK.md). This checks the pinned converter on synthetic tensors without downloading model weights or running quantization.

```bash
python3 08-intellect4-pi5/tests/check_converter.py \
    --llama-cpp /tmp/llama-src --tokenizer /mnt/nvme/intellect4/tokenizer
```

## 3. 16 GB Raspberry Pi 5 Memory Budget

Use [the planned memory budget](../PLAN.md) as an estimate. The resident shared trunk alone is about `6.85 GiB` (`estimated`). Start with `--cache-mib 5120` (`5 GiB` `estimated` slab), monitor available memory and swap, and adjust after measuring on the device. The reference oracle and assembly engine run separately.

---

## 4. Step B (On the Offline Raspberry Pi 5): Build and Run

Attach the external NVMe SSD at `/mnt/nvme`, confirm offline operation, build both the handwritten ARM64 assembly binary and the reference `i4-oracle` binary, and execute the single-command experiment:

```bash
cd /mnt/nvme/intellect4/Substrate

# 1. Assemble and statically link the freestanding ARMv8.2-A + dotprod engine
make -C 08-intellect4-pi5 clean all check
# Expected compile time: < 1 second (measured: 0.28 s on ARM64 Linux)

# 2. Build the CPU-only reference oracle (i4-oracle) from the staged offline tarball
I4_LLAMA_SRC=/mnt/nvme/intellect4/vendor/llama.cpp-165d8a2f.tar.gz \
I4_TARGETS=i4-oracle \
bash 08-intellect4-pi5/baseline/build.sh /mnt/nvme/intellect4/oracle-build
# Expected compile time on 4x Cortex-A76: 6 to 10 minutes (estimated)

# 3. Drop clean page cache (optional, requires sudo) for cold NVMe measurement, then run Gate 3
python3 08-intellect4-pi5/pi/experiment.py \
    --store /mnt/nvme/intellect4/intellect-4-i4-iq1s-q8.store \
    --gguf /mnt/nvme/intellect4/intellect-4-i4-iq1s-q8.gguf \
    --engine 08-intellect4-pi5/build/intellect4-pi5 \
    --oracle /mnt/nvme/intellect4/oracle-build/i4-oracle \
    --cache-mib 5120 \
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

### Compare prompt batching on the CPU

The engine, `pi/experiment.py` and `agent/prime_pi5.py` accept `--prefill-batch 1` through `64`. The default is 1. Start with 16 or 32 on a separate test session. The agent checks an explicit setting against the daemon's `STATS` when attaching to an existing socket. Changing the setting requires a new engine process.

At 32, the engine advances up to 32 known prompt positions through one layer before moving to the next layer. Nearby positions can reuse the same expert blocks in the existing LRU. Each layer still processes positions in order, with the same attention, routing and expert accumulation for each position. Decode remains one token at a time. This targets prompt processing and tool-result ingestion.

Each position needs four F32 residual streams and room for one route row per layer. The engine reuses the remaining scratch buffers. Multi-position chunks skip the engine's serial hash lookahead. Route CSV rows arrive after each chunk in the original token order. A larger batch can delay live route updates. Pinned slots, the prompt's expert overlap and the available cache all affect reuse.

For an engine-only comparison, run from `08-intellect4-pi5` with `STORE` set to the local store path and `TOKENS` to a fixed comma-separated prompt of 64 to 256 valid token IDs. This example measures prefill with one greedy sample and no further decode steps. It uses a fresh directory so each route file starts empty.

```bash
set -eu
out=$(mktemp -d)
for batch in 1 16 32 64; do
    build/intellect4-pi5 --store "${STORE:?}" --tokens "${TOKENS:?}" -n 1 \
        --kv-f32 --cache-mib 2048 --max-seq 256 --io-mode pread \
        --prefill-batch "$batch" --dump-logits "$out/$batch.f32" \
        --routes "$out/$batch.csv" --save-kv "$out/$batch.kv" > "$out/$batch.json"
    for ext in f32 csv kv; do
        cmp "$out/1.$ext" "$out/$batch.$ext"
    done
    cat "$out/$batch.json"
done
```

Confirm identical generated IDs and successful byte comparisons before comparing `prompt_ns` and `cache_bytes_read`. Repeat with the order reversed to check page-cache effects. The byte counter includes hash prefetches and measures requests to the expert store. Use the device counters from `pi/experiment.py` for physical NVMe reads. Omit the flag or set it to 1 for serial prefill. No store or KV snapshot conversion is required.

#### Synthetic regression measurements

The four-layer fixture in `tests/test_parity.py` uses seed `20260417`, a 1 MiB expert cache, a 256-position context, `pread` and four greedy samples. The following counters include prompt and decode under Cortex-A76 QEMU. They describe logical expert traffic on this fixture. Full-model wall time on Pi hardware remains unmeasured for this change.

| KV | Prompt tokens | Batch | Serial bytes | Batched bytes |
|---|---:|---:|---:|---:|
| F16 | 19 | 8 | 11,309,056 | 8,515,584 |
| F32 | 129 | 64 | 65,015,808 | 7,884,800 |

The two schedules produced identical token IDs, prompt logits, route CSVs and KV snapshots. The separate [x86-64 oracle discrepancy](../REPORT.md#additional-parity-checks) on `prompt_swa_9` reproduced at batch 1 and 16 with both KV precisions. The engine chose 81 and the oracle chose 466 for the second generated token.

### Replaying the four-layer pilot

The [pilot](../../README.md#intellect-4-on-raspberry-pi-5) uses a 2 GiB expert cache, 256 context positions and `pread`. The `--pilot-suite` option selects F32 KV for both the engine and oracle. Ordinary runs keep the original F16 default. Neither setting changes the weight files. F32 takes twice the storage per KV element. Check memory and swap before extending the context.

After building the binaries above, set `PILOT` to the directory containing the verified four-layer files. Run each suite in a fresh directory on NVMe. Each comparison writes its JSON report before returning a failure on token or KV restore disagreement.

```bash
export PILOT=/mnt/nvme/intellect4/PILOT-ONLY-4L
export I4_ORACLE_BIN=/mnt/nvme/intellect4/oracle-build/i4-oracle
gate="$PWD/08-intellect4-pi5"
run=$(mktemp -d "$PILOT/replay.XXXXXXXX") || exit 1
(
  cd "$run" || exit 1
  status=0
  for precision in f32 f16; do
    for suite in short replay default; do
      python3 "$gate/pi/experiment.py" --pilot-suite "$suite" --kv-type "$precision" \
        --store "$PILOT/PILOT-ONLY-4L.store" --gguf "$PILOT/PILOT-ONLY-4L.gguf" \
        --engine "$gate/build/intellect4-pi5" --oracle "$I4_ORACLE_BIN" \
        --cache-mib 2048 --max-seq 256 --threads 4 --io-mode pread \
        --out "$precision-$suite.json" || status=1
    done
  done
  exit "$status"
)
```

Check `engine.kv_bits_reported` (32 or 16) against `oracle.kv_type`. An older engine reports no precision, so rebuild it for verification. The `replay` suite holds the first 11 tokens fixed. Compare `matching_expert_sets` with `total_expert_sets` and inspect `same_tokens` separately. Later positions in free generation can have different histories after the first differing token. Use `--kv-type f16` to restore the pilot’s original precision.

---

## 5. Expected On-Pi Wall-Clock Runtime

The frozen configuration specifies `6` routed experts per layer across `43` layers and `3` hash-routed layers (all `measured`). The all-miss read volume is `258 × 5,439,488 = 1,403,387,904 bytes` (`estimated`). At `800 MB/s` (`estimated`), cold expert I/O alone would take `1.75 s/token` (`estimated`). Record actual elapsed time, device traffic and slab hits on the Pi.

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
