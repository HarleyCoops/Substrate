# Gate 4 On-Pi Runbook: Offline Prime Agent, `renderers` Bridge, and Closed-Loop Brick Residency

Target hardware: air-gapped Raspberry Pi 5 (`16 GB` LPDDR4X RAM, `4x` Cortex-A76 ARMv8.2-A + NEON + `dotprod`, `1 TB` external PCIe NVMe SSD mounted at `/mnt/nvme`, Linux AArch64, no GPU, no network).

Every numeric figure in this runbook is explicitly labeled `measured` or `estimated`.

## 1. End-to-End Offline Architecture

```mermaid
flowchart LR
    User["User Terminal / Script"] --> CLI["agent/prime_pi5.py (HF_HUB_OFFLINE=1)"]
    CLI --> Bridge["agent/renderer_bridge.py (PrimeIntellect renderers)"]
    CLI --> Tools["Offline RLM Tools (python_exec, read_file, list_dir, git_log, multiply)"]
    CLI --> Harness["agent/residency_harness.py (256 / 65536 Dual-Horizon Scorer)"]
    Bridge -->|"GEN 1 / STATS / SAVE_KV / LOAD_KV (AF_UNIX)"| Engine["build/intellect4-pi5 (Freestanding ARM64 Assembly)"]
    Harness -->|"WARM / PIN / UNPIN_ALL (AF_UNIX)"| Engine
    Engine -->|"io_uring O_DIRECT"| Store["/mnt/nvme/intellect4/intellect4-iq1s.store"]
    Engine -->|"SAVE_KV / LOAD_KV"| KV["/mnt/nvme/intellect4/kv-sessions/"]
    Engine -->|"--routes CSV"| Routes["session/routes.csv"]
    Routes --> Harness
    CLI --> Telemetry["session/phases.jsonl + summary.json"]
    Telemetry --> Plates["agent/plot_plates.py -> 300 DPI PNGs"]
```

## 2. Closed-Loop Turn & Tool Overlap Sequence

```mermaid
sequenceDiagram
    participant U as User / REPL
    participant P as prime_pi5.py
    participant H as residency_harness.py
    participant E as build/intellect4-pi5 (ARM64)
    participant T as Offline RLM Tool

    U->>P: Enter prompt
    P->>E: STATS (query pos=cur_pos)
    P->>E: LOAD_KV (if pos==0 and system+tools snapshot exists)
    P->>H: Extract exact L0..L2 tid2eid bricks for unforwarded delta_ids
    H->>E: WARM l0:eA,l1:eB,... (pre-load before prefill)
    P->>E: GEN 1 delta_ids_csv (prefill delta + sample token 0)
    loop Token-by-token live streaming until EOS or tool call
        P->>E: GEN 1 last_sampled_id
        E-->>P: OK next_token_id (stream [thought] / [assistant])
    end
    P->>H: Tail newly appended --routes CSV rows (update 256 & 65536 horizons)
    par Concurrent tool execution and idle brick steering
        P->>T: Execute local tool (multiply / python_exec / git_log / ...)
        H->>E: UNPIN_ALL + PIN habitual core (<= 50% slots) + WARM active basin
    end
    T-->>P: Structured JSON tool result
    P->>H: Extract L0..L2 tid2eid bricks for tool response suffix
    H->>E: WARM tool-response hash bricks
    P->>E: GEN 1 tool_suffix_ids (resume from exact KV cur_pos, zero re-tokenization)
```

## 3. Memory and Latency Budget on 16 GB Raspberry Pi 5

| Component | Footprint / Metric | Status | Notes |
| :--- | :--- | :--- | :--- |
| Linux kernel + air-gapped CLI / Python 3 (`renderers`, `tokenizers`) | `0.65 GiB` | `estimated` | No X11/GUI, `HF_HUB_OFFLINE=1` |
| `intellect4-iq1s.store` shared non-expert weights (`token_embd`, MLA, shared experts, norms) | `4.29 GiB` | `estimated` | Resident `mmap` across turns |
| Engine runtime arenas + 3-tier MLA/CSA/HCA KV cache (`--max-seq 4096`) | `0.30 GiB` | `estimated` | `FP16` KV + compressor staging + scratch |
| Routed-expert LRU slab (`--cache-mib 6400`) | `6.25 GiB` (`6,400 MiB`) | `estimated` | `~1,089` expert bricks (`5.871 MiB`/brick); max `PIN` cap = `50%` (`~544` slots) |
| Total peak RAM on `16 GB` Pi 5 | `11.49 GiB` | `estimated` | `~4.51 GiB` safety headroom (`0 B` swap target) |
| Freestanding engine dynamic library count (`readelf -d`) | `0` `NEEDED` | `measured` | Pure Linux AArch64 syscalls (`0` `libc`) |
| `WARM` / `PIN` numerical logit drift vs cold LRU | `0` bytes (`0.0` max abs diff) | `measured` | Verified via `DUMP_LOGITS` and `100%` greedy token parity on Cortex-A76 |
| `PIN` persistent capacity cap (`50%` of slab slots) | `11 / 23` slots on `1 MiB` CI slab | `measured` | Verified in `tests/test_gate4_agent.py` |
| `LOAD_KV` system+tools prefix snapshot restore (`~256` tokens, NVMe Gen 3) | `< 0.35 s` | `estimated` | Avoids `~15-35 s` (`estimated`) cold system+tool schema prefill |

## 4. Step 1 — Stage Wheels and Tokenizer on a Networked Workstation

Before moving the `1 TB` external NVMe drive to the air-gapped Raspberry Pi 5, mount the NVMe volume on a networked Linux workstation (for example at `/mnt/nvme`) alongside `intellect4-iq1s.store` from Gate 2, and run:

```bash
chmod +x 08-intellect4-pi5/agent/stage_offline.sh
./08-intellect4-pi5/agent/stage_offline.sh /mnt/nvme/intellect4 --py-ver 3.11
```

Expected wall time on a workstation with `100 Mbps` bandwidth: `1-3 minutes` (`estimated`).
This populates:
- `/mnt/nvme/intellect4/wheels/` (`aarch64` wheels for `renderers`, `tokenizers`, `jinja2`, `numpy`, `matplotlib`, and dependencies)
- `/mnt/nvme/intellect4/tokenizer/` (`PrimeIntellect/INTELLECT-4` `config.json`, `tokenizer.json`, `tokenizer_config.json`, and optional template files)
- `/mnt/nvme/intellect4/kv-sessions/` (directory for NVMe KV prefix snapshots)
- `/mnt/nvme/intellect4/SHA256SUMS`

Unmount `/mnt/nvme` cleanly (`sync && sudo umount /mnt/nvme`) and attach the NVMe SSD to the air-gapped Raspberry Pi 5.

## 5. Step 2 — Air-Gapped Verification and Offline Installation on Pi 5

On the Raspberry Pi 5 (with networking disabled and the NVMe SSD mounted at `/mnt/nvme`):

```bash
# 1. Verify SHA-256 checksums of every staged wheel and tokenizer file offline
./08-intellect4-pi5/agent/stage_offline.sh --verify-only /mnt/nvme/intellect4

# 2. Create an offline virtual environment and install wheels with --no-index
python3 -m venv /mnt/nvme/intellect4/venv
source /mnt/nvme/intellect4/venv/bin/activate
pip install --no-index --find-links=/mnt/nvme/intellect4/wheels \
    renderers tokenizers jinja2 numpy matplotlib

# 3. Assemble and verify the freestanding ARM64 engine binary
make -C 08-intellect4-pi5 clean all check
```

## 6. Step 3 — Pre-Snapshot Canonical System + Tool KV Prefix

Save the canonical system prompt + 5-tool schema prefix once so every subsequent agent session starts from NVMe `LOAD_KV` instead of re-prefilling the system header:

```bash
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

python3 08-intellect4-pi5/agent/prime_pi5.py \
    --engine 08-intellect4-pi5/build/intellect4-pi5 \
    --store /mnt/nvme/intellect4/intellect4-iq1s.store \
    --tokenizer /mnt/nvme/intellect4/tokenizer \
    --kv-dir /mnt/nvme/intellect4/kv-sessions \
    --session-dir /mnt/nvme/intellect4/session-kv-init \
    --cache-mib 6400 \
    --max-seq 4096 \
    --io-mode uring \
    --save-system-kv \
    --prompt "Multiply 17 by 23 using the multiply tool and verify in python_exec."
```

## 7. Step 4 — Run Interactive or Scripted Offline Prime Agent Sessions

### Interactive Multi-Turn RLM Session

```bash
python3 08-intellect4-pi5/agent/prime_pi5.py \
    --engine 08-intellect4-pi5/build/intellect4-pi5 \
    --store /mnt/nvme/intellect4/intellect4-iq1s.store \
    --tokenizer /mnt/nvme/intellect4/tokenizer \
    --kv-dir /mnt/nvme/intellect4/kv-sessions \
    --profile-dir /mnt/nvme/intellect4/profiles \
    --session-dir /mnt/nvme/intellect4/session-live \
    --workspace . \
    --cache-mib 6400 \
    --max-seq 4096 \
    --io-mode uring
```

### Scripted Multi-Turn Benchmark Run (For Plate Generation)

```bash
python3 08-intellect4-pi5/agent/prime_pi5.py \
    --engine 08-intellect4-pi5/build/intellect4-pi5 \
    --store /mnt/nvme/intellect4/intellect4-iq1s.store \
    --tokenizer /mnt/nvme/intellect4/tokenizer \
    --kv-dir /mnt/nvme/intellect4/kv-sessions \
    --profile-dir /mnt/nvme/intellect4/profiles \
    --session-dir /mnt/nvme/intellect4/session-bench \
    --workspace . \
    --cache-mib 6400 \
    --max-seq 4096 \
    --io-mode uring \
    --prompt "Use git_log to inspect the latest 3 commits and multiply 17 by 23." \
    --prompt "Use python_exec to compute sum(i*i for i in range(1, 15)) and report the result."
```

Outputs recorded automatically in `/mnt/nvme/intellect4/session-bench/`:
- `phases.jsonl` — per-phase records (`model_to_tool`, `tool`, `model_after_tool`) with `seconds`, `positions`, `s_per_tok`, `slab_hits`, `slab_misses`, `slab_hit_rate`, `bytes_read_delta`, `nvme_mib_delta`, `pinned`, `warmed`, and `top_layer_experts`.
- `summary.json` — session summary compatible with `assets/pi5-github-phases.json`.
- `routes.csv` — full `(layer, batch, tok_off, e0..e5)` activation trace.
- `profiles/profile_{code,shell,prose}.json` — updated rolling residency priors.

## 8. Step 5 — Generate Publication PNG Plates

Render the `300 DPI` execution timeline and top-bricks plates from the recorded session:

```bash
python3 08-intellect4-pi5/agent/plot_plates.py \
    --phases /mnt/nvme/intellect4/session-bench/phases.jsonl \
    --routes /mnt/nvme/intellect4/session-bench/routes.csv \
    --out-dir /mnt/nvme/intellect4/session-bench/plates \
    --prefix pi5-v2 \
    --hash-layers 21
```

Return `/mnt/nvme/intellect4/session-bench/summary.json`, `phases.jsonl`, `pi5-v2-timeline.png`, and `pi5-v2-top-bricks.png` to copy into `assets/` and link from the root `README.md`.

## 9. How to Abort Cleanly

- Press `Ctrl-C` or type `/quit` at the `user>` prompt; `prime_pi5.py` sends `QUIT` over the Unix socket, waits for `intellect4-pi5` to close `io_uring` and file descriptors cleanly, and removes the temporary `/tmp/i4_pi5_sock_*` socket directory.
- If running unattended, `pkill -TERM -f intellect4-pi5` terminates the assembly daemon cleanly without corrupting `.store` (opened read-only) or atomic `.kv` snapshots.
