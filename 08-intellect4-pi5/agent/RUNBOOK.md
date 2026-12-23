# Gate 4 On-Pi Runbook: Offline Prime Agent, `renderers` Bridge, and Closed-Loop Brick Residency

Target hardware: air-gapped Raspberry Pi 5 (`16 GB` LPDDR4X RAM, `4x` Cortex-A76 ARMv8.2-A + NEON + `dotprod`, `1 TB` external PCIe NVMe SSD mounted at `/mnt/nvme`, Linux AArch64, no GPU, no network).

Hardware capacity and latency figures are estimates pending device measurements. Version, protocol and command values below reflect the measured configuration.

This is a local Python tool loop on Linux. The engine is a freestanding static ELF using Linux syscalls. The upstream Prime Agent executable is not required. Prime's native INTELLECT-4 renderer emits untagged reasoning, a visible `<｜user｜>` block and structured `<｜tool｜>` calls. Calls are validated together at `<｜return｜>`. The frozen tokenizer has no Jinja chat template. The renderer carries sampled IDs forward unchanged, including the last sampled ID that has yet to enter KV.

**Tool permissions.** Run as a dedicated unprivileged account on a disconnected system, with only disposable files and no secrets accessible to that account. The persistent Python worker runs generated code. It requires Linux `libseccomp2`, denies socket creation and subprocesses, and retains normal filesystem permissions. The worker has a `512 MiB` address-space cap and a `10 s` response timeout (both `measured` settings). Use `--no-tools` for untrusted inputs. Hugging Face offline flags only control model asset loading.

### Read one text instead of running code

`--reading-packet FILE` replaces the five default tools with `find_lines(query)` and `read_lines(start, end)`. It does not give the model a path argument, Python, Git, general filesystem access or network search. Supply a regular UTF-8 file inside `--workspace` (relative names resolve from there). The harness reads it once before starting the engine, up to 65,536 bytes and 160 characters per line. Use a trusted, static workspace. Search is literal and returns at most 12 matching line numbers plus the total. Reads return one to four numbered lines, both ends included, starting at line 1.

The CLI uses a source-only system prompt unless overridden. The packet is available to the tools, **not automatically included in the prompt**. To test reading with and without tool access, pass the same numbered text and system prompt to both runs. See the [37-excerpt comparison](examples/moonlight/). `--no-tools` and `--reading-packet` are mutually exclusive. Session summaries record `tool_names` and `packet_sha256` (null without a packet). Run in the foreground without `--quiet` to see prefill sizes, streamed output and phase counters. Keep the terminal private.

## 1. End-to-End Offline Architecture

```mermaid
flowchart LR
    User["User Terminal / Script"] --> CLI["agent/prime_pi5.py (HF_HUB_OFFLINE=1)"]
    CLI --> Bridge["agent/renderer_bridge.py (PrimeIntellect renderers)"]
    CLI --> Tools["Offline RLM Tools (python_exec, read_file, list_dir, git_log, multiply)"]
    CLI --> Harness["agent/residency_harness.py (256 / 65536 Dual-Horizon Scorer)"]
    Bridge -->|"GEN 1 / STATS / SAVE_KV / LOAD_KV (AF_UNIX)"| Engine["build/intellect4-pi5 (Freestanding ARM64 Assembly)"]
    Harness -->|"WARM / PIN / UNPIN_ALL (AF_UNIX)"| Engine
    Engine -->|"io_uring O_DIRECT"| Store["/mnt/nvme/intellect4/intellect-4-i4-iq1s-q8.store"]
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
| Shared trunk, including active embedding pages | `6.85 GiB` | `estimated` | See [PLAN.md](../PLAN.md) |
| Initial slab with `--cache-mib 5120` | `5 GiB`, up to `986` extents of `5.1875 MiB` | `estimated` | Keep memory available for Python, tools, kernel and scratch |
| Freestanding engine dynamic dependencies | `0` | `measured` | GNU build, `readelf -d` |
| Steering drift on the tiny store | `0` bytes, `100%` greedy ID agreement | `measured` | Cortex-A76 QEMU, `make test-agent` |
| System prefix with default tools | `353` IDs | `measured` | Frozen tokenizer, shared prefix before first user |
| NVMe prefix restore target | `< 0.35 s` | `estimated` | Measure cold and cached reads separately |

## 4. Step 1 — Stage Wheels and Tokenizer on a Networked Workstation

Before moving the `1 TB` external NVMe drive to the air-gapped Raspberry Pi 5, mount the NVMe volume on a networked Linux workstation (for example at `/mnt/nvme`) alongside `intellect-4-i4-iq1s-q8.store` from Gate 2, and run the following commands from the repository root. Use empty `wheels/` and `tokenizer/` directories and match the Pi Python minor version.

```bash
chmod +x 08-intellect4-pi5/agent/stage_offline.sh
./08-intellect4-pi5/agent/stage_offline.sh /mnt/nvme/intellect4 --py-ver 3.11
```

Expected wall time on a workstation with `100 Mbps` bandwidth: `1-3 minutes` (`estimated`).
This populates:
- `/mnt/nvme/intellect4/wheels/` (`aarch64` wheels for `renderers`, `tokenizers`, `jinja2`, `numpy`, `matplotlib`, and dependencies)
- `/mnt/nvme/intellect4/tokenizer/` (`PrimeIntellect/INTELLECT-4` `config.json`, `tokenizer.json`, `tokenizer_config.json`, and `generation_config.json` from the revision pinned in the staging script)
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
python3 -m pip install --no-index --find-links=/mnt/nvme/intellect4/wheels \
    -r 08-intellect4-pi5/agent/requirements.txt
python3 -m pip check

# 3. Assemble and verify the freestanding ARM64 engine binary
make -C 08-intellect4-pi5 clean all check
I4_TOKENIZER_DIR=/mnt/nvme/intellect4/tokenizer make -C 08-intellect4-pi5 test-renderer
```

The offline integration test uses the frozen tokenizer and a tiny random model with a full vocabulary. It supplies scripted samples after real assembly forward passes and verifies KV reuse, tool execution and live decoding. Learned tool choice requires a full-model run.

## 6. Step 3 — Pre-Snapshot Canonical System + Tool KV Prefix

Save the common system and tool prefix once. Reuse requires the same store, settings, system prompt and schemas. The snapshot ends before the user entry inside the shared environment. It carries no Python worker variables.

For an F32 session, add `--kv-type f32` to both the snapshot and agent commands. The launcher starts the engine with `--kv-f32` and stores those snapshots under `<kv-dir>/f32/`. Switch back with `--kv-type f16` to reuse the original snapshots. The agent defaults to F16. For `--connect-socket`, rebuild and restart the daemon with the desired precision first. The agent checks `STATS kv_bits` before loading a snapshot.

```bash
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

python3 08-intellect4-pi5/agent/prime_pi5.py \
    --engine 08-intellect4-pi5/build/intellect4-pi5 \
    --store /mnt/nvme/intellect4/intellect-4-i4-iq1s-q8.store \
    --tokenizer /mnt/nvme/intellect4/tokenizer \
    --kv-dir /mnt/nvme/intellect4/kv-sessions \
    --session-dir /mnt/nvme/intellect4/session-kv-init \
    --cache-mib 5120 \
    --max-seq 4096 \
    --io-mode auto \
    --save-system-kv \
    --prompt "Multiply 17 by 23 using the multiply tool and verify in python_exec."
```

## 7. Step 4 — Run Interactive or Scripted Offline Prime Agent Sessions

### Interactive Multi-Turn RLM Session

```bash
python3 08-intellect4-pi5/agent/prime_pi5.py \
    --engine 08-intellect4-pi5/build/intellect4-pi5 \
    --store /mnt/nvme/intellect4/intellect-4-i4-iq1s-q8.store \
    --tokenizer /mnt/nvme/intellect4/tokenizer \
    --kv-dir /mnt/nvme/intellect4/kv-sessions \
    --profile-dir /mnt/nvme/intellect4/profiles \
    --session-dir /mnt/nvme/intellect4/session-live \
    --workspace . \
    --cache-mib 5120 \
    --max-seq 4096 \
    --io-mode auto
```

### Scripted Multi-Turn Benchmark Run (For Plate Generation)

```bash
python3 08-intellect4-pi5/agent/prime_pi5.py \
    --engine 08-intellect4-pi5/build/intellect4-pi5 \
    --store /mnt/nvme/intellect4/intellect-4-i4-iq1s-q8.store \
    --tokenizer /mnt/nvme/intellect4/tokenizer \
    --kv-dir /mnt/nvme/intellect4/kv-sessions \
    --profile-dir /mnt/nvme/intellect4/profiles \
    --session-dir /mnt/nvme/intellect4/session-bench \
    --workspace . \
    --cache-mib 5120 \
    --max-seq 4096 \
    --io-mode auto \
    --prompt "Use git_log to inspect the latest 3 commits and multiply 17 by 23." \
    --prompt "Use python_exec to compute sum(i*i for i in range(1, 15)) and report the result."
```

Outputs recorded automatically in `/mnt/nvme/intellect4/session-bench/`:
- `phases.jsonl` — per-phase records (`model_to_tool`, `tool`, `model_after_tool`) with `seconds`, `positions`, `s_per_tok`, `slab_hits`, `slab_misses`, `slab_hit_rate`, `bytes_read_delta`, `nvme_mib_delta`, `pinned`, `warmed`, and `top_layer_experts`.
- `summary.json` — session summary compatible with `assets/pi5-github-phases.json`.
- `routes.csv` — full `(layer, batch, tok_off, e0..e5)` activation trace.
- `../profiles/profile_{code,shell,prose}.json` — updated rolling residency priors.

## 8. Step 5 — Generate Publication PNG Plates

Render the `300 DPI` execution timeline and top-bricks plates from the recorded session:

```bash
python3 08-intellect4-pi5/agent/plot_plates.py \
    --phases /mnt/nvme/intellect4/session-bench/phases.jsonl \
    --routes /mnt/nvme/intellect4/session-bench/routes.csv \
    --out-dir /mnt/nvme/intellect4/session-bench/plates \
    --prefix pi5-v2 \
    --hash-layers 3
```

Return `/mnt/nvme/intellect4/session-bench/summary.json`, `phases.jsonl`, `pi5-v2-timeline.png`, and `pi5-v2-top-bricks.png` to copy into `assets/` and link from the root `README.md`.

## 9. How to Abort Cleanly

- Press `Ctrl-C` or type `/quit` at the `user>` prompt; `prime_pi5.py` sends `QUIT` over the Unix socket, waits for `intellect4-pi5` to close `io_uring` and file descriptors cleanly, and removes the temporary `/tmp/i4_pi5_sock_*` socket directory.
- If running unattended, `pkill -TERM -f intellect4-pi5` terminates the assembly daemon cleanly without corrupting `.store` (opened read-only) or atomic `.kv` snapshots.
