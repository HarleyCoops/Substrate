#!/usr/bin/env python3
"""On-Pi Gate 3 experiment for INTELLECT-4 ARM64 assembly engine vs. llama.cpp oracle.

Runs offline on Raspberry Pi 5 (16 GB RAM, 4x Cortex-A76, 1 TB external NVMe, Linux AArch64)
using only the Python 3 standard library. Starts the freestanding ARM64 assembly engine over
a Unix domain socket with its fixed-RAM-budget LRU expert cache (default 6656 MiB = 6.50 GiB)
and io_uring O_DIRECT reads, executes a fixed token-ID prompt suite (plus a KV-cache NVMe
save/load resume check), runs the pinned llama.cpp reference oracle (i4-oracle) with
demand-paged mmap (I4_NO_PREFETCH=1) on the source GGUF, records NVMe bytes read, major page
faults, peak RSS, swap use, PCIe link speed, cache hit/eviction counters, and route traces
into one JSON file, and prints 'PASS token agreement' in the style of the v1 experiment.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
BASELINE_DIR = ROOT / "baseline"
if str(BASELINE_DIR) not in sys.path:
    sys.path.insert(0, str(BASELINE_DIR))

import measure as base_measure  # noqa: E402

# Default token-ID prompt suite (valid across both the 129,280-vocab real INTELLECT-4
# tokenizer and >=512-vocab synthetic CI stores; override via --prompts-json on Pi).
DEFAULT_PROMPTS: list[dict[str, Any]] = [
    {"name": "prompt_short_4", "token_ids": [0, 11, 22, 33], "n_predict": 8},
    {"name": "prompt_swa_9", "token_ids": [1, 2, 3, 4, 5, 6, 7, 8, 9], "n_predict": 8},
    {
        "name": "prompt_csa_lid_18",
        "token_ids": [((i * 7 + 3) % 500 + 1) for i in range(18)],
        "n_predict": 8,
    },
]

# Freeze the comparison inputs from the first four-layer hardware run. The
# replay uses the shared predictions as inputs so both histories stay equal.
PILOT_SUITES = {
    "short": [
        {"name": "bos", "token_ids": [0], "n_predict": 1},
        {"name": "four_tokens", "token_ids": [0, 11, 22, 33], "n_predict": 2},
    ],
    "default": DEFAULT_PROMPTS,
    "replay": [
        {"name": "prompt_swa_9_replay", "token_ids": [1, 2, 3, 4, 5, 6, 7, 8, 9, 22059, 2133], "n_predict": 1},
    ],
}


def parse_stats_line(line: str) -> dict[str, int]:
    if not line.startswith("OK "):
        raise RuntimeError(f"Unexpected STATS reply: {line!r}")
    out: dict[str, int] = {}
    for kv in line[3:].strip().split():
        k, v = kv.split("=", 1)
        out[k] = int(v)
    return out


def parse_route_sets(csv_path: Path) -> dict[tuple[int, int], set[int]]:
    step_by_layer: dict[int, int] = {}
    routes: dict[tuple[int, int], set[int]] = {}
    if not csv_path.exists():
        return routes
    for raw in csv_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or line.startswith("layer"):
            continue
        vals = [int(x) for x in line.split(",")]
        layer = vals[0]
        step = step_by_layer.get(layer, 0)
        step_by_layer[layer] = step + 1
        routes[(step, layer)] = set(vals[3:])
    return routes


def read_proc_snapshot(pid: int) -> dict[str, int]:
    majflt = 0
    vm_hwm = 0
    vm_rss = 0
    vm_swap = 0
    try:
        stat_txt = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8")
        majflt = base_measure.parse_proc_stat_majflt(stat_txt)
    except OSError:
        pass
    try:
        status_txt = Path(f"/proc/{pid}/status").read_text(encoding="utf-8")
        parsed = base_measure.parse_proc_status_bytes(status_txt)
        vm_hwm = parsed.get("vm_hwm_bytes", 0)
        vm_rss = parsed.get("vm_rss_bytes", 0)
        vm_swap = parsed.get("vm_swap_bytes", 0)
    except OSError:
        pass
    return {
        "major_page_faults": majflt,
        "peak_rss_bytes": vm_hwm,
        "current_rss_bytes": vm_rss,
        "swap_bytes": vm_swap,
    }


def read_disk_bytes(dev_name: str | None) -> int:
    if not dev_name:
        return 0
    try:
        txt = Path("/proc/diskstats").read_text(encoding="utf-8")
        stats = base_measure.parse_diskstats(txt)
        if dev_name in stats:
            return int(stats[dev_name]["sectors_read"]) * 512
    except OSError:
        pass
    return 0


def run_assembly_suite(
    engine_bin: Path,
    store_path: Path,
    prompts: list[dict[str, Any]],
    cache_mib: int,
    max_seq: int,
    io_mode: str,
    work_dir: Path,
    dev_name: str | None,
    kv_type: str = "f16",
    prefill_batch: int = 1,
) -> dict[str, Any]:
    sock_dir = Path(tempfile.mkdtemp(prefix="i4_pi5_sock_", dir="/tmp"))
    sock_path = sock_dir / "i4.sock"
    routes_csv = work_dir / "engine_routes.csv"
    kv_snap = work_dir / "engine_resume.kv"

    cmd = [
        str(engine_bin),
        "--store",
        str(store_path),
        "--socket",
        str(sock_path),
        "--cache-mib",
        str(cache_mib),
        "--max-seq",
        str(max_seq),
        "--io-mode",
        io_mode,
        f"--kv-{kv_type}",
        "--routes",
        str(routes_csv),
        "--ignore-eos",
    ]
    if prefill_batch != 1:
        cmd.extend(["--prefill-batch", str(prefill_batch)])

    disk_before = read_disk_bytes(dev_name)
    t_launch = time.monotonic()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    results: list[dict[str, Any]] = []
    proc_snap: dict[str, int] = {}
    final_stats: dict[str, int] = {}
    kv_resume_match = False

    try:
        deadline = time.time() + 30.0
        while not sock_path.exists():
            if proc.poll() is not None:
                err = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
                raise RuntimeError(f"intellect4-pi5 exited during startup: {err}")
            if time.time() > deadline:
                raise TimeoutError(f"Timed out waiting for engine socket {sock_path}")
            time.sleep(0.05)
        startup_s = time.monotonic() - t_launch

        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as cli:
            cli.connect(str(sock_path))
            f = cli.makefile("rw", encoding="utf-8", newline="\n")

            for item in prompts:
                f.write("RESET\n")
                f.flush()
                if f.readline().strip() != "OK":
                    raise RuntimeError("Engine RESET failed")

                f.write("STATS\n")
                f.flush()
                st_before = parse_stats_line(f.readline().strip())
                d0 = read_disk_bytes(dev_name)

                toks = item["token_ids"]
                n_pred = int(item["n_predict"])
                tok_csv = ",".join(str(t) for t in toks)

                # Measure prompt prefill (GEN 0) and decode separately via SAVE_KV or full GEN:
                # Note: to keep routes identical to a single continuous oracle run, run continuous GEN
                # for token/route recording, and record wall time across the full prompt + decode pass.
                t0 = time.monotonic()
                f.write(f"GEN {n_pred} {tok_csv}\n")
                f.flush()
                reply = f.readline().strip()
                elapsed_s = time.monotonic() - t0
                if not reply.startswith("OK"):
                    raise RuntimeError(f"Engine GEN failed on {item['name']}: {reply!r}")
                gen_ids = [int(x) for x in reply[3:].split(",")] if len(reply) > 3 else []

                f.write("STATS\n")
                f.flush()
                st_after = parse_stats_line(f.readline().strip())
                d1 = read_disk_bytes(dev_name)

                results.append(
                    {
                        "name": item["name"],
                        "prompt_token_ids": toks,
                        "generated_token_ids": gen_ids,
                        "total_seconds": round(elapsed_s, 6),
                        "seconds_per_step": round(elapsed_s / max(1, len(toks) + max(0, len(gen_ids) - 1)), 6),
                        "cache_hits_delta": st_after["hits"] - st_before["hits"],
                        "cache_misses_delta": st_after["misses"] - st_before["misses"],
                        "cache_evictions_delta": st_after["evictions"] - st_before["evictions"],
                        "cache_bytes_read_delta": st_after["bytes_read"] - st_before["bytes_read"],
                        "cache_prefetches_delta": st_after["prefetches"] - st_before["prefetches"],
                        "nvme_bytes_read_delta": max(0, d1 - d0),
                    }
                )

            # Snapshot /proc metrics while resident before shutdown, then verify NVMe KV save/load
            last = prompts[-1]
            if len(last["token_ids"]) >= 4:
                split = len(last["token_ids"]) // 2
                p_pre = ",".join(str(t) for t in last["token_ids"][:split])
                p_suf = ",".join(str(t) for t in last["token_ids"][split:])
                n_pred = int(last["n_predict"])

                # Disable route logging side-effects from affecting earlier captured routes by reading routes first
                routes_snapshot = routes_csv.read_bytes() if routes_csv.exists() else b""

                f.write("RESET\n")
                f.flush()
                assert f.readline().strip() == "OK"
                f.write(f"GEN 0 {p_pre}\n")
                f.flush()
                assert f.readline().strip() == "OK"
                f.write(f"SAVE_KV {kv_snap}\n")
                f.flush()
                assert f.readline().strip() == "OK"
                f.write("RESET\n")
                f.flush()
                assert f.readline().strip() == "OK"
                f.write(f"LOAD_KV {kv_snap}\n")
                f.flush()
                load_reply = f.readline().strip()
                assert load_reply == f"OK {split}", f"Unexpected LOAD_KV reply: {load_reply}"
                f.write(f"GEN {n_pred} {p_suf}\n")
                f.flush()
                res_reply = f.readline().strip()
                res_ids = [int(x) for x in res_reply[3:].split(",")] if len(res_reply) > 3 else []
                kv_resume_match = res_ids == results[-1]["generated_token_ids"]

                # Restore route trace from main prompt suite
                routes_csv.write_bytes(routes_snapshot)
            else:
                kv_resume_match = True

            f.write("STATS\n")
            f.flush()
            final_stats = parse_stats_line(f.readline().strip())
            if "kv_bits" in final_stats and f"f{final_stats['kv_bits']}" != kv_type:
                raise RuntimeError(f"Engine KV precision disagrees with requested {kv_type}")
            if final_stats.get("prefill_batch", 1) != prefill_batch:
                raise RuntimeError(f"Engine prefill batch disagrees with requested {prefill_batch}")
            proc_snap = read_proc_snapshot(proc.pid)

            f.write("QUIT\n")
            f.flush()
            f.readline()
            f.close()

        proc.wait(timeout=10)
    finally:
        if proc.poll() is None:
            proc.kill()
        for p in (proc.stdout, proc.stderr):
            if p is not None:
                p.close()
        shutil.rmtree(sock_dir, ignore_errors=True)
        if kv_snap.exists():
            try:
                kv_snap.unlink()
            except OSError:
                pass

    disk_after = read_disk_bytes(dev_name)
    return {
        "startup_seconds": round(startup_s, 6),
        "cache_budget_mib": cache_mib,
        "prefill_batch": prefill_batch,
        "kv_type": kv_type,
        "kv_bits_reported": final_stats.get("kv_bits"),
        "io_mode_active": final_stats.get("io_mode", 0),
        "kv_nvme_save_load_verified": kv_resume_match,
        "proc_metrics": proc_snap,
        "total_nvme_bytes_read": max(0, disk_after - disk_before),
        "prompts": results,
        "routes_csv": str(routes_csv),
    }


def run_oracle_suite(
    oracle_bin: Path,
    gguf_path: Path,
    prompts: list[dict[str, Any]],
    threads: int,
    max_seq: int,
    work_dir: Path,
    dev_name: str | None,
    kv_type: str = "f16",
) -> dict[str, Any]:
    routes_csv = work_dir / "oracle_routes.csv"
    if routes_csv.exists():
        routes_csv.unlink()

    all_route_lines: list[str] = []
    results: list[dict[str, Any]] = []
    peak_rss_max = 0
    swap_max = 0
    total_majflt = 0
    disk_before = read_disk_bytes(dev_name)

    for idx, item in enumerate(prompts):
        one_route = work_dir / f"oracle_routes_{idx}.csv"
        toks = item["token_ids"]
        n_pred = int(item["n_predict"])
        tok_csv = ",".join(str(t) for t in toks)

        env = os.environ.copy()
        env["I4_NO_PREFETCH"] = "1"
        env["SUBSTRATE_ROUTES"] = str(one_route)

        cmd = [
            str(oracle_bin),
            "--model",
            str(gguf_path),
            "--tokens",
            tok_csv,
            "-n",
            str(n_pred),
            "-t",
            str(threads),
            "-c",
            str(max_seq),
            "--kv-type",
            kv_type,
            "--sequential-prefill",
            "--ignore-eos",
        ]
        out_file = work_dir / f"oracle_out_{idx}.json"
        err_file = work_dir / f"oracle_err_{idx}.log"
        d0 = read_disk_bytes(dev_name)
        with out_file.open("w", encoding="utf-8") as fout, err_file.open("w", encoding="utf-8") as ferr:
            proc = subprocess.Popen(cmd, stdout=fout, stderr=ferr, env=env)
            snap_peak = {"major_page_faults": 0, "peak_rss_bytes": 0, "swap_bytes": 0}
            while proc.poll() is None:
                s = read_proc_snapshot(proc.pid)
                snap_peak["major_page_faults"] = max(snap_peak["major_page_faults"], s["major_page_faults"])
                snap_peak["peak_rss_bytes"] = max(snap_peak["peak_rss_bytes"], s["peak_rss_bytes"])
                snap_peak["swap_bytes"] = max(snap_peak["swap_bytes"], s["swap_bytes"])
                time.sleep(0.02)
        if proc.returncode != 0:
            stderr = err_file.read_text(encoding="utf-8", errors="replace")
            raise RuntimeError(f"i4-oracle failed on {item['name']} (rc={proc.returncode}): {stderr}")
        stdout = out_file.read_text(encoding="utf-8")
        d1 = read_disk_bytes(dev_name)

        jo = json.loads(stdout)
        if jo.get("kv_type") != kv_type:
            raise RuntimeError(f"Oracle returned KV type {jo.get('kv_type')!r}, expected {kv_type}")
        peak_rss_max = max(peak_rss_max, snap_peak["peak_rss_bytes"])
        swap_max = max(swap_max, snap_peak["swap_bytes"])
        total_majflt += snap_peak["major_page_faults"]

        if one_route.exists():
            all_route_lines.extend(one_route.read_text(encoding="utf-8").splitlines())

        results.append(
            {
                "name": item["name"],
                "prompt_token_ids": jo["prompt_token_ids"],
                "generated_token_ids": jo["generated_token_ids"],
                "prompt_seconds_per_token": jo["prompt_seconds_per_token"],
                "generation_seconds_per_token": jo["generation_seconds_per_token"],
                "major_page_faults": snap_peak["major_page_faults"],
                "peak_rss_bytes": snap_peak["peak_rss_bytes"],
                "nvme_bytes_read_delta": max(0, d1 - d0),
            }
        )

    routes_csv.write_text("\n".join(all_route_lines) + ("\n" if all_route_lines else ""), encoding="utf-8")
    disk_after = read_disk_bytes(dev_name)
    return {
        "threads": threads,
        "kv_type": kv_type,
        "peak_rss_bytes": peak_rss_max,
        "swap_bytes": swap_max,
        "total_major_page_faults": total_majflt,
        "total_nvme_bytes_read": max(0, disk_after - disk_before),
        "prompts": results,
        "routes_csv": str(routes_csv),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="On-Pi Gate 3 INTELLECT-4 assembly engine vs. oracle experiment.")
    parser.add_argument("--store", type=Path, required=True, help="Path to SUBI4ST v1 .store on NVMe")
    parser.add_argument("--gguf", type=Path, required=True, help="Path to oracle .gguf (first shard if split) on NVMe")
    parser.add_argument(
        "--engine",
        type=Path,
        default=ROOT / "build" / "intellect4-pi5",
        help="Path to freestanding ARM64 assembly binary",
    )
    parser.add_argument(
        "--oracle",
        type=Path,
        default=ROOT / "baseline" / "work" / "i4-oracle",
        help="Path to compiled llama.cpp i4-oracle binary",
    )
    parser.add_argument("--prefill-batch", type=int, choices=range(1, 65), metavar="1..64", default=1,
                        help="Assembly prompt positions per layer-major chunk (default 1)")
    parser.add_argument("--cache-mib", type=int, default=6656, help="Fixed LRU expert cache budget in MiB (default 6656)")
    parser.add_argument("--max-seq", type=int, default=512, help="Context sequence capacity (default 512)")
    parser.add_argument("--threads", type=int, default=4, help="Oracle CPU thread count (default 4)")
    parser.add_argument("--kv-type", choices=("f16", "f32"),
                        help="KV precision for both programs (default f32 for --pilot-suite, otherwise f16)")
    parser.add_argument(
        "--io-mode",
        choices=["auto", "uring", "mmap", "pread"],
        default="auto",
        help="Assembly engine I/O backend (default auto -> io_uring O_DIRECT with fallback)",
    )
    suite = parser.add_mutually_exclusive_group()
    suite.add_argument("--prompts-json", type=Path, default=None, help="Optional JSON file overriding prompt suite")
    suite.add_argument("--pilot-suite", choices=PILOT_SUITES, help="Four-layer hardware pilot with F32 KV by default")
    parser.add_argument("--out", type=Path, default=None, help="Output JSON report path")
    parser.add_argument(
        "--allow-non-arm64",
        action="store_true",
        help="Allow running under QEMU / non-Pi hosts for smoke validation",
    )
    args = parser.parse_args()

    if not args.allow_non_arm64 and platform.machine() != "aarch64":
        raise RuntimeError(f"Expected Linux aarch64 host, got {platform.machine()} (pass --allow-non-arm64 to override)")
    if not args.store.exists():
        raise FileNotFoundError(f"Missing store file: {args.store}")
    if not args.gguf.exists():
        raise FileNotFoundError(f"Missing oracle GGUF file: {args.gguf}")
    if not args.engine.exists():
        raise FileNotFoundError(f"Missing assembly engine binary: {args.engine}")
    if not args.oracle.exists():
        raise FileNotFoundError(f"Missing i4-oracle binary: {args.oracle}")

    args.kv_type = args.kv_type or ("f32" if args.pilot_suite else "f16")
    prompts = PILOT_SUITES[args.pilot_suite] if args.pilot_suite else DEFAULT_PROMPTS
    if args.prompts_json:
        prompts = json.loads(args.prompts_json.read_text(encoding="utf-8"))
    session_dir = Path(tempfile.mkdtemp(prefix="session-i4-", dir=Path.cwd())).resolve()
    out_json = args.out.resolve() if args.out else (session_dir / "result.json")

    dev_info = base_measure.resolve_block_device_and_pcie(args.store)
    dev_name = dev_info.get("diskstats_device")
    meminfo_txt = Path("/proc/meminfo").read_text(encoding="utf-8") if Path("/proc/meminfo").exists() else ""
    mem_before = base_measure.parse_meminfo_bytes(meminfo_txt) if meminfo_txt else {}

    print("Session", session_dir, flush=True)
    engine_res = run_assembly_suite(
        args.engine.resolve(),
        args.store.resolve(),
        prompts,
        args.cache_mib,
        args.max_seq,
        args.io_mode,
        session_dir,
        dev_name,
        kv_type=args.kv_type,
        prefill_batch=args.prefill_batch,
    )
    oracle_res = run_oracle_suite(
        args.oracle.resolve(),
        args.gguf.resolve(),
        prompts,
        args.threads,
        args.max_seq,
        session_dir,
        dev_name,
        kv_type=args.kv_type,
    )

    per_prompt_comparison = []
    all_tokens_agree = True
    for ep, op in zip(engine_res["prompts"], oracle_res["prompts"]):
        same = ep["generated_token_ids"] == op["generated_token_ids"]
        all_tokens_agree = all_tokens_agree and same
        per_prompt_comparison.append(
            {
                "name": ep["name"],
                "engine_tokens": ep["generated_token_ids"],
                "oracle_tokens": op["generated_token_ids"],
                "token_agreement": same,
            }
        )

    eng_routes = parse_route_sets(Path(engine_res["routes_csv"]))
    orc_routes = parse_route_sets(Path(oracle_res["routes_csv"]))
    route_keys = eng_routes.keys() | orc_routes.keys()
    all_routes_agree = (len(eng_routes) > 0) and (eng_routes == orc_routes)

    summary = {
        "measurement_status": "measured",
        "pilot_suite": args.pilot_suite,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "host": {
            "hostname": platform.node(),
            "machine": platform.machine(),
            "kernel": platform.release(),
            "meminfo_before_bytes": mem_before,
            "backing_block_device_and_pcie": dev_info,
        },
        "artifacts": {
            "store_path": str(args.store.resolve()),
            "store_size_bytes": args.store.stat().st_size,
            "gguf_path": str(args.gguf.resolve()),
            "engine_binary": str(args.engine.resolve()),
            "oracle_binary": str(args.oracle.resolve()),
        },
        "engine": engine_res,
        "oracle": oracle_res,
        "comparison": {
            "prompts": per_prompt_comparison,
            "same_tokens": all_tokens_agree,
            "same_routes": all_routes_agree,
            "matching_expert_sets": sum(eng_routes.get(k) == orc_routes.get(k) for k in route_keys),
            "total_expert_sets": len(route_keys),
            "kv_nvme_resume_verified": engine_res["kv_nvme_save_load_verified"],
        },
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary["comparison"], indent=2), flush=True)
    print("Report", out_json, flush=True)

    if not all_tokens_agree:
        raise RuntimeError(f"Token agreement FAILED; inspect {out_json}")
    if not engine_res["kv_nvme_save_load_verified"]:
        raise RuntimeError(f"KV NVMe save/load resume verification FAILED; inspect {out_json}")

    print("PASS token agreement", flush=True)
    if all_routes_agree:
        print("PASS observed route agreement", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
