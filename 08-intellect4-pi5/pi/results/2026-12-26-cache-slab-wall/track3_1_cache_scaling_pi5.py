#!/usr/bin/env python3
"""Direction 3.1: Hardware Verification of Pi 5 RAM-Slab Decode Scaling (--cache-mib 2048 vs 6144 vs 8192).

Runs the exact published 103-token multiply(17, 23) prompt + 46 generated tokens (148 forwarded positions,
matching 2026-12-20-multiply) with --prefill-batch 64 --kv-f32 --io-mode pread --max-seq 256 across
three RAM expert-cache slab sizes: 2048 MiB, 6144 MiB, and 8192 MiB.
Verifies exact 0-byte parity (.f32 logits SHA-256, .csv routes SHA-256, generated token IDs) and records
prompt_s, gen_s, decode s/tok, slab hit rate, logical GiB, physical /proc/diskstats NVMe GiB, RAM/swap,
and CPU temperature/throttling.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

BASE = Path.home() / "substrate-pi5-v2"
SUBSTRATE = BASE / "Substrate"
GATE = SUBSTRATE / "08-intellect4-pi5"
ENGINE = GATE / "build" / "intellect4-pi5"
STORE = BASE / "models" / "INTELLECT-4-43L-r2" / "intellect-4-i4-iq1s-q8.store"
OUT_DIR = BASE / "track3-1-cache-scaling"

# Exact published 103-token multiply(17, 23) prompt IDs from 2026-12-20-multiply & track1-prefill-ab
EXACT_MULTIPLY_103_TOKENS = [
    0, 128000, 128002, 128012, 24313, 83333, 3362, 223, 7833, 95, 128013, 128006, 128008, 16640, 29717,
    128009, 128010, 24313, 20855, 3362, 582, 75242, 1234, 3737, 418, 6319, 29568, 66910, 582, 46172,
    3362, 28612, 4611, 3362, 582, 10325, 1760, 582, 68838, 3362, 28612, 67, 3362, 28612, 4611, 3362,
    582, 14360, 87928, 582, 68, 3362, 28612, 4611, 3362, 582, 14360, 4, 55695, 582, 24486, 3362,
    20584, 67, 1760, 582, 68, 13747, 3831, 128011, 128007, 128010, 14885, 270, 3510, 4105, 1082, 4869,
    14, 1539, 3475, 270, 45442, 3287, 16, 2866, 47468, 16, 128011, 128003, 128004, 128010, 3103, 17290,
    362, 223, 1002, 2734, 223, 1349, 128011, 128005, 128001,
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(4 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def read_nvme_bytes(dev: str = "nvme0n1") -> int:
    p = Path("/proc/diskstats")
    if not p.is_file():
        return 0
    for line in p.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) >= 10 and parts[2] == dev:
            return int(parts[5]) * 512
    return 0


def read_temp_c() -> float:
    p = Path("/sys/devices/virtual/thermal/thermal_zone0/temp")
    return round(int(p.read_text(encoding="utf-8").strip()) / 1000.0, 2) if p.is_file() else 0.0


def read_throttled() -> str:
    try:
        cp = subprocess.run(["vcgencmd", "get_throttled"], capture_output=True, text=True, check=False)
        return cp.stdout.strip()
    except Exception:
        return ""


def read_meminfo_kb() -> dict[str, int]:
    out: dict[str, int] = {}
    for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
        if ":" not in line:
            continue
        k, rest = line.split(":", 1)
        if k in ("MemTotal", "MemAvailable", "SwapTotal", "SwapFree", "Cached"):
            out[k + "_kB"] = int(rest.strip().split()[0])
    return out


def build_exact_multiply_103_tokens() -> list[int]:
    assert len(EXACT_MULTIPLY_103_TOKENS) == 103
    return list(EXACT_MULTIPLY_103_TOKENS)


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    prompt_ids = build_exact_multiply_103_tokens()
    tok_csv = ",".join(str(x) for x in prompt_ids)
    n_gen = 46

    mem0 = read_meminfo_kb()
    avail_mib0 = mem0.get("MemAvailable_kB", 0) / 1024.0
    slabs = [2048, 6144, 8192]
    if avail_mib0 >= 12400:
        slabs.append(10240)

    print(
        f"[dir3.1] Starting Pi 5 cache-slab decode scaling benchmark: prompt={len(prompt_ids)} toks, "
        f"gen={n_gen} toks, prefill_batch=64, slabs={slabs} MiB (MemAvailable={avail_mib0:.0f} MiB)",
        flush=True,
    )

    trials: list[dict[str, Any]] = []
    ref_hashes: dict[str, Any] | None = None
    trials_jsonl = OUT_DIR / "trials.jsonl"
    if trials_jsonl.exists():
        trials_jsonl.unlink()

    for cache_mib in slabs:
        tag = f"b64_n{n_gen}_c{cache_mib}m_pread"
        routes_p = OUT_DIR / f"{tag}.csv"
        logits_p = OUT_DIR / f"{tag}.f32"
        json_p = OUT_DIR / f"{tag}.json"
        for p in (routes_p, logits_p, json_p):
            if p.exists():
                p.unlink()

        mem_before = read_meminfo_kb()
        temp_before = read_temp_c()
        throt_before = read_throttled()
        nvme_before = read_nvme_bytes("nvme0n1")

        cmd = [
            str(ENGINE),
            "--store", str(STORE),
            "--tokens", tok_csv,
            "-n", str(n_gen),
            "--kv-f32",
            "--cache-mib", str(cache_mib),
            "--max-seq", "256",
            "--io-mode", "pread",
            "--prefill-batch", "64",
            "--routes", str(routes_p),
            "--dump-logits", str(logits_p),
        ]
        print(
            f"[dir3.1] START {tag} (MemAvailable={mem_before['MemAvailable_kB']/1024:.0f} MiB, temp={temp_before}C)...",
            flush=True,
        )
        t0 = time.monotonic()
        cp = subprocess.run(cmd, capture_output=True, text=True, check=False)
        wall_s = time.monotonic() - t0
        if cp.returncode != 0:
            raise RuntimeError(f"{tag} failed rc={cp.returncode}: {cp.stderr[:400]}")

        nvme_after = read_nvme_bytes("nvme0n1")
        temp_after = read_temp_c()
        throt_after = read_throttled()
        mem_after = read_meminfo_kb()

        json_p.write_text(cp.stdout, encoding="utf-8")
        eng_json = json.loads(cp.stdout)
        logits_sha = sha256_file(logits_p)
        routes_sha = sha256_file(routes_p)
        gen_ids = [int(x) for x in eng_json["generated_token_ids"]]

        if ref_hashes is None:
            ref_hashes = {
                "logits_sha256": logits_sha,
                "routes_sha256": routes_sha,
                "generated_token_ids": gen_ids,
            }
            parity_ok = True
        else:
            parity_ok = (
                logits_sha == ref_hashes["logits_sha256"]
                and routes_sha == ref_hashes["routes_sha256"]
                and gen_ids == ref_hashes["generated_token_ids"]
            )

        prompt_s = float(eng_json["prompt_ns"]) / 1e9
        gen_s = float(eng_json["generation_ns"]) / 1e9
        hits = int(eng_json["cache_hits"])
        misses = int(eng_json["cache_misses"])
        hit_rate = hits / max(1, hits + misses)
        eng_bytes = int(eng_json["cache_bytes_read"])
        nvme_bytes = max(0, nvme_after - nvme_before)
        final_pos = int(eng_json["final_pos"])
        decode_steps = max(1, len(gen_ids) - 1)
        swap_used_before = (mem_before["SwapTotal_kB"] - mem_before["SwapFree_kB"]) / 1024.0
        swap_used_after = (mem_after["SwapTotal_kB"] - mem_after["SwapFree_kB"]) / 1024.0

        rec = {
            "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "tag": tag,
            "cache_mib": cache_mib,
            "cache_slots": int(eng_json["cache_slots"]),
            "io_mode": int(eng_json["io_mode"]),
            "prefill_batch": int(eng_json["prefill_batch"]),
            "n_prompt": len(prompt_ids),
            "n_generated": len(gen_ids),
            "final_pos": final_pos,
            "wall_s": round(wall_s, 4),
            "prompt_s": round(prompt_s, 4),
            "gen_s": round(gen_s, 4),
            "prompt_s_per_tok": round(prompt_s / len(prompt_ids), 4),
            "decode_s_per_tok": round(gen_s / decode_steps, 4),
            "total_s_per_pos": round((prompt_s + gen_s) / max(1, final_pos), 4),
            "cache_hits": hits,
            "cache_misses": misses,
            "slab_hit_rate": round(hit_rate, 6),
            "cache_evictions": int(eng_json["cache_evictions"]),
            "cache_prefetches": int(eng_json["cache_prefetches"]),
            "logical_bytes": eng_bytes,
            "logical_gib": round(eng_bytes / (1024.0**3), 4),
            "physical_nvme_bytes": nvme_bytes,
            "physical_nvme_gib": round(nvme_bytes / (1024.0**3), 4),
            "parity_exact": parity_ok,
            "logits_sha256": logits_sha,
            "routes_sha256": routes_sha,
            "generated_token_ids": gen_ids,
            "mem_avail_before_mib": round(mem_before["MemAvailable_kB"] / 1024.0, 1),
            "mem_avail_after_mib": round(mem_after["MemAvailable_kB"] / 1024.0, 1),
            "swap_used_before_mib": round(swap_used_before, 1),
            "swap_used_after_mib": round(swap_used_after, 1),
            "swap_delta_mib": round(swap_used_after - swap_used_before, 1),
            "temp_before_c": temp_before,
            "temp_after_c": temp_after,
            "throttled_before": throt_before,
            "throttled_after": throt_after,
        }
        trials.append(rec)
        with trials_jsonl.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")

        print(
            f"[dir3.1] DONE {tag}: wall={wall_s:.2f}s prompt={prompt_s:.2f}s gen={gen_s:.2f}s "
            f"decode={rec['decode_s_per_tok']:.2f} s/tok hit={hit_rate*100:.2f}% "
            f"logical={rec['logical_gib']:.2f} GiB nvme={rec['physical_nvme_gib']:.2f} GiB "
            f"swap_delta={rec['swap_delta_mib']:+.1f} MiB temp={temp_after}C parity={parity_ok}",
            flush=True,
        )

    base = trials[0]
    for r in trials:
        r["speedup_wall_vs_2048"] = round(base["wall_s"] / r["wall_s"], 4)
        r["speedup_decode_vs_2048"] = round(base["decode_s_per_tok"] / r["decode_s_per_tok"], 4)
        r["logical_bytes_reduction_pct"] = round(100.0 * (1.0 - r["logical_bytes"] / base["logical_bytes"]), 2)
        r["physical_nvme_reduction_pct"] = (
            round(100.0 * (1.0 - r["physical_nvme_bytes"] / base["physical_nvme_bytes"]), 2)
            if base["physical_nvme_bytes"] > 0
            else 0.0
        )

    summary = {
        "completed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "store": STORE.name,
        "prompt_tokens": len(prompt_ids),
        "n_gen": n_gen,
        "prefill_batch": 64,
        "slabs_tested_mib": slabs,
        "all_parity_exact": all(r["parity_exact"] for r in trials),
        "trials": trials,
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[dir3.1] ALL COMPLETE -> {OUT_DIR / 'summary.json'} (all_parity_exact={summary['all_parity_exact']})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
