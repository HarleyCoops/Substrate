#!/usr/bin/env python3
"""Safe O_DIRECT (io_uring) cache-slab verification on wa-pi5.

Checks live MemAvailable against the hardware-verified 7,662.5 MiB shared-weight mmap wall:
  safe_cache_mib <= MemAvailable_idle_MiB - 7662.5 - 512
Runs --cache-mib 2560 --io-mode uring (or --cache-mib 6656 --io-mode uring if headless with MemAvailable >= 14800 MiB)
on the exact 103-token multiply(17, 23) prompt + 46 generated tokens, verifies 0-byte parity against
b64_n46_c2048m_pread, and appends the trial to trials.jsonl.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path

BASE = Path.home() / "substrate-pi5-v2"
ENGINE = BASE / "Substrate" / "08-intellect4-pi5" / "build" / "intellect4-pi5"
STORE = BASE / "models" / "INTELLECT-4-43L-r2" / "intellect-4-i4-iq1s-q8.store"
OUT_DIR = BASE / "track3-1-cache-scaling"

SHARED_MMAP_MIB = 7662.5
SAFETY_MARGIN_MIB = 1536.0

EXACT_MULTIPLY_103_TOKENS = [
    0, 128000, 128002, 128012, 24313, 83333, 3362, 223, 7833, 95, 128013, 128006, 128008, 16640, 29717,
    128009, 128010, 24313, 20855, 3362, 582, 75242, 1234, 3737, 418, 6319, 29568, 66910, 582, 46172,
    3362, 28612, 4611, 3362, 582, 10325, 1760, 582, 68838, 3362, 28612, 67, 3362, 28612, 4611, 3362,
    582, 14360, 87928, 582, 68, 3362, 28612, 4611, 3362, 582, 14360, 4, 55695, 582, 24486, 3362,
    20584, 67, 1760, 582, 68, 13747, 3831, 128011, 128007, 128010, 14885, 270, 3510, 4105, 1082, 4869,
    14, 1539, 3475, 270, 45442, 3287, 16, 2866, 47468, 16, 128011, 128003, 128004, 128010, 3103, 17290,
    362, 223, 1002, 2734, 223, 1349, 128011, 128005, 128001,
]
REF_LOGITS_SHA256 = "28457967f69b5bc139ae8e7cf09f6e6869ededf7244db16d1fca346dc1ab1f70"
REF_ROUTES_SHA256 = "0aae06a2276766326fb6341d416d1cc4a94e452dc45515a4f95e6ce31d0c61e4"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(4 * 1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def read_nvme_bytes(dev: str = "nvme0n1") -> int:
    for line in Path("/proc/diskstats").read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) >= 10 and parts[2] == dev:
            return int(parts[5]) * 512
    return 0


def read_temp_c() -> float:
    return round(int(Path("/sys/devices/virtual/thermal/thermal_zone0/temp").read_text().strip()) / 1000.0, 2)


def read_throttled() -> str:
    return subprocess.run(["vcgencmd", "get_throttled"], capture_output=True, text=True, check=False).stdout.strip()


def read_meminfo_kb() -> dict[str, int]:
    out: dict[str, int] = {}
    for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
        if ":" in line:
            k, rest = line.split(":", 1)
            if k in ("MemTotal", "MemAvailable", "SwapTotal", "SwapFree", "Cached"):
                out[k + "_kB"] = int(rest.strip().split()[0])
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-mib", type=int, default=0, help="0 = auto-select safe ceiling (2560 desktop / 6656 headless)")
    ap.add_argument("--io-mode", default="uring", choices=("uring", "pread"))
    args = ap.parse_args()

    mem0 = read_meminfo_kb()
    avail_mib = mem0["MemAvailable_kB"] / 1024.0
    max_safe = avail_mib - SHARED_MMAP_MIB - SAFETY_MARGIN_MIB

    if args.cache_mib == 0:
        if max_safe >= 6656:
            cache_mib = 6656
        elif max_safe >= 2560:
            cache_mib = 2560
        else:
            cache_mib = 2048
    else:
        cache_mib = args.cache_mib
        if cache_mib > max_safe:
            raise SystemExit(
                f"REFUSING thrash: requested --cache-mib {cache_mib} exceeds safe no-thrash ceiling "
                f"{max_safe:.0f} MiB (MemAvailable={avail_mib:.0f} MiB - 7662.5 shared mmap - 512 margin)."
            )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tag = f"b64_n46_c{cache_mib}m_{args.io_mode}"
    routes_p = OUT_DIR / f"{tag}.csv"
    logits_p = OUT_DIR / f"{tag}.f32"
    json_p = OUT_DIR / f"{tag}.json"
    for p in (routes_p, logits_p, json_p):
        if p.exists():
            p.unlink()

    tok_csv = ",".join(str(x) for x in EXACT_MULTIPLY_103_TOKENS)
    temp_before = read_temp_c()
    throt_before = read_throttled()
    nvme_before = read_nvme_bytes()

    cmd = [
        str(ENGINE),
        "--store", str(STORE),
        "--tokens", tok_csv,
        "-n", "46",
        "--kv-f32",
        "--cache-mib", str(cache_mib),
        "--max-seq", "256",
        "--io-mode", args.io_mode,
        "--prefill-batch", "64",
        "--routes", str(routes_p),
        "--dump-logits", str(logits_p),
    ]
    print(
        f"[dir3.1-safe] START {tag} (MemAvailable={avail_mib:.0f} MiB, max_safe={max_safe:.0f} MiB, temp={temp_before}C)...",
        flush=True,
    )
    t0 = time.monotonic()
    cp = subprocess.run(cmd, capture_output=True, text=True, check=False)
    wall_s = time.monotonic() - t0
    if cp.returncode != 0:
        raise RuntimeError(f"{tag} failed rc={cp.returncode}: {cp.stderr[:400]}")

    nvme_after = read_nvme_bytes()
    temp_after = read_temp_c()
    throt_after = read_throttled()
    mem_after = read_meminfo_kb()

    json_p.write_text(cp.stdout, encoding="utf-8")
    eng = json.loads(cp.stdout)
    logits_sha = sha256_file(logits_p)
    routes_sha = sha256_file(routes_p)
    gen_ids = [int(x) for x in eng["generated_token_ids"]]
    parity_ok = (logits_sha == REF_LOGITS_SHA256 and routes_sha == REF_ROUTES_SHA256)

    prompt_s = float(eng["prompt_ns"]) / 1e9
    gen_s = float(eng["generation_ns"]) / 1e9
    hits = int(eng["cache_hits"])
    misses = int(eng["cache_misses"])
    hit_rate = hits / max(1, hits + misses)
    eng_bytes = int(eng["cache_bytes_read"])
    nvme_bytes = max(0, nvme_after - nvme_before)
    swap_before = (mem0["SwapTotal_kB"] - mem0["SwapFree_kB"]) / 1024.0
    swap_after = (mem_after["SwapTotal_kB"] - mem_after["SwapFree_kB"]) / 1024.0

    rec = {
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "tag": tag,
        "cache_mib": cache_mib,
        "cache_slots": int(eng["cache_slots"]),
        "io_mode": int(eng["io_mode"]),
        "io_mode_requested": args.io_mode,
        "prefill_batch": int(eng["prefill_batch"]),
        "n_prompt": 103,
        "n_generated": len(gen_ids),
        "final_pos": int(eng["final_pos"]),
        "wall_s": round(wall_s, 4),
        "prompt_s": round(prompt_s, 4),
        "gen_s": round(gen_s, 4),
        "prompt_s_per_tok": round(prompt_s / 103.0, 4),
        "decode_s_per_tok": round(gen_s / max(1, len(gen_ids) - 1), 4),
        "total_s_per_pos": round((prompt_s + gen_s) / max(1, int(eng["final_pos"])), 4),
        "cache_hits": hits,
        "cache_misses": misses,
        "slab_hit_rate": round(hit_rate, 6),
        "cache_evictions": int(eng["cache_evictions"]),
        "cache_prefetches": int(eng["cache_prefetches"]),
        "logical_bytes": eng_bytes,
        "logical_gib": round(eng_bytes / (1024.0**3), 4),
        "physical_nvme_bytes": nvme_bytes,
        "physical_nvme_gib": round(nvme_bytes / (1024.0**3), 4),
        "parity_exact": parity_ok,
        "logits_sha256": logits_sha,
        "routes_sha256": routes_sha,
        "generated_token_ids": gen_ids,
        "mem_avail_before_mib": round(avail_mib, 1),
        "mem_avail_after_mib": round(mem_after["MemAvailable_kB"] / 1024.0, 1),
        "swap_used_before_mib": round(swap_before, 1),
        "swap_used_after_mib": round(swap_after, 1),
        "swap_delta_mib": round(swap_after - swap_before, 1),
        "temp_before_c": temp_before,
        "temp_after_c": temp_after,
        "throttled_before": throt_before,
        "throttled_after": throt_after,
    }
    with (OUT_DIR / "trials.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")
    (OUT_DIR / f"{tag}_summary.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")
    print(
        f"[dir3.1-safe] DONE {tag}: wall={wall_s:.2f}s prompt={prompt_s:.2f}s gen={gen_s:.2f}s "
        f"decode={rec['decode_s_per_tok']:.2f} s/tok hit={hit_rate*100:.2f}% "
        f"logical={rec['logical_gib']:.2f} GiB nvme={rec['physical_nvme_gib']:.2f} GiB "
        f"swap_delta={rec['swap_delta_mib']:+.1f} MiB temp={temp_after}C parity={parity_ok}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
