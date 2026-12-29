#!/usr/bin/env python3
"""Automated Live End-to-End Hardware Test for `workbench.py` on Raspberry Pi 5.

Starts the Phase 4 HTTP Weight-Editing Workbench against the real 67.91 GB 284B `SUBI4ST` store
and freestanding zero-libc ARM64 engine, exercises every REST endpoint (`/`, `/api/health`,
`/api/patches`, `/api/presets`, `/api/spectrum`, `/api/compare`, `/api/merge`, `/api/run`),
and saves `workbench_live_verification.json`.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def http_get(base: str, path: str) -> Any:
    with urllib.request.urlopen(base + path, timeout=180) as resp:
        ctype = resp.headers.get("Content-Type", "")
        raw = resp.read().decode("utf-8")
        return json.loads(raw) if "application/json" in ctype else raw


def http_post(base: str, path: str, payload: dict[str, Any]) -> Any:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        base + path,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=300) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8788)
    ap.add_argument("--edit-dir", type=Path, default=ROOT / "edit_out")
    ap.add_argument(
        "--store",
        type=Path,
        default=Path("/home/christian/substrate-pi5-v2/models/INTELLECT-4-43L-r2/intellect-4-i4-iq1s-q8.store"),
    )
    ap.add_argument(
        "--tokenizer",
        type=Path,
        default=Path("/home/christian/substrate-pi5-v2/intellect4/tokenizer/tokenizer.json"),
    )
    args = ap.parse_args()

    base_url = f"http://127.0.0.1:{args.port}"
    proc = subprocess.Popen(
        [
            sys.executable,
            str(HERE / "workbench.py"),
            "--host", "127.0.0.1",
            "--port", str(args.port),
            "--edit-dir", str(args.edit_dir),
            "--store", str(args.store),
            "--tokenizer", str(args.tokenizer),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    t0 = time.time()
    try:
        health = None
        for _ in range(60):
            try:
                health = http_get(base_url, "/api/health")
                if health.get("ok"):
                    break
            except Exception:
                time.sleep(0.5)
        if not health or not health.get("ok"):
            raise RuntimeError("Workbench failed to come up within 30s")

        html = http_get(base_url, "/")
        assert "Substrate GPU-to-Pi Weight-Editing Workbench" in html

        patches = http_get(base_url, "/api/patches")
        presets = http_get(base_url, "/api/presets")
        spectrum = http_get(base_url, "/api/spectrum")
        assert len(spectrum["eigvals_l42"]) == 2048

        preset_map = {p["name"]: p for p in presets["presets"]}
        wow_p = preset_map["wow_exact_transcript"]
        cmp_res = http_post(
            base_url,
            "/api/compare",
            {
                "preset": "wow_exact_transcript",
                "prompt": wow_p["prompt"],
                "max_new": 4,
                "patches": ["wow_peak_u_shared.subp", "dakota_duha.subp", "enterprise_10.subp"],
            },
        )
        assert cmp_res["used_kv_snapshot"] is True
        assert cmp_res["patched"]["generated_text"].lstrip().startswith("U"), f"Unexpected Wow patched: {cmp_res}"

        merge_res = http_post(
            base_url,
            "/api/merge",
            {
                "patches": ["wow_peak_u_shared.subp", "dakota_duha.subp", "enterprise_10.subp"],
                "out_name": "combined_3domain_bundle.subp",
            },
        )
        assert merge_res["n_records"] == 3

        dak_p = preset_map["dakota_wowapi_wan_duha"]
        merged_run = http_post(
            base_url,
            "/api/run",
            {
                "preset": "dakota_wowapi_wan_duha",
                "prompt": dak_p["prompt"],
                "max_new": 6,
                "patches": ["combined_3domain_bundle.subp"],
            },
        )
        assert merged_run["generated_text"].lstrip().startswith("thou hast"), f"Unexpected Dakota merged: {merged_run}"

        summary = {
            "ok": True,
            "elapsed_seconds": round(time.time() - t0, 2),
            "health": health,
            "html_bytes": len(html.encode("utf-8")),
            "n_patches_listed": len(patches["patches"]),
            "spectrum_len": len(spectrum["eigvals_l42"]),
            "live_compare_wow_3stack": cmp_res,
            "merged_bundle": merge_res,
            "live_run_dakota_merged_bundle": merged_run,
        }
        out_f = args.edit_dir / "workbench_live_verification.json"
        out_f.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[Workbench Verify PASS] {out_f} in {summary['elapsed_seconds']}s", flush=True)
        return 0
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()


if __name__ == "__main__":
    sys.exit(main())
