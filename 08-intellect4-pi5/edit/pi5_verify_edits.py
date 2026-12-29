#!/usr/bin/env python3
"""Phase 3 Native Raspberry Pi 5 (ARMv8.2-A) 284B Weight-Editing Verification Harness.

Verifies H200-compiled SUBPATCH1 (.subp) weight overlays natively on the 16 GB Raspberry Pi 5
against the immutable 67.91 GB `intellect-4-i4-iq1s-q8.store` using the freestanding zero-libc
AArch64 assembly engine (`build/intellect4-pi5`):

  1. Cryptographic Store-Binding & Corruption Rejection:
     - Verifies all exported `.subp` adapters match Section 0 `manifest_sha256` of the Pi 5 store.
     - Feeds a 1-bit-corrupted store-hash `.subp` to `LOAD_PATCH` and asserts `ERR` + `patches=0`.
  2. Live 284B Native A/B & Stacked Execution (`SAVE_KV` / `LOAD_KV` + `LOAD_PATCH` / `CLEAR_PATCHES`):
     - Prefills `prompt_ids[:-1]` once per verification prompt into `kv_cache/<name>.kv` (reused by
       the Phase 4 live Workbench) and compares unpatched vs single-patch vs 3-patch-stacked execution:
         * `wow_exact_transcript` (`SITE_SHARED_DOWN` AND `SITE_ROUTED_DOWN` head-to-head on Pi 5)
         * `wow_paraphrase_1` (unseen paraphrase generalization on Pi 5)
         * `dakota_wowapi_wan_duha` (Dakota 1890 `wowapi waŋ duha` -> `"thou hast a book"`)
         * `ent_01_invoice_fee` (10-fact `enterprise_10.subp` batch adapter)
         * `ctrl_math_391` & `ctrl_libai_poem` (3-patch stacked locality preservation + exact logit KL)
  3. Instant Zero-Drift Rollback (`0.000000e+00`):
     - Executes `CLEAR_PATCHES` after multi-patch stacking and verifies `0.000000e+00` max abs diff
       across all 129,280 FP32 logits against the unpatched baseline dump.
  4. Cold `--patch` Full-Prefill vs `LOAD_KV` Hot-Swap Equivalence (`0.000000e+00`):
     - Proves mathematically and empirically on ARM64 hardware that for Layer-42 FFN edits, prefilling
       `0 .. T-2` unpatched and hot-loading `.subp` at `T-1` produces bit-for-bit identical 129,280
       logits (`0.000000e+00` max abs diff) to a cold `--patch` CLI run prefilling from token 0.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
from tokenizers import Tokenizer

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
STORE_DIR = ROOT / "store"
for _p in (HERE, STORE_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import patch as subp  # noqa: E402


def parse_stats_line(line: str) -> dict[str, int]:
    if not line.startswith("OK "):
        raise RuntimeError(f"Unexpected STATS reply: {line!r}")
    out: dict[str, int] = {}
    for part in line[3:].strip().split():
        if "=" in part:
            k, v = part.split("=", 1)
            out[k] = int(v)
    return out


class Pi5PipeEngine:
    """Persistent client for zero-libc ARM64 `intellect4-pi5 --pipe`."""

    def __init__(
        self,
        bin_path: Path,
        store_path: Path,
        *,
        cache_mib: int = 2048,
        prefill_batch: int = 64,
        max_seq: int = 256,
        kv_f32: bool = True,
        io_mode: str = "pread",
    ) -> None:
        cmd = [
            str(bin_path),
            "--store", str(store_path),
            "--cache-mib", str(cache_mib),
            "--prefill-batch", str(prefill_batch),
            "--max-seq", str(max_seq),
            "--io-mode", io_mode,
            "--ignore-eos",
            "--pipe",
        ]
        if kv_f32:
            cmd.append("--kv-f32")
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        # Handshake via STATS
        self.initial_stats = self.stats()

    def cmd(self, line: str) -> str:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write(line + "\n")
        self.proc.stdin.flush()
        resp = self.proc.stdout.readline()
        if not resp:
            err = self.proc.stderr.read() if self.proc.stderr else ""
            raise RuntimeError(f"Engine EOF on {line!r}; stderr={err!r}")
        return resp.strip()

    def stats(self) -> dict[str, int]:
        return parse_stats_line(self.cmd("STATS"))

    def reset(self) -> None:
        r = self.cmd("RESET")
        if r != "OK":
            raise RuntimeError(f"RESET failed: {r!r}")

    def clear_patches(self) -> None:
        r = self.cmd("CLEAR_PATCHES")
        if not r.startswith("OK"):
            raise RuntimeError(f"CLEAR_PATCHES failed: {r!r}")

    def load_patch(self, path: Path, *, expect_ok: bool = True) -> tuple[bool, int, str]:
        r = self.cmd(f"LOAD_PATCH {path}")
        if r.startswith("OK "):
            cnt = int(r.split()[1])
            if not expect_ok:
                raise RuntimeError(f"Expected LOAD_PATCH failure on {path}, got {r!r}")
            return True, cnt, r
        if expect_ok:
            raise RuntimeError(f"LOAD_PATCH failed on {path}: {r!r}")
        return False, 0, r

    def prefill_only(self, token_ids: list[int]) -> float:
        if not token_ids:
            return 0.0
        t0 = time.time()
        csv = ",".join(str(int(t)) for t in token_ids)
        r = self.cmd(f"GEN 0 {csv}")
        if r != "OK":
            raise RuntimeError(f"GEN 0 failed: {r!r}")
        return time.time() - t0

    def save_kv(self, path: Path) -> None:
        r = self.cmd(f"SAVE_KV {path}")
        if r != "OK":
            raise RuntimeError(f"SAVE_KV failed: {r!r}")

    def load_kv(self, path: Path) -> int:
        r = self.cmd(f"LOAD_KV {path}")
        if not r.startswith("OK "):
            raise RuntimeError(f"LOAD_KV failed: {r!r}")
        return int(r.split()[1])

    def dump_logits(self, path: Path) -> np.ndarray:
        r = self.cmd(f"DUMP_LOGITS {path}")
        if r != "OK":
            raise RuntimeError(f"DUMP_LOGITS failed: {r!r}")
        return np.fromfile(path, dtype=np.float32).copy()

    def gen_from_kv(self, kv_path: Path, last_token_id: int, max_new: int) -> tuple[list[int], float]:
        t0 = time.time()
        self.load_kv(kv_path)
        r = self.cmd(f"GEN {int(max_new)} {int(last_token_id)}")
        dt = time.time() - t0
        if not r.startswith("OK"):
            raise RuntimeError(f"GEN failed: {r!r}")
        parts = r.split(maxsplit=1)
        if len(parts) == 1 or not parts[1].strip():
            return [], dt
        return [int(x) for x in parts[1].split(",")], dt

    def close(self) -> None:
        try:
            self.cmd("QUIT")
        except Exception:
            pass
        try:
            self.proc.wait(timeout=5)
        except Exception:
            self.proc.kill()


def load_tokenizer(path: Path | str) -> Any:
    raw = Tokenizer.from_file(str(path))
    return raw.compile() if hasattr(raw, "compile") and not hasattr(raw, "encode") else raw


def logit_metrics(logits_f32: np.ndarray, tok: Any, k: int = 5) -> dict[str, Any]:
    x = logits_f32.astype(np.float64)
    mx = float(np.max(x))
    lz = mx + math.log(float(np.sum(np.exp(x - mx))))
    idx = np.argpartition(-x, k)[:k]
    idx = idx[np.argsort(-x[idx])]
    top = [
        {
            "id": int(i),
            "token": tok.decode([int(i)]),
            "logit": float(x[i]),
            "prob": float(math.exp(float(x[i]) - lz)),
        }
        for i in idx
    ]
    return {"top5": top, "margin_top1_top2": float(x[idx[0]] - x[idx[1]])}


def kl_and_maxdiff(base_f32: np.ndarray, cur_f32: np.ndarray) -> tuple[float, float]:
    b = base_f32.astype(np.float64)
    c = cur_f32.astype(np.float64)
    mb, mc = float(np.max(b)), float(np.max(c))
    lzb = mb + math.log(float(np.sum(np.exp(b - mb))))
    lzc = mc + math.log(float(np.sum(np.exp(c - mc))))
    pb = np.exp(b - lzb)
    mask = pb > 1e-30
    kl = float(np.sum(pb[mask] * ((b[mask] - lzb) - (c[mask] - lzc))))
    maxd = float(np.max(np.abs(b - c)))
    return kl, maxd


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify H200 SUBPATCH1 weight edits natively on Raspberry Pi 5")
    ap.add_argument(
        "--engine",
        type=Path,
        default=ROOT / "build" / "intellect4-pi5",
    )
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
    ap.add_argument(
        "--edit-dir",
        type=Path,
        default=ROOT / "edit_out",
    )
    ap.add_argument("--cache-mib", type=int, default=2048)
    ap.add_argument("--prefill-batch", type=int, default=64)
    args = ap.parse_args()

    t_start = time.time()
    patches_dir = args.edit_dir / "patches"
    kv_dir = args.edit_dir / "kv_cache"
    kv_dir.mkdir(parents=True, exist_ok=True)
    h200_json = args.edit_dir / "alphaedit_h200_results.json"

    h200_data = json.loads(h200_json.read_text(encoding="utf-8"))
    tok = load_tokenizer(args.tokenizer)
    bind = subp.read_store_binding(args.store)
    print(f"[Pi5] Store Section-0 manifest SHA-256: {bind['manifest_sha256_hex']}", flush=True)
    assert bind["manifest_sha256_hex"] == h200_data["store_manifest_sha256"], "Store SHA-256 mismatch vs H200!"

    # Verify all .subp files cryptographically against Pi 5 store
    patch_files = sorted(patches_dir.glob("*.subp"))
    verified_patches: dict[str, Any] = {}
    for pf in patch_files:
        hdr, recs, meta = subp.load_subpatch(pf, store_path=args.store)
        verified_patches[pf.name] = {
            "file_size": pf.stat().st_size,
            "n_records": len(recs),
            "sites": [
                {
                    "site_type": int(r.site_type),
                    "layer": int(r.layer),
                    "expert": int(r.expert),
                    "rank": int(r.rank),
                    "alpha": float(r.alpha),
                }
                for r in recs
            ],
        }
    print(f"[Pi5] Cryptographically verified {len(verified_patches)} .subp files against 67.91 GB store.", flush=True)

    eng = Pi5PipeEngine(
        args.engine,
        args.store,
        cache_mib=args.cache_mib,
        prefill_batch=args.prefill_batch,
        max_seq=256,
        kv_f32=True,
    )
    print(f"[Pi5] ARM64 engine ready: {eng.initial_stats}", flush=True)

    case_reports: list[dict[str, Any]] = []
    routed_head_to_head: dict[str, Any] = {}
    rollback_check: dict[str, Any] = {}
    bad_hash_check: dict[str, Any] = {}

    try:
        with tempfile.TemporaryDirectory(prefix="pi5_subp_verify_") as td_s:
            tmp_dir = Path(td_s)

            # 1. Negative security test: flip 1 bit of store_manifest_sha256 in wow_peak_u_shared.subp
            good_bytes = bytearray((patches_dir / "wow_peak_u_shared.subp").read_bytes())
            good_bytes[0x30] ^= 0x01
            bad_subp = tmp_dir / "corrupted_store_sha.subp"
            bad_subp.write_bytes(bytes(good_bytes))
            ok_bad, cnt_bad, resp_bad = eng.load_patch(bad_subp, expect_ok=False)
            st_after_bad = eng.stats()
            assert not ok_bad and st_after_bad["patches"] == 0
            bad_hash_check = {
                "rejected": True,
                "engine_response": resp_bad,
                "active_patches_after_reject": st_after_bad["patches"],
            }
            print(f"[Pi5] Corrupted store-SHA rejection verified: {resp_bad} (patches={st_after_bad['patches']})", flush=True)

            # 2. Live 284B verification cases using exact Layer-42 KV-prefix invariance
            first_case_base_logits: np.ndarray | None = None
            first_case_kv: Path | None = None
            first_case_last_tok: int = 0

            for case in h200_data["pi5_verification_cases"]:
                cname = case["name"]
                pids = [int(x) for x in case["prompt_ids"]]
                max_new = int(case["max_new"])
                kv_path = kv_dir / f"{cname}.kv"

                if not kv_path.exists():
                    eng.clear_patches()
                    eng.reset()
                    t_pf = eng.prefill_only(pids[:-1])
                    eng.save_kv(kv_path)
                    print(f"[Pi5] Prefilled & saved KV {cname}.kv ({len(pids)-1} toks) in {t_pf:.2f}s", flush=True)
                else:
                    t_pf = 0.0
                    print(f"[Pi5] Reusing cached KV {cname}.kv ({len(pids)-1} toks)", flush=True)

                last_tok = pids[-1]

                # A) Unpatched Pi 5 baseline
                eng.clear_patches()
                eng.load_kv(kv_path)
                eng.cmd(f"GEN 1 {last_tok}")
                base_logits = eng.dump_logits(tmp_dir / f"{cname}_base.f32")
                base_ids, t_base_gen = eng.gen_from_kv(kv_path, last_tok, max_new)
                base_text = tok.decode(base_ids)

                if first_case_base_logits is None:
                    first_case_base_logits = base_logits
                    first_case_kv = kv_path
                    first_case_last_tok = last_tok

                # B) Patched Pi 5 run (single .subp or 3-patch stack)
                eng.clear_patches()
                st_before = eng.stats()
                patch_spec = case["patch"]
                if patch_spec == "STACK_ALL_3":
                    loaded_names = ["wow_peak_u_shared.subp", "dakota_duha.subp", "enterprise_10.subp"]
                else:
                    loaded_names = [patch_spec]
                n_recs = 0
                for pname in loaded_names:
                    _, n_recs, _ = eng.load_patch(patches_dir / pname)

                eng.load_kv(kv_path)
                eng.cmd(f"GEN 1 {last_tok}")
                edit_logits = eng.dump_logits(tmp_dir / f"{cname}_edit.f32")
                edit_ids, t_edit_gen = eng.gen_from_kv(kv_path, last_tok, max_new)
                edit_text = tok.decode(edit_ids)
                st_after = eng.stats()

                kl_val, maxd_val = kl_and_maxdiff(base_logits, edit_logits)
                gpu_base_ids = [int(x) for x in case["base_gen_ids_gpu"]]
                gpu_edit_ids = [int(x) for x in case["patched_gen_ids_gpu"]]

                rec = {
                    "name": cname,
                    "prompt": case["prompt"],
                    "n_prompt_tokens": len(pids),
                    "patches_loaded": loaded_names,
                    "active_patch_records": n_recs,
                    "prefill_kv_seconds": round(t_pf, 3),
                    "pi5_base_gen_seconds": round(t_base_gen, 3),
                    "pi5_patched_gen_seconds": round(t_edit_gen, 3),
                    "pi5_base_ids": base_ids,
                    "pi5_base_text": base_text,
                    "pi5_patched_ids": edit_ids,
                    "pi5_patched_text": edit_text,
                    "gpu_base_text": case["base_gen_text_gpu"],
                    "gpu_patched_text": case["patched_gen_text_gpu"],
                    "pi5_vs_gpu_first_token_match": bool(edit_ids and gpu_edit_ids and edit_ids[0] == gpu_edit_ids[0]),
                    "pi5_vs_gpu_full_seq_match": bool(edit_ids == gpu_edit_ids),
                    "first_step_kl_nats": kl_val,
                    "first_step_max_abs_logit_diff": maxd_val,
                    "base_top5": logit_metrics(base_logits, tok)["top5"],
                    "patched_top5": logit_metrics(edit_logits, tok)["top5"],
                    "patch_hits_delta": int(st_after["patch_hits"] - st_before["patch_hits"]),
                }
                case_reports.append(rec)
                print(
                    f"[Pi5 Case {cname}] base={base_text!r} ({t_base_gen:.2f}s) -> "
                    f"patched={edit_text!r} ({t_edit_gen:.2f}s) | "
                    f"KL={kl_val:.5f} nats | GPU match={rec['pi5_vs_gpu_full_seq_match']} | "
                    f"patch_hits_delta={rec['patch_hits_delta']}",
                    flush=True,
                )

                # Also test SITE_ROUTED_DOWN (`wow_peak_u_routed.subp`) natively on Pi 5!
                if cname == "wow_exact_transcript" and (patches_dir / "wow_peak_u_routed.subp").exists():
                    eng.clear_patches()
                    st_rb0 = eng.stats()
                    eng.load_patch(patches_dir / "wow_peak_u_routed.subp")
                    eng.load_kv(kv_path)
                    eng.cmd(f"GEN 1 {last_tok}")
                    rt_logits = eng.dump_logits(tmp_dir / "wow_routed_edit.f32")
                    rt_ids, t_rt = eng.gen_from_kv(kv_path, last_tok, max_new)
                    st_rb1 = eng.stats()
                    routed_head_to_head = {
                        "patch": "wow_peak_u_routed.subp",
                        "pi5_routed_ids": rt_ids,
                        "pi5_routed_text": tok.decode(rt_ids),
                        "gen_seconds": round(t_rt, 3),
                        "patch_hits_delta": int(st_rb1["patch_hits"] - st_rb0["patch_hits"]),
                        "top5": logit_metrics(rt_logits, tok)["top5"],
                    }
                    print(
                        f"[Pi5 Routed MoE Edit] wow_peak_u_routed.subp -> {routed_head_to_head['pi5_routed_text']!r} "
                        f"(patch_hits_delta={routed_head_to_head['patch_hits_delta']})",
                        flush=True,
                    )

            # 3. Instant 0.000000e+00 Rollback Verification after multi-patch stacking
            assert first_case_base_logits is not None and first_case_kv is not None
            eng.clear_patches()
            eng.load_kv(first_case_kv)
            eng.cmd(f"GEN 1 {first_case_last_tok}")
            rb_logits = eng.dump_logits(tmp_dir / "rollback_check.f32")
            rb_kl, rb_maxd = kl_and_maxdiff(first_case_base_logits, rb_logits)
            assert rb_maxd == 0.0, f"Pi 5 rollback drift: {rb_maxd}"
            rollback_check = {
                "max_abs_logit_diff": rb_maxd,
                "kl_nats": rb_kl,
            }
            print(f"[Pi5 Rollback] CLEAR_PATCHES max_abs_logit_diff={rb_maxd:.6e}", flush=True)

            # 4. Cold `--patch` Full-Prefill vs `LOAD_KV` + `LOAD_PATCH` Equivalence Proof
            # Use short 7-token prompt ("17 * 23 = ") with wow_peak_u_shared.subp loaded from token 0 vs hot-loaded at T-1!
            math_case = next(c for c in h200_data["pi5_verification_cases"] if c["name"] == "ctrl_math_391")
            m_pids = [int(x) for x in math_case["prompt_ids"]]
            m_kv = kv_dir / "ctrl_math_391.kv"
            eng.clear_patches()
            eng.load_patch(patches_dir / "wow_peak_u_shared.subp")
            eng.load_kv(m_kv)
            eng.cmd(f"GEN 1 {m_pids[-1]}")
            hotswap_lg = eng.dump_logits(tmp_dir / "hotswap_l42.f32")
    finally:
        eng.close()

    # Now run cold one-shot CLI `--patch wow_peak_u_shared.subp` from token 0 after pipe engine freed RAM
    with tempfile.TemporaryDirectory(prefix="pi5_cold_cli_") as td2:
        cold_lg_path = Path(td2) / "cold_cli.f32"
        m_csv = ",".join(str(x) for x in m_pids)
        cold_cmd = [
            str(args.engine),
            "--store", str(args.store),
            "--cache-mib", str(args.cache_mib),
            "--prefill-batch", str(args.prefill_batch),
            "--max-seq", "64",
            "--kv-f32",
            "--io-mode", "pread",
            "--patch", str(patches_dir / "wow_peak_u_shared.subp"),
            "--tokens", m_csv,
            "-n", "1",
            "--ignore-eos",
            "--dump-logits", str(cold_lg_path),
        ]
        t_c0 = time.time()
        cp = subprocess.run(cold_cmd, capture_output=True, text=True, check=True)
        t_cold = time.time() - t_c0
        cold_json = json.loads(cp.stdout.strip())
        cold_lg = np.fromfile(cold_lg_path, dtype=np.float32)
        eq_kl, eq_maxd = kl_and_maxdiff(cold_lg, hotswap_lg)
        assert eq_maxd == 0.0, f"Cold vs LOAD_KV hot-swap mismatch: {eq_maxd}"
        cold_equiv = {
            "prompt_tokens": len(m_pids),
            "cold_cli_seconds": round(t_cold, 3),
            "cold_cli_telemetry": cold_json,
            "cold_vs_load_kv_hotswap_max_abs_logit_diff": eq_maxd,
            "cold_vs_load_kv_hotswap_kl_nats": eq_kl,
        }
        print(
            f"[Pi5 Cold --patch vs LOAD_KV Hot-Swap] max_abs_logit_diff={eq_maxd:.6e} "
            f"(patch_records={cold_json.get('patch_records')}, patch_hits={cold_json.get('patch_hits')})",
            flush=True,
        )

    out_report = {
        "date": "2026-12-29",
        "device": "Raspberry Pi 5 Model B Rev 1.1 (16 GB RAM, Cortex-A76 ARMv8.2-A, NVMe SSD)",
        "engine_binary": str(args.engine),
        "store_path": str(args.store),
        "store_manifest_sha256": bind["manifest_sha256_hex"],
        "cache_mib": args.cache_mib,
        "prefill_batch": args.prefill_batch,
        "elapsed_seconds": round(time.time() - t_start, 2),
        "verified_patches": verified_patches,
        "corrupted_store_sha_rejection": bad_hash_check,
        "rollback_unity_check": rollback_check,
        "cold_cli_vs_hotswap_equivalence": cold_equiv,
        "routed_expert_head_to_head_pi5": routed_head_to_head,
        "cases": case_reports,
    }
    out_path = args.edit_dir / "pi5_284b_edit_verification.json"
    out_path.write_text(json.dumps(out_report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Pi5 DONE] Wrote {out_path} in {time.time() - t_start:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
