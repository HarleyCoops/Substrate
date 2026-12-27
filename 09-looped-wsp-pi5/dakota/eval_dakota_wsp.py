#!/usr/bin/env python3
"""Native Raspberry Pi 5 ARM64 Evaluation & Parity Suite for Dakota1890 Weight-Space Programs.

Executes all 3 analytically compiled Dakota1890 looped transformers (`dakota_ortho.wsp`,
`dakota_syllabify.wsp`, `dakota_morph.wsp`) + all 8 Weight-Space Surgery variants natively
on the UNCHANGED 42,112-byte zero-libc ARMv8.2-A assembly binary `build/wsp-pi5`.

Evaluates directly against held-out Riggs (1890) `Dakota1890/lexgym` tasks (NEVER seen
when deriving phonological rules):
  - All 1,446 held-out unseen `syllabify` words (exact match, LexGym reward, boundary F1,
    stress accuracy, letters_ok, and causal ablations via `disable_onset_clusters` & `stress_initial_2w`)
  - All 482 held-out unseen `inflect` verbs (exact match, set F1, loose F1, first-form hit)
  - Full `dakota_ortho` canon() parity across Riggs words + VLM variant stress tests +
    all 3 dialect/orthography surgical edits (`riggs_to_slo`, `loose_ng`, `dakota_to_lakota`)
  - Full `dakota_morph` paradigm & surgery verification (`dakota_to_lakota`,
    `disable_animate_pi`, `disable_ablaut`)
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import re
import statistics
import subprocess
import sys
import tempfile
import time
import unicodedata
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
STORE_DIR = ROOT / "store"
PI_DIR = ROOT / "pi"
for d in (HERE, STORE_DIR, PI_DIR):
    if str(d) not in sys.path:
        sys.path.insert(0, str(d))

import benchmark as bm  # noqa: E402
import compile_morph as cm  # noqa: E402
import compile_ortho as co  # noqa: E402
import compile_syllabify as cs  # noqa: E402


# ---- Self-contained exact copy of Dakota1890/lexgym/scoring.py & orthography.py ----
_VARIANT_MAP = co.VARIANT_MAP
_ACCENT_RE = re.compile("[" + re.escape("".join(co.ACCENT_MARKS)) + "]")
_TRANS = str.maketrans(_VARIANT_MAP)


def riggs_canon(text: str) -> str:
    t = unicodedata.normalize("NFC", text or "").lower().translate(_TRANS)
    t = _ACCENT_RE.sub("'", t)
    return re.sub(r"\s+", " ", t).strip()


def riggs_plain(text: str) -> str:
    return riggs_canon(text).replace("-", "").replace("'", "")


def riggs_loose(text: str) -> str:
    return riggs_plain(text).replace("ŋ", "n").replace(" ", "")


def _set_f1(pred: set[str], gold: set[str]) -> float:
    if not pred or not gold:
        return 0.0
    tp = len(pred & gold)
    if not tp:
        return 0.0
    p, r = tp / len(pred), tp / len(gold)
    return 2.0 * p * r / (p + r)


def _cuts(syllables: list[str]) -> set[int]:
    out, pos = set(), 0
    for s in syllables[:-1]:
        pos += len(s)
        out.add(pos)
    return out


def score_syllabify(pred_str: str, gold_str: str) -> dict[str, float]:
    cand = riggs_canon(pred_str).replace(" ", "")
    letters_ok = float(riggs_plain(cand) == riggs_plain(gold_str))
    exact = float(cand == gold_str)
    led = {"exact": exact, "letters_ok": letters_ok, "boundary_f1": 0.0, "stress_ok": 0.0}
    if not letters_ok:
        return {**led, "raw": 0.0}
    parts = cand.split("-")
    syl = [p.replace("'", "") for p in parts]
    stressed = [i for i, p in enumerate(parts) if "'" in p]
    gold_parts = gold_str.split("-")
    gold_syl = [p.replace("'", "") for p in gold_parts]
    gold_stress = next((i for i, p in enumerate(gold_parts) if "'" in p), 0)
    pc, gc = _cuts(syl), _cuts(gold_syl)
    led["boundary_f1"] = 1.0 if not pc and not gc else _set_f1({str(c) for c in pc}, {str(c) for c in gc})

    def pos(sy: list[str], i: int) -> int:
        return sum(len(s) for s in sy[: i + 1])

    led["stress_ok"] = float(len(stressed) == 1 and pos(syl, stressed[0]) == pos(gold_syl, gold_stress))
    return {**led, "raw": 1.0 if exact else 0.6 * led["boundary_f1"] + 0.2 * led["stress_ok"]}


def run_wsp_fast(engine_bin: Path, wsp_path: Path, toks: list[list[int]], workdir: Path, tag: str) -> tuple[dict[str, Any], list[int]]:
    arr = np.asarray(toks, dtype="<u4")
    tpath = workdir / f"t_{tag}.u32"
    tpath.write_bytes(arr.tobytes())
    try:
        res = subprocess.run(
            [str(engine_bin), "--store", str(wsp_path), "--tokens-file", str(tpath)],
            capture_output=True,
            text=True,
            check=True,
        )
        meta = json.loads(res.stdout)
        return meta, meta["out_ids"]
    finally:
        tpath.unlink(missing_ok=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate Dakota1890 Weight-Space Programs natively on Pi 5 wsp-pi5")
    ap.add_argument("--heldout", type=Path, required=True, help="Path to Dakota1890 eval_heldout_rule.jsonl")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "pi" / "results" / "2026-12-27-dakota-wsp")
    ap.add_argument("--workers", type=int, default=4, help="Parallel worker threads across Pi 5 cores")
    args = ap.parse_args()

    engine_bin = ROOT / "build" / "wsp-pi5"
    if not engine_bin.exists():
        raise SystemExit(f"error: missing {engine_bin}; build with 'make'")

    store_dir = ROOT / "build" / "stores"
    print("[pack] Compiling and verifying all 11 Dakota1890 SUBWSP1 stores...")
    so = co.pack_all_ortho(store_dir)
    ss = cs.pack_all_syllabify(store_dir)
    sm = cm.pack_all_morph(store_dir)

    dev = bm.collect_device_info(engine_bin)
    print(f"[host] {dev['device_model']} | engine={dev['engine_bytes']} B | zero_libc={dev['engine_zero_libc']} | sha256={dev['engine_sha256'][:16]}")

    rows = [json.loads(ln) for ln in args.heldout.open(encoding="utf-8")]
    syl_rows = [r for r in rows if r["task"] == "syllabify"]
    inf_rows = [r for r in rows if r["task"] == "inflect"]
    print(f"[data] Held-out unseen Dakota1890 tasks: syllabify={len(syl_rows)}, inflect={len(inf_rows)}")

    tmp = Path(tempfile.mkdtemp(prefix="dakota_wsp_pi5_"))

    # =========================================================================
    # 1. dakota_ortho.wsp: Riggs canon parity + VLM variants + 3 surgeries
    # =========================================================================
    print("\n--- 1. dakota_ortho.wsp on ARM64 wsp-pi5 ---")
    ortho_samples = [r["answer"] for r in syl_rows[:300]] + [
        "A-hi’yo-ka-šiŋ", "Wa-ći'-pi", "a-hda'-ta", "bdu-ha", "mda",
        "da-ko'-ta", "ka-ȟa-ŋ", "o-kšaŋ-kšaŋ", "ćaŋ-ṭe'", "wa-żiŋ",
    ]
    wsp_ortho = store_dir / "dakota_ortho.wsp"

    def eval_ortho_item(idx_raw: tuple[int, str]):
        idx, raw = idx_raw
        toks = co.tokenize_ortho(raw)
        meta, ids = run_wsp_fast(engine_bin, wsp_ortho, toks, tmp, f"o_{idx}")
        got = co.decode_ortho(ids)
        exp = riggs_canon(raw)
        return got == exp, meta["elapsed_ns"] / 1e6

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        o_res = list(ex.map(eval_ortho_item, enumerate(ortho_samples)))
    o_ok = sum(1 for ok, _ in o_res if ok)
    o_ms = [ms for _, ms in o_res]
    print(f"  [baseline canon()] {o_ok}/{len(ortho_samples)} exact ({100*o_ok/len(ortho_samples):.2f}%), mean={statistics.mean(o_ms):.3f} ms, median={statistics.median(o_ms):.3f} ms")
    assert o_ok == len(ortho_samples), "dakota_ortho baseline parity failed!"

    ortho_surgery_checks = []
    for surg, sample, exp in [
        ("riggs_to_slo", "a-ći-śa-źa-ḣa-ġa", "a-či-ša-ža-ȟa-ǧa"),
        ("riggs_to_slo", "wa-ći'-pi", "wa-či'-pi"),
        ("loose_ng", "a-ka-kaŋ", "a-ka-kan"),
        ("dakota_to_lakota", "ahdata", "aglata"),
        ("dakota_to_lakota", "ahdaksins", "aglaksins"),
        ("dakota_to_lakota", "bduha", "bluha"),
        ("dakota_to_lakota", "mda", "mna"),
        ("dakota_to_lakota", "dakota", "lakota"),
        ("dakota_to_lakota", "wa-ći'-pi", "wa-či'-pi"),
    ]:
        wsp_s = store_dir / f"dakota_ortho_{surg}.wsp"
        meta, ids = run_wsp_fast(engine_bin, wsp_s, co.tokenize_ortho(sample), tmp, f"os_{surg}")
        got = co.decode_ortho(ids)
        ok = got == exp
        assert ok, f"ortho/{surg} mismatch: {sample} -> {got} != {exp}"
        ortho_surgery_checks.append({
            "surgery": surg, "weights_modified": so[surg]["weights_modified"],
            "input": sample, "output": got, "expected": exp, "ok": ok,
            "elapsed_ms": round(meta["elapsed_ns"] / 1e6, 4),
        })
        print(f"  [{surg:16s} ({so[surg]['weights_modified']:2d}w)] {sample:16s} -> {got:16s} ({meta['elapsed_ns']/1e6:.3f} ms) PASS")

    # =========================================================================
    # 2. dakota_syllabify.wsp: ALL 1,446 held-out unseen Riggs words + 2 surgeries
    # =========================================================================
    print("\n--- 2. dakota_syllabify.wsp on ALL 1,446 Held-Out Unseen Riggs Words (ARM64 wsp-pi5) ---")
    syl_results: dict[str, Any] = {}
    for variant, wsp_name in [
        ("baseline", "dakota_syllabify.wsp"),
        ("disable_onset_clusters", "dakota_syllabify_disable_onset_clusters.wsp"),
        ("stress_initial_2w", "dakota_syllabify_stress_initial_2w.wsp"),
    ]:
        wsp_p = store_dir / wsp_name
        t0 = time.perf_counter()

        def eval_syl_row(idx_row: tuple[int, dict]):
            idx, r = idx_row
            w = r["prompt"].split(":")[-1].strip()
            toks = cs.tokenize_syllabify(w)
            meta, ids = run_wsp_fast(engine_bin, wsp_p, toks, tmp, f"s_{variant}_{idx}")
            pred = cs.decode_syllabify(w, ids)
            sc = score_syllabify(pred, r["answer"])
            return {
                "word": w, "gold": r["answer"], "pred": pred,
                "sc": sc, "ms": meta["elapsed_ns"] / 1e6,
                "loops": meta["loops_executed"], "budget": meta["loops_budget"],
                "early": meta["early_stopped"],
            }

        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
            items = list(ex.map(eval_syl_row, enumerate(syl_rows)))

        wall_s = time.perf_counter() - t0
        n = len(items)
        exact = sum(x["sc"]["exact"] for x in items) / n
        reward = sum(x["sc"]["raw"] for x in items) / n
        bf1 = sum(x["sc"]["boundary_f1"] for x in items) / n
        sok = sum(x["sc"]["stress_ok"] for x in items) / n
        lok = sum(x["sc"]["letters_ok"] for x in items) / n
        ms_list = [x["ms"] for x in items]
        loops_list = [x["loops"] for x in items]
        early_rate = sum(1 for x in items if x["early"]) / n

        syl_results[variant] = {
            "n_heldout": n,
            "store_bytes": ss[variant]["file_size"],
            "nnz": ss[variant]["total_nnz"],
            "weights_modified": ss[variant].get("weights_modified", 0),
            "exact": round(exact, 4),
            "reward": round(reward, 4),
            "boundary_f1": round(bf1, 4),
            "stress_ok": round(sok, 4),
            "letters_ok": round(lok, 4),
            "mean_arm64_ms": round(statistics.mean(ms_list), 4),
            "median_arm64_ms": round(statistics.median(ms_list), 4),
            "p95_arm64_ms": round(sorted(ms_list)[int(0.95 * n)], 4),
            "mean_loops": round(statistics.mean(loops_list), 2),
            "early_stop_rate": round(early_rate, 4),
            "wall_s": round(wall_s, 2),
            "samples": [{"word": x["word"], "gold": x["gold"], "pred": x["pred"], "exact": x["sc"]["exact"], "ms": round(x["ms"], 3), "loops": x["loops"]} for x in items[:10]],
        }
        print(
            f"  [{variant:24s} ({ss[variant].get('weights_modified',0):3d}w)] "
            f"exact={exact:.4f} reward={reward:.4f} bf1={bf1:.4f} stress={sok:.4f} letters={lok:.4f} "
            f"| mean={statistics.mean(ms_list):.3f} ms, loops={statistics.mean(loops_list):.1f}, early={100*early_rate:.1f}% ({wall_s:.1f}s wall)"
        )

    # =========================================================================
    # 3. dakota_morph.wsp: Paradigm suite + 3 surgeries + 482 held-out Riggs verbs
    # =========================================================================
    print("\n--- 3. dakota_morph.wsp on ARM64 wsp-pi5 (Paradigms, Surgeries & 482 Held-Out Verbs) ---")
    wsp_morph = store_dir / "dakota_morph.wsp"

    paradigm_cases = [
        ("1SG", "v.a.", "akata", "awakata"),
        ("2SG", "v.a.", "akata", "ayakata"),
        ("1SG", "v.n.", "akata", "amakata"),
        ("2SG", "v.n.", "akata", "anikata"),
        ("1PL", "v.a.", "akakaŋ", "uŋkakakaŋpi"),
        ("1SG", "v.a.", "ahopakiya", "ahopawakiya"),
        ("1SG", "v.a.", "akaśpeya", "akaśpewaya"),
        ("1SG", "v.n.", "akaśpeya", "amakaśpeya"),
        ("1SG", "v.a.", "adosdosyeća", "adosdoswayeća"),
        ("1SG", "v.",   "akićićata", "awećićata"),
        ("1SG", "v.a.", "abamdeća", "abawamdeća"),
        ("1SG", "v.a.", "yuha", "mduha"),
        ("2SG", "v.a.", "yuha", "duha"),
        ("3PL_ANIM", "v.n.", "mani", "manipi"),
        ("3PL_ANIM", "v.a.", "waći", "waćipi"),
        ("NEG_SNI", "v.n.", "sapa", "sapeśni"),
        ("FUT_KTA", "v.a.", "yuta", "yutekta"),
        ("NEG_SNI", "v.n.", "mani", "maniśni"),
    ]
    paradigm_res = []
    for i, (op, pos, st, exp) in enumerate(paradigm_cases):
        meta, ids = run_wsp_fast(engine_bin, wsp_morph, cm.tokenize_morph(op, pos, st), tmp, f"mp_{i}")
        got = cm.decode_morph(ids)
        ok = got == exp
        assert ok, f"morph paradigm fail ({op}, {pos}, {st}): got={got!r} exp={exp!r}"
        paradigm_res.append({"op": op, "pos": pos, "stem": st, "output": got, "ok": ok, "elapsed_ms": round(meta["elapsed_ns"] / 1e6, 3)})
    print(f"  [paradigm suite] {len(paradigm_res)}/{len(paradigm_res)} (100.0%) PASS, mean={statistics.mean(x['elapsed_ms'] for x in paradigm_res):.3f} ms")

    morph_surgery_checks = []
    for i, (surg, op, pos, st, exp) in enumerate([
        ("dakota_to_lakota", "1SG", "v.a.", "yuha", "bluha"),
        ("dakota_to_lakota", "2SG", "v.a.", "yuha", "luha"),
        ("dakota_to_lakota", "1SG", "v.pos.", "ahdata", "awaglata"),
        ("dakota_to_lakota", "3PL_ANIM", "v.a.", "waći", "wačipi"),
        ("dakota_to_lakota", "NEG_SNI", "v.n.", "sapa", "sapešni"),
        ("disable_animate_pi", "3PL_ANIM", "v.n.", "mani", "mani"),
        ("disable_animate_pi", "3PL_ANIM", "v.a.", "waći", "waći"),
        ("disable_animate_pi", "1PL", "v.a.", "akakaŋ", "uŋkakakaŋ"),
        ("disable_ablaut", "NEG_SNI", "v.n.", "sapa", "sapaśni"),
        ("disable_ablaut", "FUT_KTA", "v.a.", "yuta", "yutakta"),
    ]):
        wsp_s = store_dir / f"dakota_morph_{surg}.wsp"
        meta, ids = run_wsp_fast(engine_bin, wsp_s, cm.tokenize_morph(op, pos, st), tmp, f"ms_{i}")
        got = cm.decode_morph(ids)
        ok = got == exp
        assert ok, f"morph/{surg} fail ({op}, {st}): got={got!r} exp={exp!r}"
        morph_surgery_checks.append({
            "surgery": surg, "weights_modified": sm[surg]["weights_modified"],
            "op": op, "pos": pos, "stem": st, "output": got, "expected": exp, "ok": ok,
            "elapsed_ms": round(meta["elapsed_ns"] / 1e6, 3),
        })
        print(f"  [{surg:18s} ({sm[surg]['weights_modified']:2d}w)] ({op:8s}, {st:8s}) -> {got:12s} ({meta['elapsed_ns']/1e6:.3f} ms) PASS")

    # Evaluate on ALL 482 held-out unseen Riggs `inflect` verbs (1SG prediction vs gold set!)
    # Note: Riggs lists 1SG (and sometimes 2SG/1PL) under each verb entry. We score 1SG directly
    # with the exact lexgym set_f1 / loose_f1 / first-form hit metrics!
    t0 = time.perf_counter()

    def eval_inf_row(idx_row: tuple[int, dict]):
        idx, r = idx_row
        m = r["prompt"].split(":")[-1].strip()
        w, pos = m.rsplit(" (", 1)
        pos = pos.rstrip(")")
        gold_set = {riggs_plain(a) for a in r["accepted"]}
        gold_loose = {riggs_loose(a) for a in r["accepted"]}
        gold_first = riggs_plain(r["accepted"][0])
        meta, ids = run_wsp_fast(engine_bin, wsp_morph, cm.tokenize_morph("1SG", pos, w), tmp, f"inf_{idx}")
        pred = cm.decode_morph(ids)
        pred_set = {riggs_plain(pred)}
        f1 = _set_f1(pred_set, gold_set)
        lf1 = _set_f1({riggs_loose(pred)}, gold_loose)
        exact = float(pred_set == gold_set)
        hit_any = float(riggs_plain(pred) in gold_set)
        hit_first = float(riggs_plain(pred) == gold_first)
        return {
            "word": w, "pos": pos, "pred": pred, "gold": r["accepted"],
            "exact": exact, "set_f1": f1, "loose_f1": lf1,
            "hit_any": hit_any, "hit_first": hit_first,
            "ms": meta["elapsed_ns"] / 1e6,
        }

    # Filter to verbal POS entries where 1SG conjugation applies (and also report all 482!)
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        inf_items = list(ex.map(eval_inf_row, enumerate(inf_rows)))
    inf_wall = time.perf_counter() - t0
    ni = len(inf_items)
    inf_summary = {
        "n_heldout_all": ni,
        "store_bytes": sm["baseline"]["file_size"],
        "nnz": sm["baseline"]["total_nnz"],
        "exact_set": round(sum(x["exact"] for x in inf_items) / ni, 4),
        "set_f1_reward": round(sum(x["set_f1"] for x in inf_items) / ni, 4),
        "loose_f1": round(sum(x["loose_f1"] for x in inf_items) / ni, 4),
        "hit_any_gold_form": round(sum(x["hit_any"] for x in inf_items) / ni, 4),
        "hit_first_gold_form": round(sum(x["hit_first"] for x in inf_items) / ni, 4),
        "mean_arm64_ms": round(statistics.mean(x["ms"] for x in inf_items), 3),
        "median_arm64_ms": round(statistics.median(x["ms"] for x in inf_items), 3),
        "wall_s": round(inf_wall, 2),
        "samples_hit": [
            {"word": x["word"], "pos": x["pos"], "pred": x["pred"], "gold": x["gold"], "ms": round(x["ms"], 2)}
            for x in inf_items if x["hit_any"] == 1.0
        ][:12],
    }
    print(
        f"  [482 held-out Riggs inflect (1SG)] exact_set={inf_summary['exact_set']:.4f} "
        f"set_f1(reward)={inf_summary['set_f1_reward']:.4f} loose_f1={inf_summary['loose_f1']:.4f} "
        f"hit_any={inf_summary['hit_any_gold_form']:.4f} mean={inf_summary['mean_arm64_ms']:.3f} ms ({inf_wall:.1f}s wall)"
    )

    # Save verified JSON report & SHA256SUMS
    args.out_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "date": "2026-12-27",
        "device": dev,
        "inkling_2_small_reference": {
            "base_syllabify_exact": 0.327,
            "base_syllabify_reward": 0.572,
            "sft_pass1_syllabify_exact": 0.867,
            "sft_pass3_syllabify_exact": 0.907,
            "sft_pass3_syllabify_reward": 0.961,
            "base_inflect_exact": 0.000,
            "base_inflect_reward": 0.017,
            "sft_pass3_inflect_exact": 0.493,
            "sft_pass3_inflect_reward": 0.613,
            "tinker_sft_cost_usd": 33.70,
        },
        "stores": {"ortho": so, "syllabify": ss, "morph": sm},
        "dakota_ortho": {
            "n_checked": len(ortho_samples),
            "exact_canon_parity": o_ok / len(ortho_samples),
            "mean_arm64_ms": round(statistics.mean(o_ms), 4),
            "median_arm64_ms": round(statistics.median(o_ms), 4),
            "surgery_checks": ortho_surgery_checks,
        },
        "dakota_syllabify": syl_results,
        "dakota_morph": {
            "paradigm_suite_exact": 1.0,
            "paradigm_suite_n": len(paradigm_res),
            "paradigm_mean_arm64_ms": round(statistics.mean(x["elapsed_ms"] for x in paradigm_res), 3),
            "paradigm_checks": paradigm_res,
            "surgery_checks": morph_surgery_checks,
            "heldout_482_verbs": inf_summary,
        },
    }
    out_json = args.out_dir / "dakota_wsp_results.json"
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    sha = hashlib.sha256(out_json.read_bytes()).hexdigest()
    (args.out_dir / "SHA256SUMS").write_text(f"{sha}  dakota_wsp_results.json\n", encoding="utf-8")
    print(f"\n[done] Wrote verified Pi 5 Dakota1890 WSP results to {out_json} (sha256={sha[:16]})")


if __name__ == "__main__":
    main()
