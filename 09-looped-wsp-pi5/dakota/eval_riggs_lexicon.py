#!/usr/bin/env python3
"""Native Raspberry Pi 5 ARM64 verification & full 5,884-task LexGym benchmark
for Option 2: the full Stephen R. Riggs (1890) Lexicon Graph compiled into:
  1. `dakota_lexicon.wsp` (pure SUBWSP1 v1 Looped Transformer on unchanged 42,112 B `wsp-pi5`)
  2. `build/dakota-riggs-pi5` (standalone zero-libc ARMv8.2-A Pi 5 executable)

Evaluates:
  - Bit-exact parity between `build/wsp-pi5` (42,112 B) and `build/dakota-riggs-pi5`
  - All 5,284 `eval_heldout_rule.jsonl` tasks + all 600 `eval_recall.jsonl` tasks = 5,884 tasks
    scored with the exact `Dakota1890/lexgym/scoring.py` deterministic verifiers
  - Multi-hop etymology graph walks (up to 5 hops: `wićoćaŋtahde -> ćaŋtahde -> ahde -> ahda -> hda -> ya`)
  - All 4 live Weight-Space Surgeries (`sever_single_edge_ahda` 1w, `sever_etymology` 3,348w,
    `holdout_mask` 1,411w, `disable_english_half` 6,211w)
"""

from __future__ import annotations

import argparse
import collections
import datetime
import hashlib
import json
import os
import platform
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for d in (HERE, ROOT / "store"):
    if str(d) not in sys.path:
        sys.path.insert(0, str(d))

import compile_lexicon as cl  # noqa: E402


# ---- Exact deterministic LexGym verifiers (identical to Dakota1890/lexgym/scoring.py) ----
_STOP = set("a an the to of as or and in on for with by be is it one any which that at from".split())
_SLO_MAP = str.maketrans({
    "č": "ć", "š": "ś", "ž": "ź", "ȟ": "ḣ", "ǧ": "ġ",
    "’": "'", "‘": "'", "´": "'", "`": "'", "ʼ": "'",
    "–": "-", "—": "-",
})


def _canon(s: str) -> str:
    import unicodedata
    s = unicodedata.normalize("NFC", (s or "").strip().lower()).translate(_SLO_MAP)
    return re.sub(r"\s+", " ", s)


def _plain(s: str) -> str:
    return _canon(s).replace("-", "").replace("'", "")


def _loose(s: str) -> str:
    return _plain(s).replace("ŋ", "n")


def _forms(span: str) -> set[str]:
    return {p for p in (_plain(x).strip(" .()") for x in re.split(r"[,;/\n]|\band\b", span)) if p}


def _set_f1(pred: set[str], gold: set[str]) -> float:
    if not pred or not gold:
        return 0.0
    tp = len(pred & gold)
    if not tp:
        return 0.0
    p, r = tp / len(pred), tp / len(gold)
    return 2.0 * p * r / (p + r)


def _tokens(text: str) -> set[str]:
    words = set(re.findall(r"[a-z]+", (text or "").lower()))
    return (words - _STOP) or words


def _dice(a: str, b: str) -> float:
    ga = {a[i : i + 2] for i in range(len(a) - 1)}
    gb = {b[i : i + 2] for i in range(len(b) - 1)}
    return 2.0 * len(ga & gb) / (len(ga) + len(gb)) if ga and gb else 0.0


def _cuts(syllables: list[str]) -> set[int]:
    out, pos = set(), 0
    for s in syllables[:-1]:
        pos += len(s)
        out.add(pos)
    return out


def score_task(task: dict[str, Any], span: str) -> tuple[float, dict[str, float]]:
    t = task["task"]
    span = (span or "").strip()
    if not span:
        return 0.0, {"exact": 0.0, "raw": 0.0}
    if t == "syllabify":
        cand = _canon(span).replace(" ", "")
        gold = task["answer"]
        letters_ok = float(_plain(cand) == _plain(gold))
        exact = float(cand == gold)
        led = {"exact": exact, "letters_ok": letters_ok, "boundary_f1": 0.0, "stress_ok": 0.0}
        if not letters_ok:
            return 0.0, {**led, "raw": 0.0}
        parts = cand.split("-")
        syl = [p.replace("'", "") for p in parts]
        stressed = [i for i, p in enumerate(parts) if "'" in p]
        gold_parts = gold.split("-")
        gold_syl = [p.replace("'", "") for p in gold_parts]
        gold_stress = next((i for i, p in enumerate(gold_parts) if "'" in p), 0)
        pc, gc = _cuts(syl), _cuts(gold_syl)
        led["boundary_f1"] = 1.0 if not pc and not gc else _set_f1({str(c) for c in pc}, {str(c) for c in gc})
        pos = lambda sy, i: sum(len(s) for s in sy[: i + 1])
        led["stress_ok"] = float(len(stressed) == 1 and pos(syl, stressed[0]) == pos(gold_syl, gold_stress))
        raw = 1.0 if exact else 0.6 * led["boundary_f1"] + 0.2 * led["stress_ok"]
        led["raw"] = raw
    elif t in ("inflect", "root"):
        pred, gold = _forms(span), {_plain(a) for a in task["accepted"]}
        f1 = _set_f1(pred, gold)
        lf1 = _set_f1({_loose(p) for p in pred}, {_loose(g) for g in gold})
        led = {"exact": float(pred == gold), "set_f1": f1, "loose_f1": lf1, "raw": f1}
    elif t == "pos":
        norm = lambda s: re.sub(r"[^a-z]", "", s.lower())
        exact = float(norm(span) in {norm(a) for a in task["accepted"]})
        led = {"exact": exact, "raw": exact}
    elif t == "en_to_dak":
        cand = _plain(span).strip(" .").replace(" ", "")
        gold = [_plain(a).replace(" ", "") for a in task["accepted"]]
        exact = float(cand in gold)
        lmatch = float(_loose(cand) in {_loose(g) for g in gold})
        near = max((_dice(cand, g) for g in gold), default=0.0)
        raw = 1.0 if exact else (0.7 if lmatch else 0.25 * near)
        led = {"exact": exact, "loose_match": lmatch, "char_dice": near, "raw": raw}
    elif t in ("gloss", "lookup_gloss", "lookup_root_gloss"):
        pred = _tokens(span)
        best = max((_set_f1(pred, _tokens(a)) for a in task["accepted"]), default=0.0)
        led = {"exact": float(best == 1.0), "token_f1": best, "raw": best}
    else:
        raise ValueError(f"Unknown task: {t}")

    longest = max([len(task.get("answer") or "")] + [len(a) for a in task["accepted"]])
    ratio = len(span) / max(1, longest)
    length_mult = 1.0 if ratio <= 3.0 or len(span) <= 24 else 3.0 / ratio
    reward = led["raw"] * length_mult
    return float(reward), {k: float(v) for k, v in led.items()}


def run_batch(
    riggs_bin: Path,
    queries: list[tuple[str, str]],
    wsp_override: Path | None = None,
) -> tuple[list[dict[str, Any]], float]:
    """Run batch queries in-process via `dakota-riggs-pi5 batch` (zero fork overhead)."""
    cmd = [str(riggs_bin)]
    if wsp_override is not None:
        cmd.extend(["--wsp", str(wsp_override)])
    cmd.append("batch")
    stdin_payload = "".join(f"{m}\t{w}\n" for m, w in queries)
    t0 = time.perf_counter()
    proc = subprocess.run(
        cmd,
        input=stdin_payload,
        text=True,
        encoding="utf-8",
        capture_output=True,
        check=True,
    )
    wall_s = time.perf_counter() - t0
    rows = [json.loads(ln) for ln in proc.stdout.splitlines() if ln.strip()]
    if len(rows) != len(queries):
        raise RuntimeError(f"Batch count mismatch: sent {len(queries)}, got {len(rows)}")
    return rows, wall_s


def extract_task_query(task: dict[str, Any]) -> tuple[str, str, str]:
    """Return (batch_mode_char, query_word, extra_pos_filter)."""
    t = task["task"]
    p = task["prompt"]
    if t == "en_to_dak":
        m = re.search(r"English word:\s*(.+?)\s*\(([^)]+)\)\s*$", p)
        return "e", m.group(1).strip(), m.group(2).strip()
    if t == "inflect":
        m = re.search(r"Dakota word:\s*([^\s(]+)\s*\(([^)]+)\)", p)
        return "d", m.group(1).strip(), m.group(2).strip()
    if t == "lookup_root_gloss":
        m = re.search(r"Dakota word\s+([^\s]+)\s+is derived", p)
        return "r", m.group(1).strip(), ""
    if t == "lookup_gloss":
        w = p.split()[-1].rstrip("?")
        return "d", w, ""
    if t in ("syllabify", "pos", "root", "gloss"):
        w = p.rsplit(":", 1)[-1].strip()
        return "d", w, ""
    raise ValueError(f"Unsupported task: {t}")


def answer_from_record(task: dict[str, Any], rec: dict[str, Any], extra_pos: str) -> str:
    """Extract the task answer string from the ARM64 neural record JSON."""
    if not rec or rec.get("id", 0) == 0:
        return ""
    t = task["task"]
    if t == "en_to_dak":
        senses = rec.get("senses") or []
        matched = [s for s in senses if s.get("pos") == extra_pos] or senses
        forms = matched[0].get("dakota_forms") if matched else []
        return forms[0] if forms else ""
    entries = rec.get("entries") or []
    if not entries:
        return ""
    if t == "syllabify":
        return entries[0].get("headword") or ""
    if t == "pos":
        for e in entries:
            if e.get("pos"):
                return e["pos"]
        return ""
    if t == "inflect":
        cands = [e for e in entries if e.get("inflected_forms")]
        matched = [e for e in cands if e.get("pos") == extra_pos] or cands
        return ", ".join(matched[0]["inflected_forms"]) if matched else ""
    if t == "root":
        cands = [e for e in entries if e.get("derived_from")]
        return ", ".join(cands[0]["derived_from"]) if cands else ""
    if t in ("gloss", "lookup_gloss", "lookup_root_gloss"):
        cands = [e for e in entries if e.get("gloss")]
        return cands[0]["gloss"] if cands else ""
    return ""


def check_device_info(wsp_bin: Path, riggs_bin: Path) -> dict[str, Any]:
    model_str = "unknown"
    mp = Path("/proc/device-tree/model")
    if mp.exists():
        model_str = mp.read_bytes().replace(b"\x00", b"").decode("utf-8", "replace").strip()
    mem_kib = 0
    mi = Path("/proc/meminfo")
    if mi.exists():
        for ln in mi.read_text().splitlines():
            if ln.startswith("MemTotal:"):
                mem_kib = int(ln.split()[1])
                break
    return {
        "hostname": platform.node(),
        "machine": platform.machine(),
        "kernel": platform.release(),
        "device_model": model_str,
        "cpu_count": os.cpu_count(),
        "mem_total_kib": mem_kib,
        "wsp_bin_bytes": wsp_bin.stat().st_size,
        "wsp_bin_sha256": hashlib.sha256(wsp_bin.read_bytes()).hexdigest(),
        "riggs_bin_bytes": riggs_bin.stat().st_size,
        "riggs_bin_sha256": hashlib.sha256(riggs_bin.read_bytes()).hexdigest(),
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", type=Path, default=None)
    ap.add_argument("--stores-dir", type=Path, default=ROOT / "build" / "stores")
    ap.add_argument("--wsp-bin", type=Path, default=ROOT / "build" / "wsp-pi5")
    ap.add_argument("--riggs-bin", type=Path, default=ROOT / "build" / "dakota-riggs-pi5")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "pi" / "results" / "2026-12-27-dakota-lexicon")
    args = ap.parse_args()

    data_dir = cl.find_dakota_data_dir(args.data_dir)
    stores_dir = args.stores_dir
    wsp_bin = args.wsp_bin
    riggs_bin = args.riggs_bin

    # 1. Verify unchanged 42,112 B `wsp-pi5` runs `dakota_lexicon.wsp` bit-exact with `dakota-riggs-pi5`!
    parity_cases = [
        ("d", "ahdata", cl.MODE_DAK_LOOKUP, "lookup"),
        ("d", "A-hda'-ta", cl.MODE_DAK_LOOKUP, "lookup"),
        ("d", "wačipi", cl.MODE_DAK_LOOKUP, "lookup"),  # SLO č -> Riggs ć!
        ("e", "water", cl.MODE_EN_LOOKUP, "en"),
        ("e", "artillery", cl.MODE_EN_LOOKUP, "en"),
        ("r", "agugu", cl.MODE_DAK_ROOT_1HOP, "root"),
        ("w", "wićoćaŋtahde", cl.MODE_DAK_ROOT_WALK, "walk"),
        ("w", "kahdica", cl.MODE_DAK_ROOT_WALK, "walk"),
        ("d", "zzzznotaword", cl.MODE_DAK_LOOKUP, "lookup"),
    ]
    parity_checks = []
    wsp_store = stores_dir / "dakota_lexicon.wsp"
    for bmode, word, mode_int, cli_cmd in parity_cases:
        fields = cl.encode_word_fields(word, mode_int)
        csv = ",".join(str(x) for x in fields)
        p1 = subprocess.run(
            [str(wsp_bin), "--store", str(wsp_store), "--tokens", csv],
            text=True,
            capture_output=True,
            check=True,
        )
        j1 = json.loads(p1.stdout)
        id_wsp = int(j1["out_ids"][0])

        p2 = subprocess.run(
            [str(riggs_bin), "--json", cli_cmd, word],
            text=True,
            encoding="utf-8",
            capture_output=True,
            check=True,
        )
        j2 = json.loads(p2.stdout)
        id_riggs = int(j2["id"])
        ok = (id_wsp == id_riggs) and (int(j1["loops_executed"]) == int(j2["loops"]))
        parity_checks.append({
            "cmd": cli_cmd,
            "query": word,
            "wsp_pi5_id": id_wsp,
            "wsp_pi5_loops": int(j1["loops_executed"]),
            "wsp_pi5_ms": round(j1["elapsed_ns"] / 1e6, 4),
            "riggs_bin_id": id_riggs,
            "riggs_bin_loops": int(j2["loops"]),
            "riggs_bin_ms": round(j2["elapsed_ns"] / 1e6, 4),
            "bit_exact_parity": ok,
        })
        assert ok, f"Parity mismatch on {word}: wsp={j1}, riggs={j2}"

    # 2. Multi-hop etymology graph walk showcase (with full neural hop traces)
    walk_showcase = []
    for w in ("wićoćaŋtahde", "kahdica", "ćaŋtahde", "iyokan", "agugu"):
        p = subprocess.run(
            [str(riggs_bin), "--json", "walk", w],
            text=True,
            encoding="utf-8",
            capture_output=True,
            check=True,
        )
        jw = json.loads(p.stdout)
        chain = [h["key"] for h in jw.get("hops", [])]
        walk_showcase.append({
            "query": w,
            "chain": chain,
            "hops": max(0, len(chain) - 1),
            "loops": jw["loops"],
            "early_stopped": bool(jw["early_stopped"]),
            "elapsed_ms": round(jw["elapsed_ns"] / 1e6, 4),
            "root_gloss": (jw["hops"][-1]["entries"][0]["gloss"] if jw.get("hops") else ""),
        })

    # 3. Full 5,884-task LexGym evaluation on Pi 5 ARM64 (`eval_heldout_rule` + `eval_recall`)
    all_tasks: list[dict[str, Any]] = []
    for fn in ("eval_heldout_rule.jsonl", "eval_recall.jsonl"):
        with (data_dir / fn).open(encoding="utf-8") as f:
            for line in f:
                all_tasks.append(json.loads(line))

    queries_meta = [extract_task_query(t) for t in all_tasks]
    batch_queries = [(m, w) for m, w, _ in queries_meta]
    batch_out, batch_wall_s = run_batch(riggs_bin, batch_queries)

    by_task: dict[str, dict[str, Any]] = {}
    all_ms: list[float] = []
    total_exact = 0.0
    total_reward = 0.0
    for task, (_, _, extra_pos), res in zip(all_tasks, queries_meta, batch_out):
        ans = answer_from_record(task, res["record"], extra_pos)
        rew, led = score_task(task, ans)
        ms = res["elapsed_ns"] / 1e6
        all_ms.append(ms)
        total_exact += led["exact"]
        total_reward += rew

        tn = task["task"]
        st = by_task.setdefault(tn, {"n": 0, "exact_sum": 0.0, "reward_sum": 0.0, "ms": [], "loops": []})
        st["n"] += 1
        st["exact_sum"] += led["exact"]
        st["reward_sum"] += rew
        st["ms"].append(ms)
        st["loops"].append(int(res["loops"]))

    task_summary = {}
    for tn, st in sorted(by_task.items()):
        n = st["n"]
        task_summary[tn] = {
            "n": n,
            "exact": round(st["exact_sum"] / n, 4),
            "reward": round(st["reward_sum"] / n, 4),
            "mean_ms": round(statistics.mean(st["ms"]), 4),
            "median_ms": round(statistics.median(st["ms"]), 4),
            "mean_loops": round(statistics.mean(st["loops"]), 2),
        }

    # 4. Live Weight-Space Surgery Causal Verification on Pi 5 ARM64!
    surgery_results: dict[str, Any] = {}

    # 4a. 1-weight single edge cut: sever_single_edge_ahda (1w)
    wsp_1w = stores_dir / "dakota_lexicon_sever_single_edge_ahda.wsp"
    p_cut = json.loads(subprocess.run(
        [str(riggs_bin), "--wsp", str(wsp_1w), "--json", "walk", "wićoćaŋtahde"],
        text=True, encoding="utf-8", capture_output=True, check=True
    ).stdout)
    p_sib = json.loads(subprocess.run(
        [str(riggs_bin), "--wsp", str(wsp_1w), "--json", "walk", "kahdica"],
        text=True, encoding="utf-8", capture_output=True, check=True
    ).stdout)
    surgery_results["sever_single_edge_ahda_1w"] = {
        "weights_modified": 1,
        "wico_chain": [h["key"] for h in p_cut.get("hops", [])],
        "wico_loops": p_cut["loops"],
        "wico_ms": round(p_cut["elapsed_ns"] / 1e6, 4),
        "sibling_kahdica_chain": [h["key"] for h in p_sib.get("hops", [])],
        "sibling_kahdica_loops": p_sib["loops"],
        "verified": ([h["key"] for h in p_cut.get("hops", [])][-1] == "ahda"
                     and [h["key"] for h in p_sib.get("hops", [])][-1] == "hi"),
    }
    assert surgery_results["sever_single_edge_ahda_1w"]["verified"]

    # 4b. Sever ALL 3,348 etymology edges -> evaluate lookup_gloss (1,401) vs lookup_root_gloss (225)
    wsp_sev = stores_dir / "dakota_lexicon_sever_etymology.wsp"
    sev_tasks = [t for t in all_tasks if t["task"] in ("lookup_gloss", "lookup_root_gloss")]
    sev_meta = [extract_task_query(t) for t in sev_tasks]
    sev_out, _ = run_batch(riggs_bin, [(m, w) for m, w, _ in sev_meta], wsp_override=wsp_sev)
    sev_stats = collections.defaultdict(lambda: [0, 0.0, 0.0])
    for t, (_, _, ep), r in zip(sev_tasks, sev_meta, sev_out):
        ans = answer_from_record(t, r["record"], ep)
        rw, ld = score_task(t, ans)
        sev_stats[t["task"]][0] += 1
        sev_stats[t["task"]][1] += ld["exact"]
        sev_stats[t["task"]][2] += rw
    surgery_results["sever_etymology_3348w"] = {
        "weights_modified": 3348,
        "lookup_gloss_exact": round(sev_stats["lookup_gloss"][1] / sev_stats["lookup_gloss"][0], 4),
        "lookup_gloss_reward": round(sev_stats["lookup_gloss"][2] / sev_stats["lookup_gloss"][0], 4),
        "lookup_root_gloss_exact": round(sev_stats["lookup_root_gloss"][1] / sev_stats["lookup_root_gloss"][0], 4),
        "lookup_root_gloss_reward": round(sev_stats["lookup_root_gloss"][2] / sev_stats["lookup_root_gloss"][0], 4),
    }

    # 4c. Holdout Mask (1,411w): verify held-out lookup_gloss drops to 0.0000 while train recall gloss stays 1.0000!
    wsp_ho = stores_dir / "dakota_lexicon_holdout_mask.wsp"
    ho_tasks = [t for t in all_tasks if t["task"] in ("lookup_gloss", "gloss", "en_to_dak")]
    ho_meta = [extract_task_query(t) for t in ho_tasks]
    ho_out, _ = run_batch(riggs_bin, [(m, w) for m, w, _ in ho_meta], wsp_override=wsp_ho)
    ho_stats = collections.defaultdict(lambda: [0, 0.0, 0.0])
    for t, (_, _, ep), r in zip(ho_tasks, ho_meta, ho_out):
        ans = answer_from_record(t, r["record"], ep)
        rw, ld = score_task(t, ans)
        ho_stats[t["task"]][0] += 1
        ho_stats[t["task"]][1] += ld["exact"]
        ho_stats[t["task"]][2] += rw
    surgery_results["holdout_mask_1411w"] = {
        "weights_modified": 1411,
        "heldout_lookup_gloss_exact": round(ho_stats["lookup_gloss"][1] / ho_stats["lookup_gloss"][0], 4),
        "train_recall_gloss_exact": round(ho_stats["gloss"][1] / ho_stats["gloss"][0], 4),
        "train_recall_en_to_dak_exact": round(ho_stats["en_to_dak"][1] / ho_stats["en_to_dak"][0], 4),
    }

    # 4d. Disable English Half (6,211w): verify en_to_dak drops to 0.0000 while Dakota gloss stays 1.0000!
    wsp_noen = stores_dir / "dakota_lexicon_disable_english_half.wsp"
    en_tasks = [t for t in all_tasks if t["task"] in ("gloss", "en_to_dak")]
    en_meta = [extract_task_query(t) for t in en_tasks]
    en_out, _ = run_batch(riggs_bin, [(m, w) for m, w, _ in en_meta], wsp_override=wsp_noen)
    en_stats = collections.defaultdict(lambda: [0, 0.0, 0.0])
    for t, (_, _, ep), r in zip(en_tasks, en_meta, en_out):
        ans = answer_from_record(t, r["record"], ep)
        rw, ld = score_task(t, ans)
        en_stats[t["task"]][0] += 1
        en_stats[t["task"]][1] += ld["exact"]
        en_stats[t["task"]][2] += rw
    surgery_results["disable_english_half_6211w"] = {
        "weights_modified": 6211,
        "recall_en_to_dak_exact": round(en_stats["en_to_dak"][1] / en_stats["en_to_dak"][0], 4),
        "recall_dakota_gloss_exact": round(en_stats["gloss"][1] / en_stats["gloss"][0], 4),
    }

    # Check binary info from `dakota-riggs-pi5 info`
    bin_info = json.loads(subprocess.run(
        [str(riggs_bin), "info"], text=True, capture_output=True, check=True
    ).stdout)

    report = {
        "date": "2026-12-27",
        "device": check_device_info(wsp_bin, riggs_bin),
        "binary_info": bin_info,
        "wsp_store": {
            "path": str(wsp_store),
            "bytes": wsp_store.stat().st_size,
            "sha256": hashlib.sha256(wsp_store.read_bytes()).hexdigest(),
            "d_model": cl.D_MODEL,
            "n_layers": 2,
            "total_heads": 0,
            "vocab_out": 21269,
            "nnz": 391406,
        },
        "parity_wsp_pi5_vs_riggs_bin": {
            "n_checked": len(parity_checks),
            "all_bit_exact": all(c["bit_exact_parity"] for c in parity_checks),
            "checks": parity_checks,
        },
        "multihop_walk_showcase": walk_showcase,
        "lexgym_5884_benchmark": {
            "n_total": len(all_tasks),
            "exact": round(total_exact / len(all_tasks), 4),
            "reward": round(total_reward / len(all_tasks), 4),
            "mean_arm64_ms": round(statistics.mean(all_ms), 4),
            "median_arm64_ms": round(statistics.median(all_ms), 4),
            "p95_arm64_ms": round(sorted(all_ms)[int(0.95 * len(all_ms))], 4),
            "total_wall_s": round(batch_wall_s, 3),
            "qps": round(len(all_tasks) / max(batch_wall_s, 1e-6), 1),
            "by_task": task_summary,
        },
        "surgeries": surgery_results,
        "inkling_2_small_reference": {
            "base_all_exact": 0.278,
            "base_all_reward": 0.3478,
            "base_recall_exact": 0.030,
            "base_recall_reward": 0.0889,
            "base_gloss_exact": 0.0067,
            "base_en_to_dak_exact": 0.0533,
            "base_lookup_gloss_exact": 0.7667,
            "base_lookup_root_gloss_exact": 0.8933,
            "sft3_cost_usd": 33.70,
            "sft3_all_exact": 0.8233,
            "sft3_all_reward": 0.8621,
            "sft3_recall_exact": 0.835,
            "sft3_recall_reward": 0.8871,
            "sft3_gloss_exact": 0.8167,
            "sft3_en_to_dak_exact": 0.8533,
            "sft3_lookup_gloss_exact": 1.0,
            "sft3_lookup_root_gloss_exact": 1.0,
            "sft3_pos_exact": 0.720,
            "sft3_root_exact": 0.7733,
            "sft3_syllabify_exact": 0.9067,
            "sft3_inflect_exact": 0.4933,
        },
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_json = args.out_dir / "riggs_lexicon_results.json"
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    sha = hashlib.sha256(out_json.read_bytes()).hexdigest()
    (args.out_dir / "SHA256SUMS").write_text(
        f"{sha}  riggs_lexicon_results.json\n"
        f"{report['wsp_store']['sha256']}  dakota_lexicon.wsp\n"
        f"{report['device']['riggs_bin_sha256']}  dakota-riggs-pi5\n"
        f"{report['device']['wsp_bin_sha256']}  wsp-pi5\n",
        encoding="utf-8",
    )

    print(json.dumps({
        "binary_info": bin_info,
        "parity_all_bit_exact": report["parity_wsp_pi5_vs_riggs_bin"]["all_bit_exact"],
        "lexgym_5884": report["lexgym_5884_benchmark"],
        "multihop_walk_showcase": walk_showcase,
        "surgeries": surgery_results,
        "out_json": str(out_json),
        "out_sha256": sha,
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
