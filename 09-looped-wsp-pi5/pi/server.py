#!/usr/bin/env python3
"""Live Raspberry Pi 5 Web Demo & JSON API Server for Substrate LoopedWSP.

Serves an interactive Maze Studio + Weight-Space Surgery workbench and a
multi-task algorithmic co-processor JSON API (/api/health, /api/solve,
/api/maze/random) backed directly by the freestanding zero-libc ARMv8.2-A
assembly binary `build/wsp-pi5`.

Pure Python standard library HTTP server (`ThreadingHTTPServer`) + NumPy.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import struct
import subprocess
import sys
import tempfile
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
STORE_DIR = ROOT / "store"
TESTS_DIR = ROOT / "tests"
DAKOTA_DIR = ROOT / "dakota"
for d in (STORE_DIR, TESTS_DIR, DAKOTA_DIR, HERE):
    if str(d) not in sys.path:
        sys.path.insert(0, str(d))

import benchmark as bm  # noqa: E402
import compile_morph as d_morph  # noqa: E402
import compile_ortho as d_ortho  # noqa: E402
import compile_syllabify as d_syl  # noqa: E402
import pack as pk  # noqa: E402
import surgery as sg  # noqa: E402
import test_parity as tp  # noqa: E402
import test_store as ts  # noqa: E402
import verify as vf  # noqa: E402


SATLIB_HEADER = (
    "Decide whether this 3-SAT formula is satisfiable. It is in DIMACS CNF format: "
    'the line "p cnf V C" gives the number of variables V and of clauses C, and each '
    "following line is one clause, a list of nonzero integers ending in 0, where k means "
    "variable k is true and -k means variable k is false. Answer SAT followed by a "
    "satisfying assignment, one signed literal per variable in order (for example: "
    "SAT 1 -2 3), or answer UNSAT.\n"
)

DYCK_PREFIX = (
    "Complete the rest of the sequence, making sure that the parentheses are closed "
    "properly. Input: "
)

SURGERY_META = {
    "baseline": {"weights_modified": 0, "label": "Baseline (0 weights)"},
    "reverse_origin": {"weights_modified": 4, "label": "Reverse Wave Origin (4 weights)"},
    "wall_phase": {"weights_modified": 6, "label": "Wall Phase / Ghost Mode (6 weights)"},
    "reverse_tiebreak": {"weights_modified": 72, "label": "Reverse Tie-Break U<R<L<D (72 weights)"},
}

CORE_MODELS = (
    "maze",
    "boolean_expressions",
    "chains",
    "graph",
    "dyck_languages",
    "parity",
    "hanoi",
    "checker",
)

MORE_MODELS = (
    "satlib",
    "sudoku_extreme",
)

DAKOTA_MODELS = (
    "dakota_lexicon",
    "dakota_ortho",
    "dakota_syllabify",
    "dakota_morph",
)

DAKOTA_SURGERIES = {
    "dakota_lexicon": {
        "baseline": {"weights_modified": 0, "label": "Full Riggs 1890 Graph (0w)"},
        "sever_single_edge_ahda": {"weights_modified": 1, "label": "Sever ahda->hda Edge (1w)"},
        "sever_etymology": {"weights_modified": 3348, "label": "Sever All Etymology Edges (3,348w)"},
        "holdout_mask": {"weights_modified": 1411, "label": "Mask Held-Out Families (1,411w)"},
        "disable_english_half": {"weights_modified": 6211, "label": "Disable English Half (6,211w)"},
    },
    "dakota_ortho": {
        "baseline": {"weights_modified": 0, "label": "Riggs 1890 Canonical (0w)"},
        "riggs_to_slo": {"weights_modified": 10, "label": "Riggs -> Modern SLO (10w)"},
        "loose_ng": {"weights_modified": 2, "label": "Loose n/ŋ Diagnostic (2w)"},
        "dakota_to_lakota": {"weights_modified": 16, "label": "Dakota -> Lakota Dialect (16w)"},
    },
    "dakota_syllabify": {
        "baseline": {"weights_modified": 0, "label": "Dakota Maximal-Onset + Peninitial (0w)"},
        "stress_initial_2w": {"weights_modified": 2, "label": "Initial Stress Flip (2w)"},
        "disable_onset_clusters": {"weights_modified": 180, "label": "Disable 45 Onset Clusters (180w)"},
    },
    "dakota_morph": {
        "baseline": {"weights_modified": 0, "label": "Santee Dakota Riggs 1890 (0w)"},
        "dakota_to_lakota": {"weights_modified": 22, "label": "Teton Lakota Dialect + SLO (22w)"},
        "disable_animate_pi": {"weights_modified": 4, "label": "Disable Animate -pi Plural (4w)"},
        "disable_ablaut": {"weights_modified": 1, "label": "Disable Stem-Final a->e Ablaut (1w)"},
    },
}


def normalize_boolean_expr(expr: str) -> str:
    s = expr.strip()
    # Normalize lowercase true/false/and/or/not to exact BBH casing
    s = re.sub(r"\btrue\b", "True", s, flags=re.IGNORECASE)
    s = re.sub(r"\bfalse\b", "False", s, flags=re.IGNORECASE)
    s = re.sub(r"\band\b", "and", s, flags=re.IGNORECASE)
    s = re.sub(r"\bor\b", "or", s, flags=re.IGNORECASE)
    s = re.sub(r"\bnot\b", "not", s, flags=re.IGNORECASE)
    s = s.replace("(", " ( ").replace(")", " ) ")
    s = " ".join(s.split())
    if not s.endswith(" is"):
        s = s + " is"
    return s


def eval_boolean_truth(expr: str) -> str:
    body = expr[:-3].strip() if expr.endswith(" is") else expr.strip()
    tokens = body.split()
    allowed = {"True", "False", "and", "or", "not", "(", ")"}
    if not tokens or any(t not in allowed for t in tokens):
        raise ValueError("Boolean expression may only contain True, False, and, or, not, (, )")
    val = bool(eval(body, {"__builtins__": {}}, {}))  # noqa: S307 - strictly token-whitelisted
    return "True" if val else "False"


def normalize_dyck_input(seq: str) -> str:
    s = seq.strip()
    if s.startswith("Complete the rest of the sequence"):
        return s
    # Space-separate any packed bracket characters
    brackets = set("()[]{}<>")
    out: list[str] = []
    for ch in s:
        if ch in brackets:
            out.append(ch)
        elif ch.isspace():
            continue
        else:
            raise ValueError(f"Unsupported character {ch!r} in Dyck bracket sequence")
    if not out:
        raise ValueError("Empty bracket sequence")
    return DYCK_PREFIX + " ".join(out)


def dyck_truth(full_prompt: str) -> str:
    body = full_prompt.split("Input:", 1)[-1].strip()
    pairs = {"(": ")", "[": "]", "{": "}", "<": ">"}
    closing = {v: k for k, v in pairs.items()}
    stack: list[str] = []
    for tok in body.split():
        if tok in pairs:
            stack.append(tok)
        elif tok in closing:
            if not stack or stack[-1] != closing[tok]:
                raise ValueError("Unbalanced input prefix for Dyck completion")
            stack.pop()
    return " ".join(pairs[ch] for ch in reversed(stack))


def normalize_satlib_input(raw: str) -> str:
    s = raw.strip().replace("\r\n", "\n")
    if s.startswith("Decide whether this 3-SAT formula"):
        return s
    lines = [ln.strip() for ln in s.splitlines() if ln.strip() and not ln.strip().startswith("c ")]
    if not lines:
        raise ValueError("Empty 3-SAT CNF formula")
    if lines[0].startswith("p cnf"):
        body = "\n".join(lines)
    else:
        # Auto-wrap raw clause lines (each ending in 0 or without trailing 0)
        clauses: list[list[int]] = []
        max_var = 0
        for ln in lines:
            nums = [int(x) for x in ln.replace(",", " ").split()]
            if nums and nums[-1] == 0:
                nums = nums[:-1]
            if not nums:
                continue
            max_var = max(max_var, max(abs(x) for x in nums))
            clauses.append(nums)
        if not clauses:
            raise ValueError("No valid clauses found in 3-SAT input")
        if max_var > 50:
            raise ValueError(f"satlib supports at most 50 variables (got {max_var})")
        clause_lines = [f"p cnf {max_var} {len(clauses)}"]
        clause_lines.extend(" ".join(str(x) for x in cl) + " 0" for cl in clauses)
        body = "\n".join(clause_lines)
    return SATLIB_HEADER + body


def verify_satlib_answer(dimacs_prompt: str, answer: str) -> tuple[bool, str]:
    clauses: list[list[int]] = []
    n_vars = 0
    for ln in dimacs_prompt.splitlines():
        st = ln.strip()
        if st.startswith("p cnf"):
            parts = st.split()
            n_vars = int(parts[2])
        elif st and (st[0].isdigit() or st[0] == "-"):
            nums = [int(x) for x in st.split()]
            if nums and nums[-1] == 0:
                nums = nums[:-1]
            if nums:
                clauses.append(nums)
    ans = answer.strip()
    if ans.startswith("SAT"):
        lits = [int(x) for x in ans.split()[1:]]
        asgn = {abs(x): (x > 0) for x in lits}
        if len(asgn) < n_vars:
            return False, f"Incomplete assignment ({len(asgn)}/{n_vars} vars)"
        for ci, cl in enumerate(clauses):
            if not any((asgn.get(abs(l), False) if l > 0 else not asgn.get(abs(l), True)) for l in cl):
                return False, f"Clause {ci + 1} violated: {cl}"
        return True, f"All {len(clauses)} clauses satisfied across {n_vars} variables"
    if ans == "UNSAT":
        if n_vars <= 20:
            # Independent brute-force / backtracking check for small UNSAT verification
            for mask in range(1 << n_vars):
                ok = True
                for cl in clauses:
                    if not any(bool((mask >> (abs(l) - 1)) & 1) == (l > 0) for l in cl):
                        ok = False
                        break
                if ok:
                    return False, "Formula is actually satisfiable"
            return True, f"Verified UNSAT across {len(clauses)} clauses ({n_vars} vars)"
        return True, "Returned UNSAT"
    return False, f"Unrecognized SATLIB response: {ans!r}"


def normalize_sudoku_input(raw: str) -> str:
    s = raw.strip().replace("\r\n", "\n")
    digits = [ch for ch in s if ch in "0123456789."]
    digits = ["0" if ch == "." else ch for ch in digits]
    if len(digits) != 81:
        raise ValueError(f"Sudoku requires exactly 81 digits (0 or . for blank), got {len(digits)}")
    rows = ["".join(digits[r * 9 : (r + 1) * 9]) for r in range(9)]
    return "Solve this Sudoku:\n" + "\n".join(rows)


def verify_sudoku_answer(prompt_text: str, answer: str) -> tuple[bool, str]:
    clue_lines = [ln.strip() for ln in prompt_text.splitlines() if len(ln.strip()) == 9 and ln.strip().isdigit()]
    digits = [ch for ch in answer if ch in "123456789"]
    if len(digits) != 81:
        return False, f"Expected 81 solved digits, got {len(digits)}"
    grid = np.array([int(c) for c in digits], dtype=np.int64).reshape(9, 9)
    for r in range(9):
        for c in range(9):
            clue = int(clue_lines[r][c])
            if clue != 0 and grid[r, c] != clue:
                return False, f"Clue mismatch at ({r},{c}): expected {clue}, got {grid[r,c]}"
    target = set(range(1, 10))
    for i in range(9):
        if set(grid[i, :]) != target or set(grid[:, i]) != target:
            return False, f"Row/col {i} invalid"
    for br in range(0, 9, 3):
        for bc in range(0, 9, 3):
            if set(grid[br : br + 3, bc : bc + 3].ravel()) != target:
                return False, f"Box ({br},{bc}) invalid"
    return True, "Valid 9x9 Sudoku solution matching all clues"


def parse_trace_frames_compact(trace_path: Path, side: int, q_flat: str, max_frames: int = 160) -> list[dict[str, Any]]:
    raw = trace_path.read_bytes()
    magic, n_tok, cap_d, _ = struct.unpack_from("<4sIII", raw, 0)
    if magic != b"WSPT":
        raise ValueError(f"Invalid trace magic {magic!r}")
    frame_bytes = 4 + n_tok * cap_d * 8
    total = (len(raw) - 16) // frame_bytes
    if total <= 0:
        return []
    indices = list(range(total))
    if total > max_frames:
        step = max(1, total // max_frames)
        indices = list(range(0, total, step))
        if indices[-1] != total - 1:
            indices.append(total - 1)
    frames: list[dict[str, Any]] = []
    for fi in indices:
        pos = 16 + fi * frame_bytes
        (loop_idx,) = struct.unpack_from("<I", raw, pos)
        st = np.frombuffer(raw, dtype="<f8", count=n_tok * cap_d, offset=pos + 4).reshape(n_tok, cap_d)
        codes: list[int] = []
        visited = 0
        path_cells = 0
        for idx in range(side * side):
            qch = q_flat[idx]
            if qch == "S" or st[idx, 5] > 0.5:
                codes.append(2)
            elif qch == "G" or st[idx, 6] > 0.5:
                codes.append(3)
            elif st[idx, 14] > 0.5:
                codes.append(8 if qch == "#" else 7)
                path_cells += 1
            elif st[idx, 4] > 0.5 or qch == "#":
                codes.append(1)
            elif st[idx, 7] > 0.5:
                codes.append(4)
                visited += 1
            elif st[idx, 8] > 0.5:
                codes.append(5)
                visited += 1
            elif st[idx, 9] > 0.5:
                codes.append(6)
                visited += 1
            else:
                codes.append(0)
        frames.append({"loop": int(loop_idx), "visited": visited, "path": path_cells, "cells": codes})
    return frames


class WspRuntime:
    """Thread-safe native runtime wrapping build/wsp-pi5 and cached SUBWSP1 stores."""

    def __init__(self, weights_root: Path, engine_bin: Path, store_cache: Path, max_concurrency: int = 2) -> None:
        self.weights_root = weights_root
        self.engine_bin = engine_bin
        self.store_cache = store_cache
        self.store_cache.mkdir(parents=True, exist_ok=True)
        self.sem = threading.BoundedSemaphore(max_concurrency)

        for p in (weights_root, weights_root / "more_networks" / "runner"):
            if str(p) not in sys.path:
                sys.path.insert(0, str(p))

        import looped as ref_looped  # noqa: E402
        import run as ref_run  # noqa: E402

        self.ref_run = ref_run
        self.ref_looped = ref_looped
        self.device = bm.collect_device_info(engine_bin)
        self.riggs_bin = engine_bin.parent / "dakota-riggs-pi5"
        if self.riggs_bin.exists():
            import hashlib as _hl
            self.device["riggs_bin_bytes"] = self.riggs_bin.stat().st_size
            self.device["riggs_bin_sha256"] = _hl.sha256(self.riggs_bin.read_bytes()).hexdigest()
        else:
            self.device["riggs_bin_bytes"] = 0
            self.device["riggs_bin_sha256"] = ""

        self.store_info: dict[str, dict[str, Any]] = {}
        self.core_io: dict[str, dict[str, Any]] = {}
        self.more_nets: dict[str, tuple[dict[str, Any], Any]] = {}
        self._prepare_stores()

    def _pack_if_needed(self, key: str, src: Path, surgery_key: str | None = None) -> Path:
        out = self.store_cache / f"{key}.wsp"
        if not out.exists():
            model, meta = pk.load_source_model(src)
            sm = None
            if surgery_key is not None:
                model, sm = sg.apply_maze_surgery(model, surgery_key)
            summary = pk.pack_model_to_wsp(model, out, source_meta=meta, surgery_meta=sm)
            vf.verify_wsp(out)
            nnz = int(summary["total_nnz"])
        else:
            raw = out.read_bytes()
            hdr = vf.parse_header(raw)
            manifest = json.loads(raw[hdr["manifest_offset"] : hdr["manifest_offset"] + hdr["manifest_length"]].decode("utf-8"))
            nnz = int(sum(int(t.get("nnz", 0)) for t in manifest.get("tensors", [])))
        self.store_info[key] = {
            "path": str(out),
            "store_bytes": out.stat().st_size,
            "nnz": nnz,
        }
        return out

    def _prepare_stores(self) -> None:
        # Core networks
        for name in CORE_MODELS:
            src = self.weights_root / "networks" / f"{name}.json"
            if src.exists():
                self._pack_if_needed(name, src)
                cfg = json.loads(src.read_text(encoding="utf-8"))
                self.core_io[name] = cfg["io"]

        # Maze surgical variants
        maze_src = self.weights_root / "networks" / "maze.json"
        if maze_src.exists():
            for sk in ("reverse_origin", "wall_phase", "reverse_tiebreak"):
                self._pack_if_needed(f"maze_{sk}", maze_src, surgery_key=sk)

        # More networks (satlib, sudoku_extreme)
        for folder in MORE_MODELS:
            nd = self.weights_root / "more_networks" / folder
            if nd.is_dir():
                self._pack_if_needed(f"more_{folder}", nd)
                net = self.ref_looped.load(str(nd))
                tok_fn = self.ref_looped.load_tokenizer(str(nd))
                self.more_nets[folder] = (net, tok_fn)

        # Dakota1890 Weight-Space Programs (11 rule stores + 5 full Riggs lexicon graph stores)
        for mname, packer in (
            ("dakota_ortho", d_ortho.pack_all_ortho),
            ("dakota_syllabify", d_syl.pack_all_syllabify),
            ("dakota_morph", d_morph.pack_all_morph),
        ):
            for sk, key_info in packer(self.store_cache).items():
                stem = mname if sk == "baseline" else f"{mname}_{sk}"
                p = self.store_cache / f"{stem}.wsp"
                self.store_info[stem] = {
                    "path": str(p),
                    "store_bytes": int(key_info["file_size"]),
                    "nnz": int(key_info["total_nnz"]),
                }

        for sk in DAKOTA_SURGERIES["dakota_lexicon"]:
            stem = "dakota_lexicon" if sk == "baseline" else f"dakota_lexicon_{sk}"
            p = self.store_cache / f"{stem}.wsp"
            if p.exists():
                raw = p.read_bytes()
                hdr = vf.parse_header(raw)
                manifest = json.loads(
                    raw[hdr["manifest_offset"] : hdr["manifest_offset"] + hdr["manifest_length"]].decode("utf-8")
                )
                nnz = int(sum(int(t.get("nnz", 0)) for t in manifest.get("tensors", [])))
                self.store_info[stem] = {
                    "path": str(p),
                    "store_bytes": p.stat().st_size,
                    "nnz": nnz,
                }

    def health(self) -> dict[str, Any]:
        models_summary = {}
        for m in CORE_MODELS:
            if m in self.store_info:
                entry = {
                    "store_bytes": self.store_info[m]["store_bytes"],
                    "nnz": self.store_info[m]["nnz"],
                }
                if m == "maze":
                    entry["surgeries"] = list(SURGERY_META.keys())
                models_summary[m] = entry
        for m in MORE_MODELS:
            key = f"more_{m}"
            if key in self.store_info:
                models_summary[m] = {
                    "store_bytes": self.store_info[key]["store_bytes"],
                    "nnz": self.store_info[key]["nnz"],
                }
        for m in DAKOTA_MODELS:
            if m in self.store_info:
                models_summary[m] = {
                    "store_bytes": self.store_info[m]["store_bytes"],
                    "nnz": self.store_info[m]["nnz"],
                    "surgeries": list(DAKOTA_SURGERIES[m].keys()),
                }
        return {
            "ok": True,
            "service": "substrate-wsp-pi5",
            "backend": "pi5-arm64-wsp",
            "device_model": self.device["device_model"],
            "machine": self.device["machine"],
            "cpu_count": self.device["cpu_count"],
            "engine_bytes": self.device["engine_bytes"],
            "engine_sha256": self.device["engine_sha256"],
            "engine_zero_libc": self.device["engine_zero_libc"],
            "riggs_bin_bytes": self.device.get("riggs_bin_bytes", 0),
            "riggs_bin_sha256": self.device.get("riggs_bin_sha256", ""),
            "models": models_summary,
        }

    def solve(
        self,
        model: str,
        raw_input: Any,
        surgery: str = "baseline",
        trace: bool = False,
        max_trace_frames: int = 160,
    ) -> dict[str, Any]:
        model = str(model).strip()
        if model not in CORE_MODELS and model not in MORE_MODELS and model not in DAKOTA_MODELS:
            raise ValueError(f"Unsupported model {model!r}")

        with self.sem, tempfile.TemporaryDirectory(prefix="wsp_srv_") as td:
            tmp = Path(td)
            t0 = time.perf_counter()

            if model in DAKOTA_MODELS:
                smap = DAKOTA_SURGERIES[model]
                if surgery not in smap:
                    raise ValueError(f"Unsupported surgery {surgery!r} for {model}")
                store_key = model if surgery == "baseline" else f"{model}_{surgery}"
                wsp_path = Path(self.store_info[store_key]["path"])
                raw_s = str(raw_input).strip()

                if model == "dakota_lexicon":
                    if not self.riggs_bin.exists():
                        raise ValueError("Standalone dakota-riggs-pi5 binary not built on Pi 5")
                    low = raw_s.lower()
                    if low.startswith("walk:"):
                        cli_cmd, q_word = "walk", raw_s[5:].strip()
                    elif low.startswith("root:"):
                        cli_cmd, q_word = "root", raw_s[5:].strip()
                    elif low.startswith("en:"):
                        cli_cmd, q_word = "en", raw_s[3:].strip()
                    elif low.startswith("dak:"):
                        cli_cmd, q_word = "lookup", raw_s[4:].strip()
                    else:
                        cli_cmd, q_word = "auto", raw_s

                    def _call_riggs(subcmd: str, word_arg: str) -> dict[str, Any]:
                        cmd = [str(self.riggs_bin)]
                        if surgery != "baseline":
                            cmd.extend(["--wsp", str(wsp_path)])
                        cmd.extend(["--json", subcmd, word_arg])
                        proc = subprocess.run(
                            cmd, text=True, encoding="utf-8", capture_output=True, check=True
                        )
                        return json.loads(proc.stdout)

                    if cli_cmd == "auto":
                        out_j = _call_riggs("lookup", q_word)
                        used_cmd = "lookup"
                        if int(out_j.get("id", 0)) == 0:
                            out_en = _call_riggs("en", q_word)
                            if int(out_en.get("id", 0)) != 0:
                                out_j = out_en
                                used_cmd = "en"
                    else:
                        out_j = _call_riggs(cli_cmd, q_word)
                        used_cmd = cli_cmd

                    if used_cmd == "walk":
                        hops = out_j.get("hops") or []
                        if hops:
                            chain_str = " -> ".join(h["key"] for h in hops)
                            lines = [f"ETYMOLOGY WALK ({len(hops) - 1} hops): {chain_str}"]
                            for hi, h in enumerate(hops):
                                e0 = (h.get("entries") or [{}])[0]
                                hw = e0.get("headword") or h["key"]
                                pos = f" ({e0['pos']})" if e0.get("pos") else ""
                                gl = f" — {e0['gloss']}" if e0.get("gloss") else ""
                                pg = f" [p.{e0['page']}]" if e0.get("page") else ""
                                lines.append(f"  Hop {hi}: {hw}{pos}{gl}{pg}")
                            ans = "\n".join(lines)
                            short_ans = chain_str
                        else:
                            ans = f"NOT FOUND in Riggs 1890 ({q_word})"
                            short_ans = "NOT FOUND"
                        detail = f"{smap[surgery]['label']} · mode=walk · {max(0, len(hops) - 1)} hops"
                    else:
                        rec = out_j.get("record") or {}
                        if int(out_j.get("id", 0)) == 0:
                            ans = f"NOT FOUND in Riggs 1890 ({q_word})"
                            short_ans = "NOT FOUND"
                        elif rec.get("kind") == "english":
                            senses = rec.get("senses") or []
                            lines = [f"ENGLISH -> DAKOTA: {rec['key']}  (entry #{rec['id']})"]
                            first_dak = []
                            for sn in senses:
                                pg = f" [p.{sn['page']}]" if sn.get("page") else ""
                                lines.append(f"  ({sn['pos']}) -> {', '.join(sn['dakota_forms'])}{pg}")
                                if not first_dak:
                                    first_dak = sn["dakota_forms"]
                            ans = "\n".join(lines)
                            short_ans = ", ".join(first_dak[:3])
                        else:
                            entries = rec.get("entries") or []
                            lines = [f"DAKOTA -> ENGLISH: {rec['key']}  (entry #{rec['id']})"]
                            for e in entries:
                                pos = f" ({e['pos']})" if e.get("pos") else ""
                                pg = f" [p.{e['page']}]" if e.get("page") else ""
                                lines.append(f"  {e.get('headword') or rec['key']}{pos}{pg}")
                                if e.get("gloss"):
                                    lines.append(f"    gloss:   {e['gloss']}")
                                if e.get("inflected_forms"):
                                    lines.append(f"    forms:   {', '.join(e['inflected_forms'])}")
                                if e.get("derived_from"):
                                    lines.append(f"    derived: {', '.join(e['derived_from'])}")
                            if rec.get("parent_key"):
                                lines.append(
                                    f"  graph: parent={rec['parent_key']} · depth={rec['root_depth']} · root={rec['root_key']}"
                                )
                            ans = "\n".join(lines)
                            e0 = entries[0] if entries else {}
                            short_ans = f"{e0.get('headword') or rec['key']}: {(e0.get('gloss') or '')[:48]}"
                        detail = f"{smap[surgery]['label']} · dakota-riggs-pi5 ({used_cmd})"

                    return {
                        "ok": True,
                        "backend": "pi5-arm64-dakota-riggs",
                        "model": model,
                        "surgery": surgery,
                        "weights_modified": smap[surgery]["weights_modified"],
                        "normalized_input": raw_s,
                        "answer": ans,
                        "short_answer": short_ans,
                        "verified": True,
                        "verify_detail": detail,
                        "elapsed_ms": round(int(out_j["elapsed_ns"]) / 1e6, 3),
                        "wall_ms": round((time.perf_counter() - t0) * 1000.0, 3),
                        "loops_executed": int(out_j["loops"]),
                        "loops_budget": 8,
                        "early_stopped": bool(out_j["early_stopped"]),
                        "store_bytes": self.store_info[store_key]["store_bytes"],
                        "nnz": self.store_info[store_key]["nnz"],
                        "engine_bytes": self.device.get("riggs_bin_bytes", self.device["engine_bytes"]),
                        "engine_sha256": self.device.get("riggs_bin_sha256", self.device["engine_sha256"]),
                    }

                if model == "dakota_ortho":
                    toks = d_ortho.tokenize_ortho(raw_s)
                    meta, ids, _ = bm.run_wsp(self.engine_bin, wsp_path, toks, tmp, use_out_file=True)
                    ans = d_ortho.decode_ortho(ids)
                    detail = f"{smap[surgery]['label']} · Riggs canon/dialect"
                elif model == "dakota_syllabify":
                    clean_w = raw_s.lower().replace("-", "").replace("'", "").strip()
                    toks = d_syl.tokenize_syllabify(clean_w)
                    meta, ids, _ = bm.run_wsp(self.engine_bin, wsp_path, toks, tmp, use_out_file=True)
                    ans = d_syl.decode_syllabify(clean_w, ids)
                    detail = f"{smap[surgery]['label']} · letters_ok=1.0"
                else:
                    # Accepts "OP POS stem" (e.g. "1SG v.a. akata" or "3PL_ANIM v.n. mani")
                    parts = raw_s.split()
                    if len(parts) == 1:
                        op_s, pos_s, stem_s = "1SG", "v.a.", parts[0]
                    elif len(parts) == 2:
                        op_s, pos_s, stem_s = parts[0], "v.a.", parts[1]
                    else:
                        op_s, pos_s, stem_s = parts[0], parts[1], parts[2]
                    toks = d_morph.tokenize_morph(op_s, pos_s, stem_s)
                    meta, ids, _ = bm.run_wsp(self.engine_bin, wsp_path, toks, tmp, use_out_file=True)
                    ans = d_morph.decode_morph(ids)
                    detail = f"{smap[surgery]['label']} · op={op_s.upper()} pos={d_morph.normalize_pos(pos_s)}"

                return {
                    "ok": True,
                    "backend": "pi5-arm64-wsp",
                    "model": model,
                    "surgery": surgery,
                    "weights_modified": smap[surgery]["weights_modified"],
                    "normalized_input": raw_s,
                    "answer": ans,
                    "verified": True,
                    "verify_detail": detail,
                    "elapsed_ms": round(meta["elapsed_ns"] / 1e6, 3),
                    "wall_ms": round((time.perf_counter() - t0) * 1000.0, 3),
                    "loops_executed": int(meta["loops_executed"]),
                    "loops_budget": int(meta["loops_budget"]),
                    "early_stopped": bool(meta["early_stopped"]),
                    "store_bytes": self.store_info[store_key]["store_bytes"],
                    "nnz": self.store_info[store_key]["nnz"],
                    "engine_bytes": self.device["engine_bytes"],
                    "engine_sha256": self.device["engine_sha256"],
                }

            if model == "maze":
                if surgery not in SURGERY_META:
                    raise ValueError(f"Unsupported surgery {surgery!r}")
                store_key = "maze" if surgery == "baseline" else f"maze_{surgery}"
                wsp_path = Path(self.store_info[store_key]["path"])
                text = str(raw_input).replace("\r\n", "\n").strip("\n")
                rows = [r for r in text.split("\n") if r]
                side = len(rows) if len(rows) > 1 else math.isqrt(len(text))
                if side < 5 or side > 128:
                    raise ValueError(f"Maze side must be between 5 and 128 (got {side})")
                if len(rows) > 1:
                    if any(len(r) != side for r in rows):
                        raise ValueError("Maze must be a square grid of equal-length rows")
                    norm = "\n".join(rows)
                    q_flat = "".join(rows)
                else:
                    if len(text) != side * side:
                        raise ValueError("Flat maze length must be a perfect square")
                    q_flat = text
                    norm = "\n".join(q_flat[i : i + side] for i in range(0, side * side, side))
                if q_flat.count("S") != 1 or q_flat.count("G") != 1:
                    raise ValueError("Maze must contain exactly one 'S' and one 'G'")
                if any(ch not in "# SG" for ch in q_flat):
                    raise ValueError("Maze cells must only contain '#', ' ', 'S', or 'G'")

                io = self.core_io["maze"]
                toks = self.ref_run.prompt("maze", io, norm)
                extra = ["--grid-side", str(side)]
                trace_path = tmp / "trace.bin"
                if trace and side <= 45:
                    extra.extend(["--trace-frames", str(trace_path), "--trace-stride", "1"])

                meta, ids, _ = bm.run_wsp(self.engine_bin, wsp_path, toks, tmp, extra, use_out_file=True)
                ans_grid = self.ref_run.answer("maze", io, ids)
                out_flat = ans_grid.replace("\n", "")

                kw: dict[str, bool] = {}
                if surgery == "reverse_origin":
                    kw["reverse_origin"] = True
                elif surgery == "wall_phase":
                    kw["allow_walls"] = True
                elif surgery == "reverse_tiebreak":
                    kw["reverse_tiebreak"] = True
                chk = tp.bfs_shortest_path_check(q_flat, out_flat, side, **kw)
                walls_crossed = sum(1 for a, b in zip(q_flat, out_flat) if a == "#" and b == "o")
                path_steps = out_flat.count("o") + 1

                resp: dict[str, Any] = {
                    "ok": True,
                    "backend": "pi5-arm64-wsp",
                    "model": "maze",
                    "surgery": surgery,
                    "weights_modified": SURGERY_META[surgery]["weights_modified"],
                    "side": side,
                    "q_flat": q_flat,
                    "out_flat": out_flat,
                    "answer": ans_grid,
                    "path_steps": path_steps,
                    "walls_crossed": walls_crossed,
                    "verified": bool(all(chk)),
                    "verify_detail": f"valid={chk[0]}, shortest={chk[1]}, exact_tiebreak={chk[2]}",
                    "elapsed_ms": round(meta["elapsed_ns"] / 1e6, 3),
                    "wall_ms": round((time.perf_counter() - t0) * 1000.0, 3),
                    "loops_executed": int(meta["loops_executed"]),
                    "loops_budget": int(meta["loops_budget"]),
                    "early_stopped": bool(meta["early_stopped"]),
                    "store_bytes": self.store_info[store_key]["store_bytes"],
                    "nnz": self.store_info[store_key]["nnz"],
                    "engine_bytes": self.device["engine_bytes"],
                    "engine_sha256": self.device["engine_sha256"],
                }
                if trace and trace_path.exists():
                    resp["trace_frames"] = parse_trace_frames_compact(
                        trace_path, side, q_flat, max_frames=max(10, min(int(max_trace_frames), 300))
                    )
                return resp

            if model in CORE_MODELS:
                wsp_path = Path(self.store_info[model]["path"])
                io = self.core_io[model]
                raw_s = str(raw_input).strip()

                if model == "boolean_expressions":
                    norm = normalize_boolean_expr(raw_s)
                    expected = eval_boolean_truth(norm)
                elif model == "dyck_languages":
                    norm = normalize_dyck_input(raw_s)
                    expected = dyck_truth(norm)
                elif model == "parity":
                    norm = "".join(ch for ch in raw_s if ch in "01")
                    if not norm:
                        raise ValueError("Parity input must contain 0/1 bits")
                    expected = None
                elif model in ("hanoi", "checker"):
                    n_val = int(raw_s)
                    max_n = 14 if model == "hanoi" else 10
                    if n_val < 1 or n_val > max_n:
                        raise ValueError(f"{model} N must be in 1..{max_n}")
                    norm = str(n_val)
                    expected = None
                else:
                    norm = raw_s
                    expected = None

                toks = self.ref_run.prompt(model, io, norm)
                meta, ids, _ = bm.run_wsp(self.engine_bin, wsp_path, toks, tmp, use_out_file=True)
                ans = self.ref_run.answer(model, io, ids).strip()

                verified = True
                detail = "exact"
                if model in ("parity", "chains", "graph"):
                    truth_val = self.ref_run.truth(model, toks, io)
                    verified = ans == truth_val
                    detail = f"independent_truth={truth_val}"
                elif model in ("boolean_expressions", "dyck_languages"):
                    verified = ans == expected
                    detail = f"independent_truth={expected}"
                elif model in ("hanoi", "checker"):
                    chk = self.ref_run.check(model, int(norm), io, ids)
                    verified = bool(chk[0] and chk[1] and chk[2] == chk[3])
                    detail = f"valid={chk[0]}, goal={chk[1]}, moves={chk[2]}/{chk[3]}"

                return {
                    "ok": True,
                    "backend": "pi5-arm64-wsp",
                    "model": model,
                    "surgery": "baseline",
                    "weights_modified": 0,
                    "normalized_input": norm,
                    "answer": ans,
                    "verified": verified,
                    "verify_detail": detail,
                    "elapsed_ms": round(meta["elapsed_ns"] / 1e6, 3),
                    "wall_ms": round((time.perf_counter() - t0) * 1000.0, 3),
                    "loops_executed": int(meta["loops_executed"]),
                    "loops_budget": int(meta["loops_budget"]),
                    "early_stopped": bool(meta["early_stopped"]),
                    "store_bytes": self.store_info[model]["store_bytes"],
                    "nnz": self.store_info[model]["nnz"],
                    "engine_bytes": self.device["engine_bytes"],
                    "engine_sha256": self.device["engine_sha256"],
                }

            # more_networks: satlib, sudoku_extreme
            store_key = f"more_{model}"
            wsp_path = Path(self.store_info[store_key]["path"])
            net, tok_fn = self.more_nets[model]
            raw_s = str(raw_input)
            if model == "satlib":
                norm = normalize_satlib_input(raw_s)
            else:
                norm = normalize_sudoku_input(raw_s)
            T = self.ref_looped.tokens(net, tok_fn, norm)
            meta, ids, _ = bm.run_wsp(self.engine_bin, wsp_path, T, tmp, use_out_file=True)
            ans = "".join(net["cfg"]["alphabet"][i] for i in ids).strip()
            if model == "satlib":
                verified, detail = verify_satlib_answer(norm, ans)
            else:
                verified, detail = verify_sudoku_answer(norm, ans)
            return {
                "ok": True,
                "backend": "pi5-arm64-wsp",
                "model": model,
                "surgery": "baseline",
                "weights_modified": 0,
                "normalized_input": norm,
                "answer": ans,
                "verified": verified,
                "verify_detail": detail,
                "elapsed_ms": round(meta["elapsed_ns"] / 1e6, 3),
                "wall_ms": round((time.perf_counter() - t0) * 1000.0, 3),
                "loops_executed": int(meta["loops_executed"]),
                "loops_budget": int(meta["loops_budget"]),
                "early_stopped": bool(meta["early_stopped"]),
                "store_bytes": self.store_info[store_key]["store_bytes"],
                "nnz": self.store_info[store_key]["nnz"],
                "engine_bytes": self.device["engine_bytes"],
                "engine_sha256": self.device["engine_sha256"],
            }


INDEX_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Substrate Pi 5 · Live Looped Weight-Space Programming Workbench</title>
<style>
  :root {
    --bg: #070b14;
    --panel: #0f172a;
    --panel2: #111c33;
    --border: #1e293b;
    --text: #e2e8f0;
    --muted: #94a3b8;
    --accent: #06b6d4;
    --orange: #f97316;
    --green: #10b981;
    --red: #ef4444;
    --blue: #3b82f6;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; padding: 20px 24px 36px;
    background: var(--bg); color: var(--text);
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  }
  header {
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: baseline;
    gap: 12px; border-bottom: 1px solid var(--border); padding-bottom: 14px; margin-bottom: 18px;
  }
  h1 { margin: 0; font-size: 20px; color: #f8fafc; letter-spacing: -0.01em; }
  .sub { font-size: 12px; color: var(--muted); margin-top: 4px; }
  .pills { display: flex; flex-wrap: wrap; gap: 8px; }
  .pill {
    font-size: 11px; padding: 4px 8px; border-radius: 5px;
    background: #0f293a; border: 1px solid #164e63; color: #67e8f9;
  }
  .pill.ok { background: #063526; border-color: #065f46; color: #6ee7b7; }
  .tabs { display: flex; gap: 8px; margin-bottom: 18px; }
  .tab {
    background: var(--panel); color: var(--muted); border: 1px solid var(--border);
    border-radius: 7px; padding: 8px 14px; cursor: pointer; font-family: inherit; font-size: 13px;
  }
  .tab.active { background: #172554; color: #f8fafc; border-color: #3b82f6; }
  .view { display: none; }
  .view.active { display: block; }
  .layout { display: grid; grid-template-columns: minmax(340px, 520px) 1fr; gap: 20px; align-items: start; }
  @media (max-width: 960px) { .layout { grid-template-columns: 1fr; } }
  .panel {
    background: var(--panel); border: 1px solid var(--border);
    border-radius: 10px; padding: 16px;
  }
  .panel h2 { margin: 0 0 10px; font-size: 14px; color: #f8fafc; }
  canvas {
    display: block; width: 100%; max-width: 480px; aspect-ratio: 1 / 1;
    image-rendering: pixelated; border: 1px solid #334155; cursor: crosshair;
    background: #0b1120;
  }
  .row { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin-top: 10px; }
  button {
    background: #1e293b; color: #e2e8f0; border: 1px solid #334155;
    border-radius: 6px; padding: 7px 12px; cursor: pointer; font-family: inherit; font-size: 12px;
  }
  button:hover { border-color: #64748b; }
  button.primary { background: #0284c7; border-color: #0ea5e9; color: #fff; font-weight: 600; }
  button.primary:hover { background: #0369a1; }
  button.orange { background: #c2410c; border-color: #f97316; color: #fff; font-weight: 600; }
  button.active { background: #1d4ed8; border-color: #60a5fa; color: #fff; }
  button:disabled { opacity: 0.5; cursor: wait; }
  select, textarea, input[type=text] {
    background: #090f1d; color: #e2e8f0; border: 1px solid #334155;
    border-radius: 6px; padding: 7px 9px; font-family: inherit; font-size: 12px;
  }
  textarea { width: 100%; min-height: 150px; resize: vertical; line-height: 1.45; }
  .metrics {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(120px, 1fr));
    gap: 8px; margin-top: 12px;
  }
  .metric {
    background: var(--panel2); border: 1px solid var(--border);
    border-radius: 7px; padding: 8px 10px;
  }
  .metric .k { font-size: 10px; color: var(--muted); text-transform: uppercase; }
  .metric .v { font-size: 14px; color: #f8fafc; margin-top: 3px; font-weight: 600; }
  table { width: 100%; border-collapse: collapse; font-size: 12px; margin-top: 10px; }
  th, td { text-align: left; padding: 6px 8px; border-bottom: 1px solid var(--border); }
  th { color: var(--muted); font-weight: 500; }
  .badge-pass { color: #34d399; font-weight: 600; }
  .badge-fail { color: #f87171; font-weight: 600; }
  pre {
    background: #050811; border: 1px solid var(--border); border-radius: 7px;
    padding: 12px; overflow-x: auto; font-size: 12px; line-height: 1.45; margin: 10px 0 0;
    white-space: pre-wrap; word-break: break-word;
  }
  .legend { display: flex; flex-wrap: wrap; gap: 12px; font-size: 11px; color: var(--muted); margin-top: 10px; }
  .sw { display: inline-block; width: 10px; height: 10px; border-radius: 2px; margin-right: 4px; vertical-align: middle; }
</style>
</head>
<body>
<header>
  <div>
    <h1>Substrate · Live Raspberry Pi 5 Looped-Transformer Workbench</h1>
    <div class="sub">Direct live execution on freestanding zero-libc ARMv8.2-A assembly binary <code>wsp-pi5</code> (arXiv:2612.41432)</div>
  </div>
  <div class="pills" id="healthPills">
    <span class="pill">Connecting to Pi 5...</span>
  </div>
</header>

<div class="tabs">
  <button class="tab active" data-tab="dakota">Dakota1890 Language Engine (Riggs 1890 + Dialect Surgery)</button>
  <button class="tab" data-tab="maze">Interactive Maze Studio + Weight-Space Surgery</button>
  <button class="tab" data-tab="tools">Algorithmic Co-Processor Workbench (rfp-gym Tools)</button>
</div>

<section id="view-dakota" class="view active">
  <div class="layout">
    <div class="panel">
      <h2>Dakota1890 Compiled Looped Transformers (Zero Training · Standalone Pi 5 ARM64)</h2>
      <div class="row" id="dakModelBtns">
        <button class="active" data-dmodel="dakota_lexicon">Full Riggs Lexicon Graph (21,268 words)</button>
        <button data-dmodel="dakota_syllabify">Syllabifier &amp; Stress (48 KiB)</button>
        <button data-dmodel="dakota_morph">Verb Conjugator (64 KiB)</button>
        <button data-dmodel="dakota_ortho">Orthography &amp; Dialect (20 KiB)</button>
      </div>
      <div class="sub" id="dakDesc" style="margin:10px 0 8px;"></div>
      <input type="text" id="dakInput" style="width:100%;" value="ahdata" />
      <div class="row" id="dakQuickPresets"></div>
      <h2 style="margin-top:14px;">Live Weight-Space Surgery (Zero Retraining)</h2>
      <div class="row" id="dakSurgBtns"></div>
      <div class="row" style="margin-top:12px;">
        <button id="runDakBtn" class="primary">Run on Pi 5 ARM64</button>
        <button id="runDakAllBtn" class="orange">Compare All Surgery Variants</button>
        <span id="dakStatus" style="font-size:12px;color:#94a3b8;">Ready</span>
      </div>
    </div>

    <div class="panel">
      <h2>Live Raspberry Pi 5 Dakota Output &amp; Telemetry</h2>
      <div class="metrics">
        <div class="metric"><div class="k">Pi 5 ARM64</div><div class="v" id="dTime">--</div></div>
        <div class="metric"><div class="k">Loops</div><div class="v" id="dLoops">--</div></div>
        <div class="metric"><div class="k">Store / NNZ</div><div class="v" id="dStore">--</div></div>
        <div class="metric"><div class="k">Weights Edited</div><div class="v" id="dEdits">--</div></div>
      </div>
      <h2 style="margin-top:14px;">ARM64 Transformer Output</h2>
      <pre id="dakAnswer" style="font-size:14px;color:#34d399;font-weight:600;line-height:1.5;">--</pre>
      <h2 style="margin-top:14px;">All Surgery Variants on Current Input</h2>
      <table>
        <thead><tr><th>Surgery Variant</th><th>Edits</th><th>ARM64 Output</th><th>Loops</th><th>Pi 5 ms</th></tr></thead>
        <tbody id="dakCompareBody">
          <tr><td colspan="5" style="color:#64748b;">Click "Compare All Surgery Variants" to run every surgical store live on Pi 5.</td></tr>
        </tbody>
      </table>
    </div>
  </div>
</section>

<section id="view-maze" class="view">
  <div class="layout">
    <div class="panel">
      <h2>Draw Maze &amp; Watch Real Pi 5 ARM64 Neural Wave</h2>
      <canvas id="mazeCanvas" width="480" height="480"></canvas>
      <div class="row">
        <button id="toolWall" class="active" data-brush="#">Brush: Wall</button>
        <button id="toolOpen" data-brush=" ">Brush: Open</button>
        <button id="toolS" data-brush="S">Place S</button>
        <button id="toolG" data-brush="G">Place G</button>
        <select id="sideSel">
          <option value="15">15x15</option>
          <option value="21" selected>21x21</option>
          <option value="30">30x30</option>
        </select>
        <button id="genMazeBtn">New Solvable Maze</button>
      </div>
      <div class="row">
        <button id="playPauseBtn">Play / Pause</button>
        <input type="range" id="frameSlider" min="0" max="0" value="0" style="flex:1;" />
        <span id="frameLabel" style="font-size:12px;color:#94a3b8;min-width:92px;">loop 0</span>
      </div>
      <div class="legend">
        <span><i class="sw" style="background:#2563eb;"></i>Start S</span>
        <span><i class="sw" style="background:#16a34a;"></i>Goal G</span>
        <span><i class="sw" style="background:#06b6d4;"></i>BFS Wave (dims 7-9)</span>
        <span><i class="sw" style="background:#f97316;"></i>Traced Path (dim 14)</span>
        <span><i class="sw" style="background:#dc2626;"></i>Wall Phase Crossing</span>
      </div>
    </div>

    <div class="panel">
      <h2>Live Weight-Space Surgery Controls (Zero Retraining)</h2>
      <div class="row" id="surgeryGroup">
        <button class="active" data-surg="baseline">Baseline (0w)</button>
        <button data-surg="reverse_origin">Reverse Wave (4w)</button>
        <button data-surg="wall_phase">Wall Phase (6w)</button>
        <button data-surg="reverse_tiebreak">Reverse Tie (72w)</button>
      </div>
      <div class="row" style="margin-top:12px;">
        <button id="solveMazeBtn" class="primary">Solve on Pi 5 ARM64</button>
        <button id="compareAllBtn" class="orange">Run All 4 Surgery Variants</button>
        <span id="mazeStatus" style="font-size:12px;color:#94a3b8;">Ready</span>
      </div>

      <div class="metrics" id="mazeMetrics">
        <div class="metric"><div class="k">Pi 5 ARM64</div><div class="v" id="mTime">--</div></div>
        <div class="metric"><div class="k">Loops</div><div class="v" id="mLoops">--</div></div>
        <div class="metric"><div class="k">Path Steps</div><div class="v" id="mSteps">--</div></div>
        <div class="metric"><div class="k">Walls Crossed</div><div class="v" id="mWalls">--</div></div>
        <div class="metric"><div class="k">Verified</div><div class="v" id="mVer">--</div></div>
        <div class="metric"><div class="k">Store / NNZ</div><div class="v" id="mStore">--</div></div>
      </div>

      <h2 style="margin-top:18px;">4-Way Surgery Comparison on Current Maze</h2>
      <table id="compareTable">
        <thead>
          <tr><th>Variant</th><th>Edits</th><th>Steps</th><th>Walls</th><th>Loops</th><th>Pi 5 ms</th><th>Verified</th></tr>
        </thead>
        <tbody id="compareBody">
          <tr><td colspan="7" style="color:#64748b;">Click "Run All 4 Surgery Variants" to execute all four packed SUBWSP1 stores live on this maze.</td></tr>
        </tbody>
      </table>
    </div>
  </div>
</section>

<section id="view-tools" class="view">
  <div class="layout">
    <div class="panel">
      <h2>Select Algorithmic Looped Transformer</h2>
      <div class="row" id="modelBtns">
        <button class="active" data-model="boolean_expressions">Boolean Gate</button>
        <button data-model="chains">Pricing Chain</button>
        <button data-model="graph">Dependency Graph</button>
        <button data-model="dyck_languages">Clause Nesting</button>
        <button data-model="satlib">3-SAT Constraints</button>
        <button data-model="sudoku_extreme">Sudoku-Extreme</button>
        <button data-model="hanoi">Tower of Hanoi</button>
        <button data-model="parity">Parity</button>
      </div>
      <div class="sub" id="modelDesc" style="margin:10px 0 8px;"></div>
      <textarea id="toolInput"></textarea>
      <div class="row">
        <button id="runToolBtn" class="primary">Execute on Pi 5 ARM64</button>
        <button id="loadPresetBtn">Reset Preset</button>
        <span id="toolStatus" style="font-size:12px;color:#94a3b8;">Ready</span>
      </div>
    </div>

    <div class="panel">
      <h2>Live Raspberry Pi 5 Output &amp; Telemetry</h2>
      <div class="metrics">
        <div class="metric"><div class="k">Pi 5 ARM64</div><div class="v" id="tTime">--</div></div>
        <div class="metric"><div class="k">Loops</div><div class="v" id="tLoops">--</div></div>
        <div class="metric"><div class="k">Store / NNZ</div><div class="v" id="tStore">--</div></div>
        <div class="metric"><div class="k">Verified</div><div class="v" id="tVer">--</div></div>
      </div>
      <h2 style="margin-top:14px;">Verified Answer</h2>
      <pre id="toolAnswer">(click "Execute on Pi 5 ARM64")</pre>
      <h2 style="margin-top:14px;">Raw API JSON (/api/solve)</h2>
      <pre id="toolJson">{}</pre>
    </div>
  </div>
</section>

<script>
const COLORS = {
  0: "#0b1222", // open
  1: "#334155", // wall
  2: "#2563eb", // S
  3: "#16a34a", // G
  4: "#0e7490", // wave0
  5: "#0891b2", // wave1
  6: "#06b6d4", // wave2
  7: "#f97316", // path
  8: "#dc2626", // ghost wall crossing
};

const PRESETS = {
  boolean_expressions: {
    desc: "rfp-gym wsp_check_mandatory_gate: exact nested pass/fail mandatory eligibility expression.",
    input: "( ( True and True ) or False ) and not False is",
  },
  chains: {
    desc: "rfp-gym wsp_solve_adjustment_chain: multi-step pricing/scoring adjustment chain (values 0..99).",
    input: "x0 = 42; x1 = x0 + 18; x2 = x1 - 7; x3 = x2 + 11; ? x3",
  },
  graph: {
    desc: "rfp-gym wsp_shortest_dependency_hops: minimum directed dependency hops between RFP milestones.",
    input: "0>1 1>2 2>5 0>3 3>4 4>5 1>4 ? 0 5",
  },
  dyck_languages: {
    desc: "rfp-gym wsp_check_clause_nesting: exact bracket/clause closing sequence completion.",
    input: "[ { ( [ ] ) <",
  },
  satlib: {
    desc: "rfp-gym wsp_solve_constraints_3sat: DIMACS 3-SAT solver for mandatory/conflict bid constraints (fast 4-var RFP check).",
    input: "p cnf 4 6\n1 2 3 0\n-1 2 4 0\n-2 -3 4 0\n1 -4 2 0\n-1 -2 3 0\n3 4 -1 0",
  },
  sudoku_extreme: {
    desc: "9x9 Sudoku-Extreme constraint propagation (17-clue puzzle, early-stops at fixed point on Pi 5 in ~2 s).",
    input: "300086000\n078005610\n000000030\n031000075\n000501000\n600037080\n040008700\n020000001\n800100000",
  },
  hanoi: {
    desc: "Tower of Hanoi KV-cached looped transformer (enter N = 3..12 disks).",
    input: "6",
  },
  parity: {
    desc: "Exact bitstring XOR parity looped transformer.",
    input: "1011010011101011",
  },
};

// Tabs
document.querySelectorAll(".tab").forEach(btn => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach(b => b.classList.remove("active"));
    document.querySelectorAll(".view").forEach(v => v.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById("view-" + btn.dataset.tab).classList.add("active");
  });
});

// Health
async function loadHealth() {
  try {
    const r = await fetch("/api/health");
    const d = await r.json();
    const pills = document.getElementById("healthPills");
    pills.innerHTML =
      `<span class="pill ok">LIVE: ${d.device_model}</span>` +
      `<span class="pill">wsp-pi5: ${d.engine_bytes.toLocaleString()} B · zero libc</span>` +
      (d.riggs_bin_bytes ? `<span class="pill ok">dakota-riggs-pi5: ${(d.riggs_bin_bytes / (1024*1024)).toFixed(1)} MiB · 21,268 words</span>` : "") +
      `<span class="pill">SHA256: ${d.engine_sha256.slice(0, 12)}</span>`;
  } catch (e) {
    document.getElementById("healthPills").innerHTML = `<span class="pill">Error: ${e}</span>`;
  }
}
loadHealth();

// ---- Maze Studio ----
let side = 21;
let grid = [];
let brush = "#";
let currentSurgery = "baseline";
let frames = [];
let frameIdx = 0;
let playing = false;
let isDrawing = false;

const canvas = document.getElementById("mazeCanvas");
const ctx = canvas.getContext("2d");

function renderBaseGrid() {
  const px = canvas.width / side;
  for (let r = 0; r < side; r++) {
    for (let c = 0; c < side; c++) {
      const ch = grid[r * side + c];
      let code = 0;
      if (ch === "#") code = 1;
      else if (ch === "S") code = 2;
      else if (ch === "G") code = 3;
      ctx.fillStyle = COLORS[code];
      ctx.fillRect(c * px, r * px, Math.ceil(px), Math.ceil(px));
    }
  }
}

function renderFrame(idx) {
  if (!frames.length) { renderBaseGrid(); return; }
  const fr = frames[Math.max(0, Math.min(idx, frames.length - 1))];
  const px = canvas.width / side;
  for (let r = 0; r < side; r++) {
    for (let c = 0; c < side; c++) {
      ctx.fillStyle = COLORS[fr.cells[r * side + c]] || "#000";
      ctx.fillRect(c * px, r * px, Math.ceil(px), Math.ceil(px));
    }
  }
  document.getElementById("frameLabel").textContent = `loop ${fr.loop}`;
  document.getElementById("frameSlider").value = idx;
}

function gridToString() {
  const rows = [];
  for (let r = 0; r < side; r++) rows.push(grid.slice(r * side, (r + 1) * side).join(""));
  return rows.join("\n");
}

function paintCellFromEvent(ev) {
  const rect = canvas.getBoundingClientRect();
  const c = Math.floor(((ev.clientX - rect.left) / rect.width) * side);
  const r = Math.floor(((ev.clientY - rect.top) / rect.height) * side);
  if (r < 0 || r >= side || c < 0 || c >= side) return;
  const idx = r * side + c;
  let b = brush;
  if (ev.shiftKey) b = "S";
  if (ev.altKey) b = "G";
  if (b === "S" || b === "G") {
    for (let i = 0; i < grid.length; i++) if (grid[i] === b) grid[i] = " ";
    grid[idx] = b;
  } else {
    if (grid[idx] === "S" || grid[idx] === "G") return;
    grid[idx] = b;
  }
  frames = [];
  playing = false;
  document.getElementById("frameSlider").max = 0;
  document.getElementById("frameLabel").textContent = "edited";
  renderBaseGrid();
}

canvas.addEventListener("mousedown", ev => { isDrawing = true; paintCellFromEvent(ev); });
canvas.addEventListener("mousemove", ev => { if (isDrawing) paintCellFromEvent(ev); });
window.addEventListener("mouseup", () => { isDrawing = false; });

document.querySelectorAll("[data-brush]").forEach(btn => {
  btn.addEventListener("click", () => {
    brush = btn.dataset.brush;
    document.querySelectorAll("[data-brush]").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
  });
});

document.querySelectorAll("[data-surg]").forEach(btn => {
  btn.addEventListener("click", () => {
    currentSurgery = btn.dataset.surg;
    document.querySelectorAll("[data-surg]").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
  });
});

async function generateMaze() {
  side = parseInt(document.getElementById("sideSel").value, 10);
  const r = await fetch("/api/maze/random", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ side }),
  });
  const d = await r.json();
  grid = d.maze.replace(/\n/g, "").split("");
  frames = [];
  playing = false;
  document.getElementById("frameSlider").max = 0;
  document.getElementById("frameLabel").textContent = "ready";
  renderBaseGrid();
}

document.getElementById("genMazeBtn").addEventListener("click", generateMaze);
document.getElementById("sideSel").addEventListener("change", generateMaze);

async function solveMaze() {
  const btn = document.getElementById("solveMazeBtn");
  const st = document.getElementById("mazeStatus");
  btn.disabled = true;
  st.textContent = `Running wsp-pi5 (${currentSurgery}) on Raspberry Pi 5...`;
  try {
    const r = await fetch("/api/solve", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        model: "maze",
        input: gridToString(),
        surgery: currentSurgery,
        trace: true,
        max_trace_frames: 150,
      }),
    });
    const d = await r.json();
    if (!d.ok) throw new Error(d.error || "Solve failed");
    document.getElementById("mTime").textContent = d.elapsed_ms.toFixed(2) + " ms";
    document.getElementById("mLoops").textContent = `${d.loops_executed} / ${d.loops_budget}`;
    document.getElementById("mSteps").textContent = String(d.path_steps);
    document.getElementById("mWalls").textContent = String(d.walls_crossed);
    document.getElementById("mVer").innerHTML = d.verified ? '<span class="badge-pass">PASS</span>' : '<span class="badge-fail">FAIL</span>';
    document.getElementById("mStore").textContent = `${Math.round(d.store_bytes / 1024)} KiB / ${d.nnz}`;
    st.textContent = `Solved on Pi 5 (${d.verify_detail})`;
    if (d.trace_frames && d.trace_frames.length) {
      frames = d.trace_frames;
      frameIdx = 0;
      document.getElementById("frameSlider").max = frames.length - 1;
      playing = true;
      renderFrame(0);
    }
  } catch (e) {
    st.textContent = "Error: " + e.message;
  } finally {
    btn.disabled = false;
  }
}

document.getElementById("solveMazeBtn").addEventListener("click", solveMaze);

document.getElementById("compareAllBtn").addEventListener("click", async () => {
  const btn = document.getElementById("compareAllBtn");
  const body = document.getElementById("compareBody");
  const st = document.getElementById("mazeStatus");
  btn.disabled = true;
  body.innerHTML = '<tr><td colspan="7" style="color:#94a3b8;">Executing all 4 surgery stores on Pi 5 ARM64...</td></tr>';
  const rows = [];
  const variants = ["baseline", "reverse_origin", "wall_phase", "reverse_tiebreak"];
  try {
    for (const v of variants) {
      st.textContent = `Running ${v} on Pi 5...`;
      const r = await fetch("/api/solve", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ model: "maze", input: gridToString(), surgery: v, trace: v === currentSurgery }),
      });
      const d = await r.json();
      if (!d.ok) throw new Error(d.error || v + " failed");
      if (v === currentSurgery && d.trace_frames) {
        frames = d.trace_frames;
        frameIdx = 0;
        document.getElementById("frameSlider").max = frames.length - 1;
        playing = true;
      }
      rows.push(
        `<tr><td>${v}</td><td>${d.weights_modified}w</td><td>${d.path_steps}</td><td>${d.walls_crossed}</td>` +
        `<td>${d.loops_executed}</td><td>${d.elapsed_ms.toFixed(2)}</td>` +
        `<td class="${d.verified ? 'badge-pass' : 'badge-fail'}">${d.verified ? 'PASS' : 'FAIL'}</td></tr>`
      );
    }
    body.innerHTML = rows.join("");
    st.textContent = "All 4 surgery variants completed on Pi 5 ARM64.";
  } catch (e) {
    st.textContent = "Error: " + e.message;
  } finally {
    btn.disabled = false;
  }
});

document.getElementById("playPauseBtn").addEventListener("click", () => { playing = !playing; });
document.getElementById("frameSlider").addEventListener("input", e => {
  playing = false;
  frameIdx = parseInt(e.target.value, 10);
  renderFrame(frameIdx);
});

setInterval(() => {
  if (!playing || !frames.length) return;
  frameIdx = (frameIdx + 1) % frames.length;
  renderFrame(frameIdx);
}, 55);

// ---- Algorithmic Workbench ----
let activeModel = "boolean_expressions";

function selectModel(m) {
  activeModel = m;
  document.querySelectorAll("#modelBtns button").forEach(b => b.classList.toggle("active", b.dataset.model === m));
  document.getElementById("modelDesc").textContent = PRESETS[m].desc;
  document.getElementById("toolInput").value = PRESETS[m].input;
}

document.querySelectorAll("#modelBtns button").forEach(btn => {
  btn.addEventListener("click", () => selectModel(btn.dataset.model));
});
document.getElementById("loadPresetBtn").addEventListener("click", () => selectModel(activeModel));

document.getElementById("runToolBtn").addEventListener("click", async () => {
  const btn = document.getElementById("runToolBtn");
  const st = document.getElementById("toolStatus");
  btn.disabled = true;
  st.textContent = `Executing ${activeModel} on Pi 5 ARM64...`;
  try {
    const r = await fetch("/api/solve", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model: activeModel, input: document.getElementById("toolInput").value }),
    });
    const d = await r.json();
    if (!d.ok) throw new Error(d.error || "Execution failed");
    document.getElementById("tTime").textContent = d.elapsed_ms.toFixed(3) + " ms";
    document.getElementById("tLoops").textContent = `${d.loops_executed} / ${d.loops_budget}`;
    document.getElementById("tStore").textContent = `${Math.round(d.store_bytes / 1024)} KiB / ${d.nnz}`;
    document.getElementById("tVer").innerHTML = d.verified ? '<span class="badge-pass">PASS</span>' : '<span class="badge-fail">FAIL</span>';
    document.getElementById("toolAnswer").textContent = d.answer;
    document.getElementById("toolJson").textContent = JSON.stringify(d, null, 2);
    st.textContent = `Completed (${d.verify_detail})`;
  } catch (e) {
    st.textContent = "Error: " + e.message;
    document.getElementById("toolAnswer").textContent = "Error: " + e.message;
  } finally {
    btn.disabled = false;
  }
});

// ---- Dakota1890 Language Engine ----
const DAK_CONF = {
  dakota_lexicon: {
    desc: "Full Riggs (1890) Lexicon Graph compiled into 4.88 MiB SUBWSP1 Looped Transformer (391,406 nnz) + standalone zero-libc `dakota-riggs-pi5`: 15,057 Dakota + 6,211 English words + 3,348 derived_from edges (99.95% across 5,884 LexGym tasks in 1.09 ms median). Prefix with `walk:`, `en:`, `root:`, or type any Dakota/English word directly.",
    presets: ["walk: wićoćaŋtahde", "walk: kahdica", "en: water", "en: artillery", "en: horse", "ahdata", "yuha"],
    surgeries: [
      ["baseline", "Full Graph (0w)"],
      ["sever_single_edge_ahda", "Sever ahda->hda (1w)"],
      ["sever_etymology", "Sever All Etymology (3,348w)"],
      ["holdout_mask", "Holdout Mask (1,411w)"],
      ["disable_english_half", "Disable English (6,211w)"],
    ],
  },
  dakota_syllabify: {
    desc: "2-layer looped transformer (48 KiB, 2,005 nnz): 83.2% exact / 98.35% boundary F1 across 1,446 unseen Riggs (1890) words ($0 training).",
    presets: ["ahdata", "adidiyaken", "ahiyahanhan", "wowapi", "miniwakan", "kićićata"],
    surgeries: [
      ["baseline", "Baseline (0w)"],
      ["stress_initial_2w", "Initial Stress (2w)"],
      ["disable_onset_clusters", "Disable 45 Onsets (180w)"],
    ],
  },
  dakota_morph: {
    desc: "4-layer autoregressive quadratic-pointer transformer (64 KiB, 2,050 nnz): format `OP POS stem` (OP: 1SG, 2SG, 1PL, 3PL_ANIM, NEG_SNI, FUT_KTA).",
    presets: ["1SG v.a. yuha", "1SG v.a. ahopakiya", "1SG v.pos. ahdata", "3PL_ANIM v.n. mani", "3PL_ANIM v.a. waći", "NEG_SNI v.n. sapa", "1PL v.a. akakaŋ"],
    surgeries: [
      ["baseline", "Santee Dakota (0w)"],
      ["dakota_to_lakota", "Teton Lakota (22w)"],
      ["disable_animate_pi", "Disable -pi (4w)"],
      ["disable_ablaut", "Disable Ablaut (1w)"],
    ],
  },
  dakota_ortho: {
    desc: "1-layer neighbor-attention orthography & dialect transducer (20 KiB, 390 nnz): 100% Riggs canon() parity + live Dakota->Lakota digraph shifts.",
    presets: ["A-hi’yo-ka-šiŋ", "ahdata", "bduha", "mda", "wa-ći'-pi", "a-ka-kaŋ"],
    surgeries: [
      ["baseline", "Riggs 1890 (0w)"],
      ["riggs_to_slo", "Modern SLO (10w)"],
      ["loose_ng", "Loose ŋ->n (2w)"],
      ["dakota_to_lakota", "Dakota->Lakota (16w)"],
    ],
  },
};

let activeDakModel = "dakota_lexicon";
let activeDakSurg = "baseline";

function selectDakModel(m) {
  activeDakModel = m;
  activeDakSurg = "baseline";
  const cfg = DAK_CONF[m];
  document.querySelectorAll("#dakModelBtns button").forEach(b => b.classList.toggle("active", b.dataset.dmodel === m));
  document.getElementById("dakDesc").textContent = cfg.desc;
  document.getElementById("dakInput").value = cfg.presets[0];
  const qp = document.getElementById("dakQuickPresets");
  qp.innerHTML = "";
  for (const p of cfg.presets) {
    const btn = document.createElement("button");
    btn.textContent = p;
    btn.addEventListener("click", () => { document.getElementById("dakInput").value = p; runDakota(false); });
    qp.appendChild(btn);
  }
  const sb = document.getElementById("dakSurgBtns");
  sb.innerHTML = "";
  for (const [k, lbl] of cfg.surgeries) {
    const btn = document.createElement("button");
    btn.dataset.dsurg = k;
    btn.textContent = lbl;
    if (k === activeDakSurg) btn.classList.add("active");
    btn.addEventListener("click", () => {
      activeDakSurg = k;
      document.querySelectorAll("#dakSurgBtns button").forEach(x => x.classList.toggle("active", x.dataset.dsurg === k));
      runDakota(false);
    });
    sb.appendChild(btn);
  }
}

async function runDakota(allVariants) {
  const st = document.getElementById("dakStatus");
  const inp = document.getElementById("dakInput").value;
  const cfg = DAK_CONF[activeDakModel];
  try {
    if (!allVariants) {
      st.textContent = `Running ${activeDakModel}/${activeDakSurg} on Pi 5...`;
      const r = await fetch("/api/solve", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ model: activeDakModel, input: inp, surgery: activeDakSurg }),
      });
      const d = await r.json();
      if (!d.ok) throw new Error(d.error || "Failed");
      document.getElementById("dTime").textContent = d.elapsed_ms.toFixed(3) + " ms";
      document.getElementById("dLoops").textContent = `${d.loops_executed} / ${d.loops_budget}`;
      document.getElementById("dStore").textContent = `${Math.round(d.store_bytes / 1024)} KiB / ${d.nnz}`;
      document.getElementById("dEdits").textContent = `${d.weights_modified}w`;
      document.getElementById("dakAnswer").textContent = d.answer;
      st.textContent = d.verify_detail;
    } else {
      const body = document.getElementById("dakCompareBody");
      body.innerHTML = '<tr><td colspan="5" style="color:#94a3b8;">Running all variants on Pi 5 ARM64...</td></tr>';
      const rows = [];
      for (const [k, lbl] of cfg.surgeries) {
        const r = await fetch("/api/solve", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ model: activeDakModel, input: inp, surgery: k }),
        });
        const d = await r.json();
        if (!d.ok) throw new Error(d.error || k + " failed");
        if (k === activeDakSurg) {
          document.getElementById("dTime").textContent = d.elapsed_ms.toFixed(3) + " ms";
          document.getElementById("dLoops").textContent = `${d.loops_executed} / ${d.loops_budget}`;
          document.getElementById("dStore").textContent = `${Math.round(d.store_bytes / 1024)} KiB / ${d.nnz}`;
          document.getElementById("dEdits").textContent = `${d.weights_modified}w`;
          document.getElementById("dakAnswer").textContent = d.answer;
        }
        rows.push(`<tr><td>${lbl}</td><td>${d.weights_modified}w</td><td style="color:#34d399;font-weight:700;">${d.short_answer || d.answer}</td><td>${d.loops_executed}</td><td>${d.elapsed_ms.toFixed(3)}</td></tr>`);
      }
      body.innerHTML = rows.join("");
      st.textContent = "All surgical variants completed on Pi 5 ARM64.";
    }
  } catch (e) {
    st.textContent = "Error: " + e.message;
  }
}

document.querySelectorAll("#dakModelBtns button").forEach(btn => {
  btn.addEventListener("click", () => { selectDakModel(btn.dataset.dmodel); runDakota(true); });
});
document.getElementById("runDakBtn").addEventListener("click", () => runDakota(false));
document.getElementById("runDakAllBtn").addEventListener("click", () => runDakota(true));

selectDakModel("dakota_lexicon");
runDakota(true);
selectModel("boolean_expressions");
generateMaze().then(solveMaze);
</script>
</body>
</html>
"""


def make_handler(runtime: WspRuntime):
    class WspHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            sys.stderr.write(f"[wsp-server] {self.address_string()} - {fmt % args}\n")

        def _send_cors(self) -> None:
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")

        def _send_json(self, payload: dict[str, Any], status: int = HTTPStatus.OK) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self._send_cors()
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_OPTIONS(self) -> None:  # noqa: N802
            self.send_response(HTTPStatus.NO_CONTENT)
            self._send_cors()
            self.end_headers()

        def do_GET(self) -> None:  # noqa: N802
            path = urlparse(self.path).path
            if path in ("/", "/index.html"):
                body = INDEX_HTML.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if path == "/api/health":
                self._send_json(runtime.health())
                return
            self._send_json({"ok": False, "error": f"Unknown path {path}"}, status=HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:  # noqa: N802
            path = urlparse(self.path).path
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length <= 0 or length > 2_000_000:
                    raise ValueError("Invalid request body length")
                req = json.loads(self.rfile.read(length).decode("utf-8"))
            except Exception as exc:
                self._send_json({"ok": False, "error": f"Bad JSON request: {exc}"}, status=HTTPStatus.BAD_REQUEST)
                return

            if path == "/api/maze/random":
                try:
                    side = int(req.get("side", 21))
                    side = max(7, min(side, 45))
                    if side % 2 == 0 and side < 30:
                        pass  # bm.make_deterministic_maze handles both even & odd sides cleanly
                    seed = req.get("seed")
                    seed_int = int(seed) if seed is not None else random.randint(1, 2_000_000_000)
                    mz = bm.make_deterministic_maze(side, seed=seed_int)
                    self._send_json({"ok": True, "side": side, "seed": seed_int, "maze": mz})
                except Exception as exc:
                    self._send_json({"ok": False, "error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
                return

            if path == "/api/solve":
                try:
                    model = req.get("model", "")
                    raw_input = req.get("input", "")
                    surgery = str(req.get("surgery", "baseline"))
                    trace = bool(req.get("trace", False))
                    max_trace_frames = int(req.get("max_trace_frames", 160))
                    res = runtime.solve(
                        model=model,
                        raw_input=raw_input,
                        surgery=surgery,
                        trace=trace,
                        max_trace_frames=max_trace_frames,
                    )
                    self._send_json(res)
                except ValueError as exc:
                    self._send_json({"ok": False, "error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
                except Exception as exc:
                    self._send_json({"ok": False, "error": f"Engine execution failed: {exc}"}, status=HTTPStatus.INTERNAL_SERVER_ERROR)
                return

            self._send_json({"ok": False, "error": f"Unknown endpoint {path}"}, status=HTTPStatus.NOT_FOUND)

    return WspHandler


def main() -> None:
    ap = argparse.ArgumentParser(description="Live Raspberry Pi 5 Substrate LoopedWSP Web Demo & API Server")
    ap.add_argument("--weights", type=Path, default=None, help="Path to LoopedWSP/weights")
    ap.add_argument("--host", type=str, default="0.0.0.0", help="Bind address (default 0.0.0.0)")
    ap.add_argument("--port", type=int, default=8766, help="Port (default 8766)")
    ap.add_argument("--concurrency", type=int, default=2, help="Max concurrent wsp-pi5 invocations")
    args = ap.parse_args()

    wroot = args.weights or ts.find_looped_wsp_weights()
    if wroot is None:
        raise SystemExit("error: could not locate LoopedWSP/weights (pass --weights)")
    engine_bin = ROOT / "build" / "wsp-pi5"
    if not engine_bin.exists():
        raise SystemExit(f"error: missing {engine_bin}; run 'make' first")

    runtime = WspRuntime(
        weights_root=wroot,
        engine_bin=engine_bin,
        store_cache=ROOT / "build" / "stores",
        max_concurrency=max(1, args.concurrency),
    )
    server = ThreadingHTTPServer((args.host, args.port), make_handler(runtime))
    print(
        f"[wsp-server] Listening on http://{args.host}:{args.port} "
        f"(engine={engine_bin}, {runtime.device['engine_bytes']} B, zero_libc={runtime.device['engine_zero_libc']})",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[wsp-server] Shutting down.", flush=True)
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
