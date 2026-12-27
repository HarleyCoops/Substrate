#!/usr/bin/env python3
"""Compile the full Stephen R. Riggs (1890) Dakota-English & English-Dakota Lexicon Graph
into a pure SUBWSP1 v1 Looped Weight-Space Programming Transformer (`dakota_lexicon.wsp`)
plus a 64-byte-aligned binary card payload (`riggs_payload.bin`).

Zero training, zero gradient descent, $0.00 compute.
Executes natively on the unchanged 42,112-byte zero-libc ARMv8.2-A binary `build/wsp-pi5`
AND embeds directly into the standalone zero-libc Pi 5 binary `build/dakota-riggs-pi5`.

Graph compiled into Transformer weights:
- 15,057 unique canonical Dakota headwords (16,227 total Riggs 1890 entries incl. homographs)
-  6,211 unique English headwords (6,579 (english, pos) senses from Riggs English-Dakota half)
-  3,335 acyclic `derived_from` morphological graph edges (up to 5-hop etymology chains!)
- Multi-hop etymology traversal runs inside the Looped Transformer's own loop iterations,
  halting via bit-exact fixed-point convergence in `wsp-pi5`.
- Live Weight-Space Surgeries (zero retraining):
    - `baseline`               (0w)     : full 21,268-node graph
    - `sever_single_edge_ahda` (1w)     : cuts `ahda -> hda` in 1 weight (stops 5-hop chain at `ahda`)
    - `sever_etymology`        (3,335w) : cuts all `derived_from` edges while keeping 100% lookup
    - `holdout_mask`           (1,401w) : amputates all 1,401 held-out families (0% leakage test)
    - `disable_english_half`   (6,211w) : disables English-Dakota half while keeping Dakota intact
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import re
import struct
import sys
import unicodedata
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
STORE_DIR = ROOT / "store"
for d in (HERE, STORE_DIR):
    if str(d) not in sys.path:
        sys.path.insert(0, str(d))

import pack as pk  # noqa: E402
import verify as vf  # noqa: E402

# Unified 40-symbol alphabet (0 = PAD, 1..28 = canonical Riggs Dakota, 29..39 = extra English)
DAKOTA_CHARS = "abcdeghikmnopstuwyzćġŋśźḣḳṗṭ"
EXTRA_EN_CHARS = " -fjlqrvx·œ"
UNIFIED_CHARS = DAKOTA_CHARS + EXTRA_EN_CHARS
assert len(DAKOTA_CHARS) == 28
assert len(UNIFIED_CHARS) == 39
V_CH = 40  # 0 = PAD, 1..39 = UNIFIED_CHARS
CHAR_TO_ID = {ch: i + 1 for i, ch in enumerate(UNIFIED_CHARS)}
ID_TO_CHAR = {i + 1: ch for i, ch in enumerate(UNIFIED_CHARS)}
MAX_LEN = 22

# Query modes (field 22 of single-token multi-field input)
MODE_DAK_LOOKUP = 0
MODE_EN_LOOKUP = 1
MODE_DAK_ROOT_1HOP = 2
MODE_DAK_ROOT_WALK = 3

# Residual stream layout (d_model = 2067)
WORD_DIM = MAX_LEN * V_CH  # 880
OFF_CUR_WORD = 0
OFF_MODE = OFF_CUR_WORD + WORD_DIM  # 880..883: M_DAK, M_EN, M_WALK, M_ONEHOP
CH_M_DAK = OFF_MODE + 0
CH_M_EN = OFF_MODE + 1
CH_M_WALK = OFF_MODE + 2
CH_M_ONEHOP = OFF_MODE + 3

ID_BASE = 150  # 150 * 150 = 22,500 >= 21,269
OFF_ID_HI = OFF_MODE + 4  # 884..1033
OFF_ID_LO = OFF_ID_HI + ID_BASE  # 1034..1183
OFF_NEXT_WORD = OFF_ID_LO + ID_BASE  # 1184..2063
CH_HAS_PARENT = OFF_NEXT_WORD + WORD_DIM  # 2064
CH_STEP_DONE = CH_HAS_PARENT + 1  # 2065
CH_HAS_ID = CH_STEP_DONE + 1  # 2066
D_MODEL = CH_HAS_ID + 1  # 2067

PAYLOAD_MAGIC = b"RIGGSP1\x00"
PAYLOAD_VERSION = 1

# SLO / OCR -> Riggs normalization table (matches compile_ortho.py & Dakota1890/lexgym/orthography.py)
_SLO_TO_RIGGS = str.maketrans({
    "č": "ć", "š": "ś", "ž": "ź", "ȟ": "ḣ", "ǧ": "ġ",
    "ŋ": "ŋ", "η": "ŋ", "ñ": "ŋ", "ň": "ŋ",
    "’": "'", "‘": "'", "´": "'", "`": "'", "ʼ": "'",
    "–": "-", "—": "-",
})

_PAT_PAGE = re.compile(r"\s*\(scan page (\d+)\)\s*$")
_PAT_FORMS = re.compile(r"\s*\[forms:\s*([^\]]+)\]")
_PAT_DERIVED = re.compile(r"\s*\[derived from:\s*([^\]]+)\]")
_PAT_POS = re.compile(
    r"^(?:[nv]\.|adj\.|adv\.|red\.|cont\.|part\.|prep\.|postpos\.|pron\.|"
    r"conj\.|intj\.|num\.|art\.|a prefix\.|prefix\.|suffix\.|imp\.)"
)


def find_dakota_data_dir(explicit: Path | None = None) -> Path:
    """Locate Dakota1890/data/lexgym_tasks on Windows or Raspberry Pi 5."""
    candidates = []
    if explicit is not None:
        candidates.append(explicit)
    env_dir = os.environ.get("DAKOTA_DATA_DIR")
    if env_dir:
        candidates.append(Path(env_dir))
    candidates.extend([
        Path(r"C:\Users\chris\.gemini\antigravity\scratch\Dakota1890\data\lexgym_tasks"),
        Path.home() / "substrate-looped-wsp" / "dakota_data",
        ROOT.parent.parent / "Dakota1890" / "data" / "lexgym_tasks",
        ROOT / "build" / "dakota_data",
    ])
    for c in candidates:
        if (c / "lookup_index.json").exists():
            return c
    raise FileNotFoundError(
        "Could not locate Dakota1890 lexgym_tasks/lookup_index.json. "
        "Pass --data-dir or set DAKOTA_DATA_DIR."
    )


def normalize_query_dakota(raw: str) -> str:
    """Normalize any Dakota / SLO / accented query string into plain Riggs key."""
    s = unicodedata.normalize("NFC", raw.strip().lower()).translate(_SLO_TO_RIGGS)
    # Strip hyphens, stress marks, punctuation, whitespace
    out = [ch for ch in s if ch in DAKOTA_CHARS]
    return "".join(out)


def normalize_query_english(raw: str) -> str:
    """Normalize English query string into lookup key."""
    s = unicodedata.normalize("NFC", raw.strip().lower()).replace("’", "'")
    s = re.sub(r"\s+", " ", s).strip()
    return "".join(ch for ch in s if ch in CHAR_TO_ID)


def encode_word_fields(word: str, mode: int) -> list[int]:
    """Encode a plain word + query mode into the 23-field single-token vector."""
    if mode == MODE_EN_LOOKUP:
        w = normalize_query_english(word)
    else:
        w = normalize_query_dakota(word)
    fields = [0] * (MAX_LEN + 1)
    if len(w) > MAX_LEN:
        # Impossible key: put non-matching sentinel pattern so nothing fires
        for p in range(MAX_LEN):
            fields[p] = CHAR_TO_ID.get(w[p], 39)
        fields[MAX_LEN] = int(mode)
        return fields
    for p, ch in enumerate(w):
        fields[p] = CHAR_TO_ID.get(ch, 0)
    fields[MAX_LEN] = int(mode)
    return fields


def parse_riggs_entry_str(raw: str) -> dict[str, Any]:
    """Parse one formatted lookup_index.json entry string into structured fields."""
    s = raw.strip()
    page = 0
    m = _PAT_PAGE.search(s)
    if m:
        page = int(m.group(1))
        s = s[: m.start()]
    forms: list[str] = []
    m = _PAT_FORMS.search(s)
    if m:
        forms = [x.strip() for x in m.group(1).split(",") if x.strip()]
        s = s[: m.start()] + s[m.end() :]
    derived: list[str] = []
    m = _PAT_DERIVED.search(s)
    if m:
        derived = [x.strip() for x in m.group(1).split(",") if x.strip()]
        s = s[: m.start()] + s[m.end() :]
    s = s.strip()
    parts = [p.strip() for p in s.split(", ")]
    headword = parts[0] if parts else ""
    pos = ""
    gloss = ""
    if len(parts) >= 2 and (_PAT_POS.match(parts[1]) or (len(parts[1]) <= 16 and parts[1].endswith("."))):
        pos = parts[1]
        gloss = ", ".join(parts[2:])
    else:
        gloss = ", ".join(parts[1:])
    if gloss == "(no definition printed)":
        gloss = ""
    return {
        "headword": headword,
        "pos": pos,
        "gloss": gloss,
        "derived_from": derived,
        "inflected_forms": forms,
        "page": page,
    }


def load_riggs_graph(data_dir: Path) -> dict[str, Any]:
    """Load and structure the full 15,057 Dakota + 6,211 English Riggs 1890 Lexicon Graph."""
    raw_idx: dict[str, list[str]] = json.loads(
        (data_dir / "lookup_index.json").read_text(encoding="utf-8")
    )
    dakota_keys = sorted(raw_idx.keys())
    dak_to_id = {k: i + 1 for i, k in enumerate(dakota_keys)}

    # Parse all 16,227 Dakota entries
    dak_records: list[dict[str, Any]] = []
    candidate_parent: dict[str, str] = {}
    all_derived_refs: dict[str, list[str]] = {}
    for k in dakota_keys:
        entries = [parse_riggs_entry_str(s) for s in raw_idx[k]]
        refs: list[str] = []
        for e in entries:
            for r in e["derived_from"]:
                if r in dak_to_id and r != k and r not in refs:
                    refs.append(r)
        all_derived_refs[k] = refs
        if refs:
            candidate_parent[k] = refs[0]
        dak_records.append({
            "id": dak_to_id[k],
            "kind": "dakota",
            "key": k,
            "entries": entries,
            "derived_targets": refs,
        })

    # Deterministically break the 26 cross-reference cycles so the graph is a strict DAG
    parent_edge: dict[str, str] = {}
    cycles_broken = 0
    for k in dakota_keys:
        if k not in candidate_parent:
            continue
        nxt = candidate_parent[k]
        # Check if following existing parent_edge from nxt reaches k
        cur = nxt
        creates_cycle = False
        while cur in parent_edge:
            cur = parent_edge[cur]
            if cur == k:
                creates_cycle = True
                break
        if creates_cycle:
            cycles_broken += 1
        else:
            parent_edge[k] = nxt

    # Compute hop depths & ultimate roots for verification
    depth_hist: collections.Counter[int] = collections.Counter()
    max_depth = 0
    for rec in dak_records:
        k = rec["key"]
        rec["parent_key"] = parent_edge.get(k)
        rec["parent_id"] = dak_to_id[parent_edge[k]] if k in parent_edge else 0
        cur = k
        d = 0
        while cur in parent_edge:
            cur = parent_edge[cur]
            d += 1
        rec["root_depth"] = d
        rec["root_key"] = cur
        depth_hist[d] += 1
        if d > max_depth:
            max_depth = d

    # Load all English-to-Dakota senses from rl_train, sft_train, eval_recall
    en_senses: dict[str, dict[str, dict[str, Any]]] = collections.defaultdict(dict)
    en_prompt_re = re.compile(r"English word:\s*(.+?)\s*\(([^)]+)\)\s*$")
    for fn, tier_prio in (("rl_train.jsonl", 2), ("eval_recall.jsonl", 2), ("sft_train.jsonl", 1)):
        p = data_dir / fn
        if not p.exists():
            continue
        with p.open(encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                if r.get("task") != "en_to_dak":
                    continue
                prompt = r["prompt"] if "prompt" in r else r["messages"][1]["content"]
                m = en_prompt_re.search(prompt)
                if not m:
                    continue
                ew = normalize_query_english(m.group(1))
                epos = m.group(2).strip()
                if not ew or len(ew) > MAX_LEN:
                    continue
                if "accepted" in r:
                    forms = [str(x).strip() for x in r["accepted"] if str(x).strip()]
                else:
                    ans = r["messages"][2]["content"].replace("ANSWER:", "").strip()
                    forms = [ans] if ans else []
                tier = r.get("info", {}).get("gold_tier", "")
                page = int(r.get("info", {}).get("page", 0) or 0)
                prio = 3 if tier == "two_witnesses" else tier_prio
                slot = en_senses[ew].get(epos)
                if slot is None:
                    en_senses[ew][epos] = {"pos": epos, "dakota_forms": list(forms), "page": page, "prio": prio}
                else:
                    if prio > slot["prio"]:
                        # Put higher-confidence (two_witnesses) forms first
                        merged = list(forms) + [x for x in slot["dakota_forms"] if x not in forms]
                        slot["dakota_forms"] = merged
                        slot["prio"] = prio
                    else:
                        for x in forms:
                            if x not in slot["dakota_forms"]:
                                slot["dakota_forms"].append(x)
                    if page and not slot["page"]:
                        slot["page"] = page

    english_keys = sorted(en_senses.keys())
    en_base_id = len(dakota_keys) + 1
    en_to_id = {k: en_base_id + i for i, k in enumerate(english_keys)}
    en_records: list[dict[str, Any]] = []
    for k in english_keys:
        senses = []
        for epos in sorted(en_senses[k].keys()):
            s = en_senses[k][epos]
            senses.append({
                "pos": s["pos"],
                "dakota_forms": s["dakota_forms"],
                "page": s["page"],
            })
        en_records.append({
            "id": en_to_id[k],
            "kind": "english",
            "key": k,
            "senses": senses,
        })

    # Collect held-out family Dakota keys (for `holdout_mask` surgical ablation)
    heldout_keys: set[str] = set()
    ho_path = data_dir / "eval_heldout_rule.jsonl"
    if ho_path.exists():
        with ho_path.open(encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                tp = r.get("info", {}).get("target_plain")
                if tp and tp in dak_to_id and r.get("task") != "lookup_root_gloss":
                    heldout_keys.add(tp)
                elif r.get("task") in ("syllabify", "pos", "root"):
                    w = r["prompt"].rsplit(":", 1)[-1].strip()
                    if w in dak_to_id:
                        heldout_keys.add(w)

    return {
        "dakota_keys": dakota_keys,
        "english_keys": english_keys,
        "dak_to_id": dak_to_id,
        "en_to_id": en_to_id,
        "dak_records": dak_records,
        "en_records": en_records,
        "parent_edge": parent_edge,
        "heldout_keys": sorted(heldout_keys),
        "stats": {
            "n_dakota_keys": len(dakota_keys),
            "n_dakota_entries": sum(len(r["entries"]) for r in dak_records),
            "n_english_keys": len(english_keys),
            "n_english_senses": sum(len(r["senses"]) for r in en_records),
            "n_derived_edges_acyclic": len(parent_edge),
            "n_cycles_broken": cycles_broken,
            "max_root_depth": max_depth,
            "depth_hist": {str(k): v for k, v in sorted(depth_hist.items())},
            "n_heldout_keys": len(heldout_keys),
            "vocab_out": 1 + len(dakota_keys) + len(english_keys),
        },
    }


def _coo(shape: tuple[int, int], rows: list[int], cols: list[int], vals: list[float]) -> dict[str, Any]:
    return {
        "sparse_coo": True,
        "shape": shape,
        "rows": np.asarray(rows, dtype=np.uint32),
        "cols": np.asarray(cols, dtype=np.uint32),
        "vals": np.asarray(vals, dtype=np.float64),
    }


def compile_lexicon_model(
    graph: dict[str, Any],
    surgery: str = "baseline",
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Compile the full Riggs 1890 Lexicon Graph into a SUBWSP1 Looped Transformer dict.

    Supported surgeries (zero retraining):
      - `baseline`               (0w)
      - `sever_single_edge_ahda` (1w)     : cuts `ahda -> hda` in 1 weight
      - `sever_etymology`        (3,335w) : cuts all `derived_from` graph edges
      - `holdout_mask`           (1,401w) : masks all held-out families in b1
      - `disable_english_half`   (6,211w) : masks all English headwords in b1
    """
    dak_keys: list[str] = graph["dakota_keys"]
    en_keys: list[str] = graph["english_keys"]
    parent_edge: dict[str, str] = graph["parent_edge"]
    heldout_set: set[str] = set(graph["heldout_keys"])
    n_dak = len(dak_keys)
    n_en = len(en_keys)
    n_units = n_dak + n_en
    vocab_out = 1 + n_units
    assert vocab_out <= ID_BASE * ID_BASE

    # Embeddings: 22 character-position fields + 1 mode field
    embs: list[dict[str, Any]] = []
    for p in range(MAX_LEN):
        r = list(range(V_CH))
        c = [OFF_CUR_WORD + p * V_CH + s for s in range(V_CH)]
        v = [1.0] * V_CH
        embs.append(_coo((V_CH, D_MODEL), r, c, v))

    # Field 22: MODE (0=DAK_LOOKUP, 1=EN_LOOKUP, 2=DAK_ROOT_1HOP, 3=DAK_ROOT_WALK)
    embs.append(_coo(
        (4, D_MODEL),
        [0, 1, 2, 2, 3, 3],
        [CH_M_DAK, CH_M_EN, CH_M_DAK, CH_M_ONEHOP, CH_M_DAK, CH_M_WALK],
        [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
    ))

    # Layer 0: Sparse Key-Value Associative Lexicon Memory (d_ff = n_dak + n_en)
    l0_w1_r: list[int] = []
    l0_w1_c: list[int] = []
    l0_w1_v: list[float] = []
    l0_b1 = np.zeros(n_units, dtype=np.float64)

    l0_w2_r: list[int] = []
    l0_w2_c: list[int] = []
    l0_w2_v: list[float] = []

    weights_modified = 0
    surgery_desc = "Full Riggs 1890 Lexicon Graph (15,057 Dakota + 6,211 English + 3,335 derived_from edges)"

    # 1. Dakota headword neurons u = 0 .. n_dak - 1 (entry_id = u + 1)
    for u, w in enumerate(dak_keys):
        eid = u + 1
        L = len(w)
        k_pos = L + (1 if L < MAX_LEN else 0)
        for p, ch in enumerate(w):
            l0_w1_r.append(OFF_CUR_WORD + p * V_CH + CHAR_TO_ID[ch])
            l0_w1_c.append(u)
            l0_w1_v.append(1.0)
        if L < MAX_LEN:
            l0_w1_r.append(OFF_CUR_WORD + L * V_CH + 0)  # exact-length PAD guard
            l0_w1_c.append(u)
            l0_w1_v.append(1.0)
        l0_w1_r.append(CH_M_DAK)
        l0_w1_c.append(u)
        l0_w1_v.append(1.0)
        l0_w1_r.append(CH_HAS_ID)
        l0_w1_c.append(u)
        l0_w1_v.append(-1.0)

        if surgery == "holdout_mask" and w in heldout_set:
            l0_b1[u] = -1000.0
            weights_modified += 1
        else:
            l0_b1[u] = -float(k_pos)

        # W2 output: factored ID_HI, ID_LO, HAS_ID
        hi = eid // ID_BASE
        lo = eid % ID_BASE
        l0_w2_r.extend((u, u, u))
        l0_w2_c.extend((OFF_ID_HI + hi, OFF_ID_LO + lo, CH_HAS_ID))
        l0_w2_v.extend((1.0, 1.0, 1.0))

        # Optional acyclic `derived_from` graph edge -> NEXT_WORD + HAS_PARENT
        pw = parent_edge.get(w)
        if pw is not None:
            sever_this = (
                surgery == "sever_etymology"
                or (surgery == "sever_single_edge_ahda" and w == "ahda")
            )
            pL = len(pw)
            for p, ch in enumerate(pw):
                l0_w2_r.append(u)
                l0_w2_c.append(OFF_NEXT_WORD + p * V_CH + CHAR_TO_ID[ch])
                l0_w2_v.append(1.0)
            if pL < MAX_LEN:
                l0_w2_r.append(u)
                l0_w2_c.append(OFF_NEXT_WORD + pL * V_CH + 0)
                l0_w2_v.append(1.0)
            if sever_this:
                # Surgical 1-weight ablation per edge: zero only HAS_PARENT in W2[u, :]!
                weights_modified += 1
            else:
                l0_w2_r.append(u)
                l0_w2_c.append(CH_HAS_PARENT)
                l0_w2_v.append(1.0)

    # 2. English headword neurons u = n_dak .. n_dak + n_en - 1 (entry_id = u + 1)
    for i, ew in enumerate(en_keys):
        u = n_dak + i
        eid = u + 1
        L = len(ew)
        k_pos = L + (1 if L < MAX_LEN else 0)
        for p, ch in enumerate(ew):
            l0_w1_r.append(OFF_CUR_WORD + p * V_CH + CHAR_TO_ID[ch])
            l0_w1_c.append(u)
            l0_w1_v.append(1.0)
        if L < MAX_LEN:
            l0_w1_r.append(OFF_CUR_WORD + L * V_CH + 0)
            l0_w1_c.append(u)
            l0_w1_v.append(1.0)
        l0_w1_r.append(CH_M_EN)
        l0_w1_c.append(u)
        l0_w1_v.append(1.0)
        l0_w1_r.append(CH_HAS_ID)
        l0_w1_c.append(u)
        l0_w1_v.append(-1.0)

        if surgery == "disable_english_half":
            l0_b1[u] = -1000.0
            weights_modified += 1
        else:
            l0_b1[u] = -float(k_pos)

        hi = eid // ID_BASE
        lo = eid % ID_BASE
        l0_w2_r.extend((u, u, u))
        l0_w2_c.extend((OFF_ID_HI + hi, OFF_ID_LO + lo, CH_HAS_ID))
        l0_w2_v.extend((1.0, 1.0, 1.0))

    if surgery == "sever_single_edge_ahda":
        surgery_desc = "Sever single etymology edge ahda->hda (1w); 5-hop wićoćaŋtahde halts at ahda"
    elif surgery == "sever_etymology":
        surgery_desc = f"Sever all {weights_modified} derived_from graph edges; direct lookup stays 100%"
    elif surgery == "holdout_mask":
        surgery_desc = f"Mask all {weights_modified} held-out Riggs families in b1 (zero-leakage split test)"
    elif surgery == "disable_english_half":
        surgery_desc = f"Disable English-Dakota half ({weights_modified}w); Dakota half & graph stay 100%"
    elif surgery != "baseline":
        raise ValueError(f"Unknown lexicon surgery: {surgery!r}")

    # Layer 1: Looped Graph-Step Transition MLP (2,063 neurons)
    # Fires ONLY when HAS_PARENT == 1 AND (M_WALK + M_ONEHOP - STEP_DONE) == 1.
    l1_w1_r: list[int] = []
    l1_w1_c: list[int] = []
    l1_w1_v: list[float] = []
    l1_b1_list: list[float] = []
    l1_w2_r: list[int] = []
    l1_w2_c: list[int] = []
    l1_w2_v: list[float] = []

    def add_l1_gated_clear_or_move(in_ch: int, writes: list[tuple[int, float]]) -> None:
        uid = len(l1_b1_list)
        l1_w1_r.extend((in_ch, CH_HAS_PARENT, CH_M_WALK, CH_M_ONEHOP, CH_STEP_DONE))
        l1_w1_c.extend((uid, uid, uid, uid, uid))
        l1_w1_v.extend((1.0, 1.0, 1.0, 1.0, -1.0))
        l1_b1_list.append(-2.0)
        for dst_ch, wv in writes:
            l1_w2_r.append(uid)
            l1_w2_c.append(dst_ch)
            l1_w2_v.append(wv)

    # Clear CUR_WORD[0..879]
    for i in range(WORD_DIM):
        add_l1_gated_clear_or_move(OFF_CUR_WORD + i, [(OFF_CUR_WORD + i, -1.0)])
    # Move NEXT_WORD[0..879] -> CUR_WORD[0..879] and clear NEXT_WORD
    for i in range(WORD_DIM):
        add_l1_gated_clear_or_move(
            OFF_NEXT_WORD + i,
            [(OFF_CUR_WORD + i, 1.0), (OFF_NEXT_WORD + i, -1.0)],
        )
    # Clear ID_HI[0..149] and ID_LO[0..149]
    for i in range(2 * ID_BASE):
        add_l1_gated_clear_or_move(OFF_ID_HI + i, [(OFF_ID_HI + i, -1.0)])
    # Clear HAS_ID
    add_l1_gated_clear_or_move(CH_HAS_ID, [(CH_HAS_ID, -1.0)])

    # Clear HAS_PARENT when HAS_PARENT==1 and ACTIVE_STEP==1
    uid_hp = len(l1_b1_list)
    l1_w1_r.extend((CH_HAS_PARENT, CH_M_WALK, CH_M_ONEHOP, CH_STEP_DONE))
    l1_w1_c.extend((uid_hp, uid_hp, uid_hp, uid_hp))
    l1_w1_v.extend((1.0, 1.0, 1.0, -1.0))
    l1_b1_list.append(-1.0)
    l1_w2_r.append(uid_hp)
    l1_w2_c.append(CH_HAS_PARENT)
    l1_w2_v.append(-1.0)

    # Set STEP_DONE = 1 when HAS_PARENT==1 and M_ONEHOP==1 and STEP_DONE==0
    uid_sd = len(l1_b1_list)
    l1_w1_r.extend((CH_HAS_PARENT, CH_M_ONEHOP, CH_STEP_DONE))
    l1_w1_c.extend((uid_sd, uid_sd, uid_sd))
    l1_w1_v.extend((1.0, 1.0, -1.0))
    l1_b1_list.append(-1.0)
    l1_w2_r.append(uid_sd)
    l1_w2_c.append(CH_STEP_DONE)
    l1_w2_v.append(1.0)

    l1_d_ff = len(l1_b1_list)
    l1_b1 = np.asarray(l1_b1_list, dtype=np.float64)

    # Readout W_out: factored (ID_HI + ID_LO) -> exact integer entry_id in [0 .. vocab_out - 1]
    wout_r: list[int] = []
    wout_c: list[int] = []
    wout_v: list[float] = []
    for eid in range(1, vocab_out):
        wout_r.append(OFF_ID_HI + eid // ID_BASE)
        wout_c.append(eid)
        wout_v.append(1.0)
        wout_r.append(OFF_ID_LO + eid % ID_BASE)
        wout_c.append(eid)
        wout_v.append(1.0)
    b_out = np.zeros(vocab_out, dtype=np.float64)
    b_out[0] = 0.5  # NOT_FOUND wins iff no entry fired (all entry logits <= 0.0 vs 2.0 on match)

    empty_attn_q = _coo((D_MODEL, 0), [], [], [])
    empty_attn_o = _coo((0, D_MODEL), [], [], [])
    zero_b2 = np.zeros(D_MODEL, dtype=np.float64)

    model: dict[str, Any] = {
        "name": "dakota_lexicon",
        "family": "dakota_wsp",
        "d_model": D_MODEL,
        "fields": [f"c{p}" for p in range(MAX_LEN)] + ["mode"],
        "embs": embs,
        "position_field": 0,
        "vocab_out": vocab_out,
        "readout_mode": 1,  # last token (single-token query -> 1 readout row)
        "mask_mode": 0,
        "max_tokens": 1,
        "max_new": 1,
        "end_id": -1,
        "out_tok_template": [],
        "out_tok_slot": 0,
        "loop_const": 8,  # covers max 5-hop chain + settling loop with bit-exact early stop
        "loop_lin": 0,
        "loop_div": 1,
        "loop_log2": 0,
        "loop_n_mode": 0,
        "flags": 0,
        "W_out": _coo((D_MODEL, vocab_out), wout_r, wout_c, wout_v),
        "b_out": b_out,
        "layers": [
            {
                "heads": [],
                "sk": 0,
                "sv": 0,
                "d_ff": n_units,
                "Wq": empty_attn_q,
                "Wk": empty_attn_q,
                "Wv": empty_attn_q,
                "Wo": empty_attn_o,
                "W1": _coo((D_MODEL, n_units), l0_w1_r, l0_w1_c, l0_w1_v),
                "b1": l0_b1,
                "W2": _coo((n_units, D_MODEL), l0_w2_r, l0_w2_c, l0_w2_v),
                "b2": zero_b2,
            },
            {
                "heads": [],
                "sk": 0,
                "sv": 0,
                "d_ff": l1_d_ff,
                "Wq": empty_attn_q,
                "Wk": empty_attn_q,
                "Wv": empty_attn_q,
                "Wo": empty_attn_o,
                "W1": _coo((D_MODEL, l1_d_ff), l1_w1_r, l1_w1_c, l1_w1_v),
                "b1": l1_b1,
                "W2": _coo((l1_d_ff, D_MODEL), l1_w2_r, l1_w2_c, l1_w2_v),
                "b2": zero_b2,
            },
        ],
        "io": {
            "alphabet": UNIFIED_CHARS,
            "max_len": MAX_LEN,
            "modes": {
                "0": "dakota_lookup",
                "1": "english_lookup",
                "2": "dakota_root_1hop",
                "3": "dakota_root_walk",
            },
            "graph_stats": graph["stats"],
        },
        "alphabet": list(UNIFIED_CHARS),
    }

    surgery_meta = {
        "edit": surgery,
        "weights_modified": weights_modified,
        "description": surgery_desc,
    }
    return model, surgery_meta


def _format_dakota_card_text(rec: dict[str, Any]) -> str:
    lines = [f"DAKOTA [{rec['id']}] {rec['key']}"]
    for e in rec["entries"]:
        hdr = e["headword"] or rec["key"]
        if e["pos"]:
            hdr += f"  ({e['pos']})"
        if e["page"]:
            hdr += f"  [p.{e['page']}]"
        lines.append(f"  {hdr}")
        if e["gloss"]:
            lines.append(f"    gloss:   {e['gloss']}")
        if e["inflected_forms"]:
            lines.append(f"    forms:   {', '.join(e['inflected_forms'])}")
        if e["derived_from"]:
            lines.append(f"    derived: {', '.join(e['derived_from'])}")
    if rec.get("parent_key"):
        lines.append(
            f"  graph: parent={rec['parent_key']} (id={rec['parent_id']}), "
            f"depth={rec['root_depth']}, root={rec['root_key']}"
        )
    return "\n".join(lines) + "\n"


def _format_english_card_text(rec: dict[str, Any]) -> str:
    lines = [f"ENGLISH [{rec['id']}] {rec['key']}"]
    for s in rec["senses"]:
        pg = f"  [p.{s['page']}]" if s.get("page") else ""
        lines.append(f"  ({s['pos']}) -> {', '.join(s['dakota_forms'])}{pg}")
    return "\n".join(lines) + "\n"


def pack_riggs_payload(graph: dict[str, Any], out_path: Path) -> dict[str, Any]:
    """Pack compact 64B-aligned binary card table (`RIGGSP1`) for standalone ARM64 binary & server.

    Layout:
      Header (64 B):
        0x00: magic "RIGGSP1\\0" (8 B)
        0x08: u32 version (1)
        0x0C: u32 n_records (1 + n_dakota + n_english)
        0x10: u32 n_dakota (15,057)
        0x14: u32 n_english (6,211)
        0x18: u64 table_off (64)
        0x20: u64 total_size (4096-byte aligned)
        0x28: 24 B reserved (0)
      Record Table (n_records * 48 B starting at 64):
        +0x00: u64 json_off
        +0x08: u64 text_off
        +0x10: u64 key_off      (NUL-terminated UTF-8 plain key for neural hop chaining)
        +0x18: u32 json_len
        +0x1C: u32 text_len
        +0x20: u32 key_len
        +0x24: u32 parent_id
        +0x28: u32 flags        (bit 0 = is_english)
        +0x2C: u32 reserved (0)
      UTF-8 Data Section (immediately after table, 64B aligned, file padded to 4096B).
    """
    dak_recs = graph["dak_records"]
    en_recs = graph["en_records"]
    n_dak = len(dak_recs)
    n_en = len(en_recs)
    n_records = 1 + n_dak + n_en

    header_size = 64
    table_size = n_records * 48
    data_start = pk.align_up(header_size + table_size, 64)

    table = bytearray(table_size)
    blob = bytearray()

    def write_rec(
        rid: int,
        key_str: str,
        json_obj: dict[str, Any],
        text_str: str,
        parent_id: int,
        flags: int,
    ) -> None:
        jb = json.dumps(json_obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        tb = text_str.encode("utf-8")
        kb = key_str.encode("utf-8")
        j_off = data_start + len(blob)
        blob.extend(jb)
        t_off = data_start + len(blob)
        blob.extend(tb)
        k_off = data_start + len(blob)
        blob.extend(kb)
        blob.append(0)  # NUL terminator for C/ARM64 assembly string routines
        struct.pack_into(
            "<QQQIIIIII",
            table,
            rid * 48,
            j_off,
            t_off,
            k_off,
            len(jb),
            len(tb),
            len(kb),
            parent_id,
            flags,
            0,
        )

    # Record 0: NOT_FOUND
    write_rec(0, "", {"id": 0, "found": False, "kind": "not_found"}, "NOT FOUND\n", 0, 0)

    # Records 1 .. n_dak: Dakota headwords
    for rec in dak_recs:
        write_rec(rec["id"], rec["key"], rec, _format_dakota_card_text(rec), int(rec["parent_id"]), 0)

    # Records n_dak + 1 .. n_dak + n_en: English headwords
    for rec in en_recs:
        write_rec(rec["id"], rec["key"], rec, _format_english_card_text(rec), 0, 1)

    total_size = pk.align_up(data_start + len(blob), pk.PAGE_SIZE)
    hdr = struct.pack(
        "<8sIIIIQQ24s",
        PAYLOAD_MAGIC,
        PAYLOAD_VERSION,
        n_records,
        n_dak,
        n_en,
        header_size,
        total_size,
        b"\x00" * 24,
    )
    assert len(hdr) == 64

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        f.write(hdr)
        f.write(table)
        f.write(b"\x00" * (data_start - header_size - table_size))
        f.write(blob)
        f.write(b"\x00" * (total_size - data_start - len(blob)))

    return {
        "out_path": str(out_path),
        "file_size": total_size,
        "n_records": n_records,
        "n_dakota": n_dak,
        "n_english": n_en,
        "sha256": hashlib.sha256(out_path.read_bytes()).hexdigest(),
    }


def read_payload_record(payload_bytes: bytes, rid: int) -> tuple[dict[str, Any], str]:
    """Read (json_obj, text_card) for record `rid` from a `RIGGSP1` payload buffer."""
    magic, ver, n_rec, _, _, tbl_off, _ = struct.unpack_from("<8sIIIIQQ", payload_bytes, 0)
    if magic != PAYLOAD_MAGIC or ver != PAYLOAD_VERSION:
        raise ValueError("Invalid RIGGSP1 payload header")
    if rid < 0 or rid >= n_rec:
        rid = 0
    j_off, t_off, _, j_len, t_len, _, _, _, _ = struct.unpack_from(
        "<QQQIIIIII", payload_bytes, tbl_off + rid * 48
    )
    j_obj = json.loads(payload_bytes[j_off : j_off + j_len].decode("utf-8"))
    t_str = payload_bytes[t_off : t_off + t_len].decode("utf-8")
    return j_obj, t_str


def run_lexicon_python_ref(
    model: dict[str, Any],
    word: str,
    mode: int,
    max_loops: int | None = None,
) -> dict[str, Any]:
    """Exact sparse FP64 Python reference execution of `dakota_lexicon.wsp` (mirrors wsp-pi5)."""
    fields = encode_word_fields(word, mode)
    h = np.zeros(D_MODEL, dtype=np.float64)
    for f_idx, tid in enumerate(fields):
        e = model["embs"][f_idx]
        r, c, v = e["rows"], e["cols"], e["vals"]
        mask = r == tid
        if np.any(mask):
            h[c[mask]] += v[mask]

    # Pre-index layers by CSC(W1) and CSR(W2)
    layers_compiled = []
    for L in model["layers"]:
        d_ff = int(L["d_ff"])
        w1 = L["W1"]
        w2 = L["W2"]
        b1 = L["b1"]
        # Sort W1 by col, W2 by row
        o1 = np.lexsort((w1["rows"], w1["cols"]))
        w1_r, w1_c, w1_v = w1["rows"][o1], w1["cols"][o1], w1["vals"][o1]
        p1 = np.zeros(d_ff + 1, dtype=np.int64)
        p1[1:] = np.cumsum(np.bincount(w1_c, minlength=d_ff))

        o2 = np.lexsort((w2["cols"], w2["rows"]))
        w2_r, w2_c, w2_v = w2["rows"][o2], w2["cols"][o2], w2["vals"][o2]
        p2 = np.zeros(d_ff + 1, dtype=np.int64)
        p2[1:] = np.cumsum(np.bincount(w2_r, minlength=d_ff))
        layers_compiled.append((d_ff, p1, w1_r, w1_v, b1, p2, w2_c, w2_v))

    R = int(model["loop_const"]) if max_loops is None else int(max_loops)
    loops_executed = 0
    early_stopped = False
    for _ in range(R):
        prev = h.copy()
        for d_ff, p1, w1_r, w1_v, b1, p2, w2_c, w2_v in layers_compiled:
            # Vectorized dot(h, W1[:, u]) + b1[u] via add.reduceat-free scatter
            acc = b1.copy()
            # Fast sparse sum:
            nz_cols = np.repeat(np.arange(d_ff, dtype=np.int64), np.diff(p1))
            np.add.at(acc, nz_cols, h[w1_r] * w1_v)
            active = np.flatnonzero(acc > 0.0)
            h_next = h.copy()
            for u in active:
                a, b = int(p2[u]), int(p2[u + 1])
                if a < b:
                    h_next[w2_c[a:b]] += acc[u] * w2_v[a:b]
            h = h_next
        loops_executed += 1
        if np.array_equal(h, prev):
            early_stopped = True
            break

    # Readout
    wout = model["W_out"]
    logits = model["b_out"].copy()
    np.add.at(logits, wout["cols"], h[wout["rows"]] * wout["vals"])
    pred_id = int(np.argmax(logits))
    return {
        "entry_id": pred_id,
        "loops_executed": loops_executed,
        "early_stopped": early_stopped,
        "top_logit": float(logits[pred_id]),
    }


def build_all_lexicon_artifacts(
    out_dir: Path,
    data_dir: Path | None = None,
    surgeries: tuple[str, ...] = (
        "baseline",
        "sever_single_edge_ahda",
        "sever_etymology",
        "holdout_mask",
        "disable_english_half",
    ),
    verify_stores: bool = True,
) -> dict[str, Any]:
    """Compile baseline + all surgery `.wsp` files + `riggs_payload.bin` into `out_dir`."""
    d_dir = find_dakota_data_dir(data_dir)
    graph = load_riggs_graph(d_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    payload_info = pack_riggs_payload(graph, out_dir / "riggs_payload.bin")
    stores: dict[str, Any] = {}
    for sname in surgeries:
        model, s_meta = compile_lexicon_model(graph, surgery=sname)
        fname = "dakota_lexicon.wsp" if sname == "baseline" else f"dakota_lexicon_{sname}.wsp"
        wsp_path = out_dir / fname
        info = pk.pack_model_to_wsp(
            model,
            wsp_path,
            source_meta={"compiler": "dakota/compile_lexicon.py", "source": "Riggs 1890"},
            surgery_meta=s_meta if sname != "baseline" else None,
        )
        if verify_stores:
            vf.verify_wsp(wsp_path)
        info["surgery"] = s_meta
        stores[sname] = info

    return {
        "data_dir": str(d_dir),
        "graph_stats": graph["stats"],
        "payload": payload_info,
        "stores": stores,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", type=Path, default=None, help="Path to Dakota1890/data/lexgym_tasks")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "build" / "stores")
    ap.add_argument(
        "--surgeries",
        nargs="+",
        default=[
            "baseline",
            "sever_single_edge_ahda",
            "sever_etymology",
            "holdout_mask",
            "disable_english_half",
        ],
    )
    ap.add_argument("--no-verify", action="store_true")
    ap.add_argument("--self-test", action="store_true", help="Run Python reference smoke tests")
    args = ap.parse_args()

    res = build_all_lexicon_artifacts(
        args.out_dir,
        data_dir=args.data_dir,
        surgeries=tuple(args.surgeries),
        verify_stores=not args.no_verify,
    )
    print(json.dumps(res, indent=2))

    if args.self_test:
        d_dir = find_dakota_data_dir(args.data_dir)
        graph = load_riggs_graph(d_dir)
        payload_bytes = (args.out_dir / "riggs_payload.bin").read_bytes()
        base_model, _ = compile_lexicon_model(graph, "baseline")
        ahda_model, _ = compile_lexicon_model(graph, "sever_single_edge_ahda")

        tests = [
            ("ahdata", MODE_DAK_LOOKUP, "ahdata", None),
            ("artillery", MODE_EN_LOOKUP, "artillery", None),
            ("water", MODE_EN_LOOKUP, "water", None),
            ("agugu", MODE_DAK_ROOT_1HOP, "agu", None),
            ("wićoćaŋtahde", MODE_DAK_ROOT_WALK, "ya", None),
            ("kahdica", MODE_DAK_ROOT_WALK, "hi", None),
            ("zzzznotaword", MODE_DAK_LOOKUP, None, None),
        ]
        print("\n=== Python Reference Smoke Tests (baseline) ===")
        for word, mode, exp_key, ml in tests:
            out = run_lexicon_python_ref(base_model, word, mode, max_loops=ml)
            rec, _ = read_payload_record(payload_bytes, out["entry_id"])
            got_key = rec.get("key")
            ok = got_key == exp_key
            print(f"  mode={mode} query={word!r:15s} -> id={out['entry_id']:5d} key={got_key!r:15s} loops={out['loops_executed']} early={out['early_stopped']} ok={ok}")
            assert ok, f"Failed {word}: expected {exp_key!r}, got {got_key!r}"

        # Verify 1-weight surgery: wićoćaŋtahde stops at ahda, while kahdica still reaches hi!
        print("\n=== 1-Weight Surgery Smoke Test (sever_single_edge_ahda) ===")
        out_cut = run_lexicon_python_ref(ahda_model, "wićoćaŋtahde", MODE_DAK_ROOT_WALK)
        rec_cut, _ = read_payload_record(payload_bytes, out_cut["entry_id"])
        out_sib = run_lexicon_python_ref(ahda_model, "kahdica", MODE_DAK_ROOT_WALK)
        rec_sib, _ = read_payload_record(payload_bytes, out_sib["entry_id"])
        print(f"  wićoćaŋtahde -> {rec_cut['key']!r} (loops={out_cut['loops_executed']}, expected 'ahda')")
        print(f"  kahdica      -> {rec_sib['key']!r} (loops={out_sib['loops_executed']}, expected 'hi')")
        assert rec_cut["key"] == "ahda"
        assert rec_sib["key"] == "hi"
        print("ALL SELF-TESTS PASSED!")


if __name__ == "__main__":
    main()
