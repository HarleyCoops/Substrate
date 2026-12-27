#!/usr/bin/env python3
"""Analytical Weight-Space Program: Riggs (1890) Dakota Orthography & Dialect Transducer.

Compiles `Dakota1890/lexgym/orthography.py` directly into a 1-layer sparse FP64
transformer (`SUBWSP1` v1) that runs natively on the unchanged 42 KiB zero-libc
ARM64 binary `build/wsp-pi5` with ZERO training.

Capabilities:
  - Baseline (0w edited): Canonical Riggs (1890) normalization (`canon`),
    collapsing all 22 VLM variant glyphs + 7 accent marks + uppercase -> lowercase
    onto the 27-letter Riggs alphabet and flagging suspect characters.
  - Surgery 1 (`riggs_to_slo`, 10 weights): Riggs 1890 -> Modern Standard Orthography
    (ć->č, ś->š, ź->ž, ḣ->ȟ, ġ->ǧ).
  - Surgery 2 (`loose_ng`, 2 weights): Strict n/ŋ -> Loose ŋ->n diagnostic mode.
  - Surgery 3 (`dakota_to_lakota`, 16 weights): Santee/Yankton Dakota -> Teton Lakota
    sound correspondences using exact +/-1 neighbor attention heads (hd->gl, md->mn,
    bd->bl, d->l) plus Modern Lakota SLO diacritics.
"""

from __future__ import annotations

import copy
import math
import sys
import unicodedata
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
STORE_DIR = ROOT / "store"
if str(STORE_DIR) not in sys.path:
    sys.path.insert(0, str(STORE_DIR))

import pack as pk  # noqa: E402
import verify as vf  # noqa: E402

# 28 canonical Riggs (1890) Dakota letters (matches Dakota1890/lexgym/orthography.py)
RIGGS_LETTERS = list("abcdeghikmnopstuwyzćġḣŋśźṭḳṗ")
assert len(RIGGS_LETTERS) == 28

VARIANT_MAP = {
    "š": "ś", "ṡ": "ś", "ș": "ś",
    "ž": "ź", "ż": "ź",
    "η": "ŋ", "ƞ": "ŋ", "ṅ": "ŋ", "ń": "ŋ", "ņ": "ŋ",
    "ǧ": "ġ", "ğ": "ġ", "ǵ": "ġ",
    "ȟ": "ḣ", "ħ": "ḣ",
    "č": "ć", "ċ": "ć", "é": "ć",
    "ţ": "ṭ", "ț": "ṭ", "ṫ": "ṭ",
    "ķ": "ḳ",
}
ACCENT_MARKS = list("'’ʹ´ˊ`′")

# Input vocabulary:
#  0..26 : 27 Riggs letters
# 27..48 : 22 VLM variant glyphs
# 49..55 : 7 accent marks
# 56     : '-'
# 57     : ' '
# 58     : <SUSPECT>
# 59     : <BOS>
# 60     : <EOS>
VARIANT_KEYS = list(VARIANT_MAP.keys())
IN_VOCAB = RIGGS_LETTERS + VARIANT_KEYS + ACCENT_MARKS + ["-", " ", "<SUSPECT>", "<BOS>", "<EOS>"]
IN_TO_ID = {ch: i for i, ch in enumerate(IN_VOCAB)}
ID_HYPHEN = IN_TO_ID["-"]
ID_SPACE = IN_TO_ID[" "]
ID_SUSPECT = IN_TO_ID["<SUSPECT>"]
ID_BOS = IN_TO_ID["<BOS>"]
ID_EOS = IN_TO_ID["<EOS>"]

# Output vocabulary (38 classes):
#  0..26 : 27 Riggs letters
# 27     : "'"
# 28     : '-'
# 29     : ' '
# 30     : <SUSPECT>
# 31..35 : SLO diacritics č, š, ž, ȟ, ǧ
# 36     : 'l' (Lakota correspondence)
# 37     : '' (sentinel <BOS>/<EOS>)
OUT_VOCAB = RIGGS_LETTERS + ["'", "-", " ", "?", "č", "š", "ž", "ȟ", "ǧ", "l", ""]
OUT_TO_ID = {ch: i for i, ch in enumerate(OUT_VOCAB)}
MAX_TOKENS = 128


def tokenize_ortho(text: str) -> list[list[int]]:
    t = unicodedata.normalize("NFC", text or "").lower()
    # Collapse whitespace runs to single space like orthography.canon()
    t = " ".join(t.split())
    toks = [[ID_BOS]]
    for ch in t[: MAX_TOKENS - 2]:
        toks.append([IN_TO_ID.get(ch, ID_SUSPECT)])
    toks.append([ID_EOS])
    return toks


def decode_ortho(out_ids: list[int]) -> str:
    # Strip <BOS> (first) and <EOS> (last)
    inner = out_ids[1:-1] if len(out_ids) >= 2 else out_ids
    return "".join(OUT_VOCAB[i] for i in inner)


def build_dakota_ortho_model() -> tuple[dict[str, Any], dict[str, Any]]:
    """Analytically construct all FP64 sparse weights for dakota_ortho."""
    # Residual layout (d_model = 47):
    #  0..31 : canonical Riggs one-hot (0..27 letters, 28=' , 29='-', 30=' ', 31=<SUSPECT>)
    # 32     : is_sentinel (<BOS> or <EOS>)
    # 33..34 : pos unit circle [cos(p*th), sin(p*th)]
    # 35..38 : left-neighbor flags (prev_is_h, prev_is_b, prev_is_m, prev_is_d)
    # 39..42 : right-neighbor flags (next_is_h, next_is_b, next_is_m, next_is_d)
    # 43     : digraph flag: is_h_before_d (c[i]=='h' and c[i+1]=='d')
    # 44     : digraph flag: is_d_after_m  (c[i-1]=='m' and c[i]=='d')
    # 45     : digraph flag: is_d_not_after_m (c[i]=='d' and c[i-1]!='m')
    # 46     : reserved zero
    d_model = 47
    n_in = len(IN_VOCAB)
    n_out = len(OUT_VOCAB)

    emb_tok = np.zeros((n_in, d_model), dtype=np.float64)
    for i, ch in enumerate(RIGGS_LETTERS):
        emb_tok[i, i] = 1.0
    for k, v in VARIANT_MAP.items():
        emb_tok[IN_TO_ID[k], RIGGS_LETTERS.index(v)] = 1.0
    for acc in ACCENT_MARKS:
        emb_tok[IN_TO_ID[acc], 28] = 1.0
    emb_tok[ID_HYPHEN, 29] = 1.0
    emb_tok[ID_SPACE, 30] = 1.0
    emb_tok[ID_SUSPECT, 31] = 1.0
    emb_tok[ID_BOS, 32] = 1.0
    emb_tok[ID_EOS, 32] = 1.0

    # Exact unit-circle positional embedding
    emb_pos = np.zeros((MAX_TOKENS, d_model), dtype=np.float64)
    theta = 2.0 * math.pi / float(MAX_TOKENS)
    for p in range(MAX_TOKENS):
        emb_pos[p, 33] = math.cos(p * theta)
        emb_pos[p, 34] = math.sin(p * theta)

    # Layer 0: 2 exact relative-shift heads (delta = -1 and delta = +1), dk=2, dv=4
    M = 80000.0
    Wq = np.zeros((d_model, 4), dtype=np.float64)
    Wk = np.zeros((d_model, 4), dtype=np.float64)
    Wv = np.zeros((d_model, 8), dtype=np.float64)
    Wo = np.zeros((8, d_model), dtype=np.float64)

    for h_idx, delta in enumerate((-1, +1)):
        c = math.cos(delta * theta) * M
        s = math.sin(delta * theta) * M
        q0 = 2 * h_idx
        Wq[33, q0] = c
        Wq[34, q0] = -s
        Wq[33, q0 + 1] = s
        Wq[34, q0 + 1] = c
        Wk[33, q0] = 1.0
        Wk[34, q0 + 1] = 1.0

    idx_h = RIGGS_LETTERS.index("h")
    idx_b = RIGGS_LETTERS.index("b")
    idx_m = RIGGS_LETTERS.index("m")
    idx_d = RIGGS_LETTERS.index("d")
    for h_idx, dst_off in enumerate((35, 39)):
        v0 = 4 * h_idx
        Wv[idx_h, v0 + 0] = 1.0
        Wv[idx_b, v0 + 1] = 1.0
        Wv[idx_m, v0 + 2] = 1.0
        Wv[idx_d, v0 + 3] = 1.0
        for j in range(4):
            Wo[v0 + j, dst_off + j] = 1.0

    # Layer 0 MLP (d_ff = 3): exact digraph detectors
    d_ff = 3
    W1 = np.zeros((d_model, d_ff), dtype=np.float64)
    b1 = np.zeros(d_ff, dtype=np.float64)
    W2 = np.zeros((d_ff, d_model), dtype=np.float64)
    b2 = np.zeros(d_model, dtype=np.float64)

    # Unit 0: is_h_before_d = 2 * ReLU(is_h + next_is_d - 1.5)
    W1[idx_h, 0] = 1.0
    W1[42, 0] = 1.0  # next_is_d
    b1[0] = -1.5
    W2[0, 43] = 2.0

    # Unit 1: is_d_after_m = 2 * ReLU(is_d + prev_is_m - 1.5)
    W1[idx_d, 1] = 1.0
    W1[37, 1] = 1.0  # prev_is_m
    b1[1] = -1.5
    W2[1, 44] = 2.0

    # Unit 2: is_d_not_after_m = 2 * ReLU(is_d - prev_is_m - 0.5)
    W1[idx_d, 2] = 1.0
    W1[37, 2] = -1.0  # prev_is_m
    b1[2] = -0.5
    W2[2, 45] = 2.0

    # Readout: identity on canonical Riggs dims 0..31 + sentinel 32 -> 38
    W_out = np.zeros((d_model, n_out), dtype=np.float64)
    b_out = np.zeros(n_out, dtype=np.float64)
    for i in range(32):
        W_out[i, i] = 1.0
    W_out[32, OUT_TO_ID[""]] = 1.0

    model = {
        "name": "dakota_ortho",
        "source_family": "dakota_wsp",
        "d_model": d_model,
        "n_layers": 1,
        "n_fields": 2,
        "n_in_fields": 1,
        "position_field": 1,
        "vocab_out": n_out,
        "readout_mode": 0,  # all tokens
        "mask_mode": 0,     # bidirectional
        "max_tokens": MAX_TOKENS,
        "max_new": 1,
        "end_id": -1,
        "out_tok_n_fields": 0,
        "out_tok_slot": 0,
        "out_tok_template": [],
        "loop_const": 1,
        "loop_lin": 0,
        "loop_div": 1,
        "loop_log2": 0,
        "loop_n_mode": 0,
        "flags": 0,
        "fields": ["char", "pos"],
        "embs": [emb_tok, emb_pos],
        "W_out": W_out,
        "b_out": b_out,
        "layers": [
            {
                "heads": [
                    {"dk": 2, "dv": 4, "is_causal": 0},
                    {"dk": 2, "dv": 4, "is_causal": 0},
                ],
                "Wq": Wq, "Wk": Wk, "Wv": Wv, "Wo": Wo,
                "W1": W1, "b1": b1, "W2": W2, "b2": b2,
            }
        ],
        "io": {"in_vocab": IN_VOCAB, "out_vocab": OUT_VOCAB},
        "alphabet": OUT_VOCAB,
    }
    meta = {
        "source_family": "dakota_wsp",
        "description": "Analytically compiled Riggs (1890) Dakota orthography normalizer & dialect transducer",
    }
    from __init__ import finalize_layer_metadata
    return finalize_layer_metadata(model), meta


def apply_ortho_surgery(model: dict[str, Any], edit_name: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """Apply closed-form Weight-Space Surgery directly to dakota_ortho weights (zero training)."""
    m = copy.deepcopy(model)
    W_out = m["W_out"]
    edited = 0

    if edit_name == "riggs_to_slo":
        # Swap Riggs 1890 diacritics -> Modern Lakota/Dakota Standard Orthography (10 weights)
        pairs = [("ć", "č"), ("ś", "š"), ("ź", "ž"), ("ḣ", "ȟ"), ("ġ", "ǧ")]
        for src, dst in pairs:
            si = RIGGS_LETTERS.index(src)
            di = OUT_TO_ID[dst]
            W_out[si, si] = 0.0
            W_out[si, di] = 1.0
            edited += 2
        desc = "Riggs 1890 -> Modern SLO diacritics (ć->č, ś->š, ź->ž, ḣ->ȟ, ġ->ǧ)"
    elif edit_name == "loose_ng":
        # Collapse nasal ŋ -> n (2 weights, exact lexgym/orthography.py::loose())
        si = RIGGS_LETTERS.index("ŋ")
        ni = RIGGS_LETTERS.index("n")
        W_out[si, si] = 0.0
        W_out[si, ni] = 1.0
        edited += 2
        desc = "Strict Riggs n/ŋ -> Loose ŋ->n diagnostic mode"
    elif edit_name == "dakota_to_lakota":
        # Santee/Yankton Dakota -> Teton Lakota sound shifts + SLO diacritics (16 weights):
        #  - hd -> gl (dim 42 overrides h -> g; dim 44 overrides d -> l)
        #  - md -> mn (dim 43 overrides d -> n)
        #  - bd -> bl, standalone d -> l (dim 44 overrides d -> l)
        #  - ć->č, ś->š, ź->ž, ḣ->ȟ, ġ->ǧ
        idx_h = RIGGS_LETTERS.index("h")
        idx_g = RIGGS_LETTERS.index("g")
        idx_d = RIGGS_LETTERS.index("d")
        idx_n = RIGGS_LETTERS.index("n")
        idx_l = OUT_TO_ID["l"]
        W_out[43, idx_h] = -2.0
        W_out[43, idx_g] = 2.0
        W_out[44, idx_d] = -2.0
        W_out[44, idx_n] = 2.0
        W_out[45, idx_d] = -2.0
        W_out[45, idx_l] = 2.0
        edited += 6
        for src, dst in [("ć", "č"), ("ś", "š"), ("ź", "ž"), ("ḣ", "ȟ"), ("ġ", "ǧ")]:
            si = RIGGS_LETTERS.index(src)
            di = OUT_TO_ID[dst]
            W_out[si, si] = 0.0
            W_out[si, di] = 1.0
            edited += 2
        desc = "Santee Dakota -> Teton Lakota (hd->gl, md->mn, bd->bl, d->l + SLO diacritics)"
    else:
        raise ValueError(f"Unknown dakota_ortho surgery {edit_name!r}")

    return m, {"edit": edit_name, "weights_modified": edited, "description": desc}


def pack_all_ortho(out_dir: Path) -> dict[str, dict[str, Any]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    model, meta = build_dakota_ortho_model()
    summaries: dict[str, dict[str, Any]] = {}

    p_base = out_dir / "dakota_ortho.wsp"
    summaries["baseline"] = pk.pack_model_to_wsp(model, p_base, source_meta=meta)
    vf.verify_wsp(p_base)

    for name in ("riggs_to_slo", "loose_ng", "dakota_to_lakota"):
        edited, sm = apply_ortho_surgery(model, name)
        p_ed = out_dir / f"dakota_ortho_{name}.wsp"
        summaries[name] = {**pk.pack_model_to_wsp(edited, p_ed, source_meta=meta, surgery_meta=sm), **sm}
        vf.verify_wsp(p_ed)
    return summaries


if __name__ == "__main__":
    import json
    s = pack_all_ortho(ROOT / "build" / "stores")
    print(json.dumps(s, indent=2))
