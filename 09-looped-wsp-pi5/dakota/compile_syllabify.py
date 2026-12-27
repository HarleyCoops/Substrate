#!/usr/bin/env python3
"""Analytical Weight-Space Program: Looped-Transformer Dakota Syllabifier & Stress Marker.

Compiles Dakota Maximal-Onset Phonotactics (45 onset consonant clusters, VV hiatus,
nasal codas, 3- and 4-consonant cluster splits) and Dakota Peninitial + Prefix Stress
Phonology directly into a 2-layer looped FP64 sparse transformer (`SUBWSP1` v1).

Executes natively on the UNCHANGED 42,112-byte zero-libc ARM64 binary `build/wsp-pi5`
with exact fixed-point early stopping (`wsp_memeq_u64`) and ZERO training.

Weight-Space Surgery variants (zero retraining):
  - `disable_onset_clusters` (45 weights): zeros the 45 Dakota onset-cluster ReLU
    neurons in L0.W2 to measure their exact causal contribution on unseen Riggs words.
  - `stress_initial_2w` (2 weights): shifts default primary stress from canonical
    Dakota peninitial (syllable 1) to initial (syllable 0) while leaving syllable
    boundaries 100% invariant.
"""

from __future__ import annotations

import copy
import math
import sys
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

RIGGS_LETTERS = list("abcdeghikmnopstuwyzćġḣŋśźṭḳṗ")
VOWELS = set("aeiou")
CONSONANTS = [c for c in RIGGS_LETTERS if c not in VOWELS]

# 45 Dakota onset clusters derived strictly from Dakota phonology + TRAIN split
DAKOTA_ONSETS = [
    "gm", "hb", "hd", "hm", "hn", "hp", "ht", "hć", "kc", "kp", "ks", "kt", "kć", "kś",
    "md", "mn", "nm", "ps", "pt", "pć", "pś", "sb", "sd", "sk", "sm", "sn", "sp", "st",
    "tk", "tp", "śb", "śd", "śk", "śm", "śn", "śp", "śt", "śḳ", "ḣd", "ḣm", "ḣn", "ḣp",
    "ḣt", "ṭk", "ṭp",
]

# Initial-stress (syllable 0) Dakota prefix triggers (derived strictly from TRAIN split)
ST0_PREFIXES = [
    "wo", "mi", "no", "tiŋ",
    "kići", "ići", "maza", "wiyu", "heće", "oći", "taku", "mini",
]

# Input vocab (29 tokens): 0..26 Riggs letters, 27=<BOS>, 28=<EOS>
IN_VOCAB = RIGGS_LETTERS + ["<BOS>", "<EOS>"]
IN_TO_ID = {ch: i for i, ch in enumerate(IN_VOCAB)}
ID_BOS = IN_TO_ID["<BOS>"]
ID_EOS = IN_TO_ID["<EOS>"]
MAX_TOKENS = 64

# Output classes (readout="all"):
#  0: plain character (no cut, no stress)
#  1: unstressed syllable cut after char (c-)
#  2: stressed syllable cut after char (c'-)
#  3: stressed word-final character (c')
OUT_LABELS = ["plain", "cut", "stress_cut", "stress_end"]


def tokenize_syllabify(plain_word: str) -> list[list[int]]:
    w = plain_word.strip().lower().replace("-", "").replace("'", "")
    # 2 <BOS> sentinels before word + 3 <EOS> sentinels after word guarantee
    # relative shifts i-2, i-1, i+1, i+2, i+3 stay strictly inside [0, N-1].
    toks = [[ID_BOS], [ID_BOS]]
    for ch in w[: MAX_TOKENS - 5]:
        if ch not in IN_TO_ID:
            raise ValueError(f"Unsupported character {ch!r} in Dakota word {plain_word!r}")
        toks.append([IN_TO_ID[ch]])
    toks.extend([[ID_EOS], [ID_EOS], [ID_EOS]])
    return toks


def decode_syllabify(plain_word: str, out_ids: list[int]) -> str:
    w = plain_word.strip().lower().replace("-", "").replace("'", "")
    tags = out_ids[2 : 2 + len(w)]
    out: list[str] = []
    for ch, tag in zip(w, tags):
        out.append(ch)
        if tag == 1:
            out.append("-")
        elif tag == 2:
            out.append("'-")
        elif tag == 3:
            out.append("'")
    return "".join(out)


def build_dakota_syllabify_model() -> tuple[dict[str, Any], dict[str, Any]]:
    """Analytically construct a 2-layer looped FP64 transformer for Dakota syllabification."""
    # Exact residual state layout (d_model = 132, N_ALPHA = 28):
    #   0..27  : char one-hot (28 Riggs letters)
    #   28     : is_V, 29: is_C, 30: is_char, 31..32: pos [cos, sin], 33: is_pos2
    #   34..43 : persistent registers:
    #            34: cut_local, 35: has_v_left, 36: has_v_right, 37: cut_final, 38: syl_idx,
    #            39: st0_flag, 40: is_word_end, 41: has_cut_any, 42: is_stress_cut, 43: is_stress_end
    #   44..123: Layer 0 scratch (80 dims):
    #            44..46: [i-2] V,C,ch; 47..49: [i-1] V,C,ch; 50..52: [i+1] V,C,ch;
    #            53..55: [i+2] V,C,ch; 56..58: [i+3] V,C,ch;
    #            59..86: [i+1] 28-letter one-hot; 87..114: [i+2] 28-letter one-hot;
    #            115..123: [i+3] P3_CHARS (9 slots)
    #  124..131: Layer 1 scratch (8 dims):
    #            124: prev_v_left, 125: prev_syl, 126: prev_cut, 127: prev_st0, 128: prev_has_cut,
    #            129: next_v_right, 130: next_has_cut, 131: next_is_V

    N_A = len(RIGGS_LETTERS)  # 28
    d_model = 132
    n_in = len(IN_VOCAB)
    n_out = 4

    P3_CHARS = sorted({p[3] for p in ST0_PREFIXES if len(p) >= 4})
    assert len(P3_CHARS) <= 9
    P3_TO_SLOT = {ch: 115 + k for k, ch in enumerate(P3_CHARS)}

    emb_tok = np.zeros((n_in, d_model), dtype=np.float64)
    for i, ch in enumerate(RIGGS_LETTERS):
        emb_tok[i, i] = 1.0
        emb_tok[i, 28] = 1.0 if ch in VOWELS else 0.0
        emb_tok[i, 29] = 0.0 if ch in VOWELS else 1.0
        emb_tok[i, 30] = 1.0

    emb_pos = np.zeros((MAX_TOKENS, d_model), dtype=np.float64)
    theta = 2.0 * math.pi / float(MAX_TOKENS)
    for p in range(MAX_TOKENS):
        emb_pos[p, 31] = math.cos(p * theta)
        emb_pos[p, 32] = math.sin(p * theta)
    emb_pos[2, 33] = 1.0

    M = 25000.0

    def make_shift_qk(Wq: np.ndarray, Wk: np.ndarray, q_off: int, delta: int) -> None:
        c = math.cos(delta * theta) * M
        s = math.sin(delta * theta) * M
        Wq[31, q_off] = c
        Wq[32, q_off] = -s
        Wq[31, q_off + 1] = s
        Wq[32, q_off + 1] = c
        Wk[31, q_off] = 1.0
        Wk[32, q_off + 1] = 1.0

    dv_p3 = 3 + len(P3_CHARS)
    l0_heads = [
        {"dk": 2, "dv": 3, "is_causal": 0},
        {"dk": 2, "dv": 3, "is_causal": 0},
        {"dk": 2, "dv": 3 + N_A, "is_causal": 0},
        {"dk": 2, "dv": 3 + N_A, "is_causal": 0},
        {"dk": 2, "dv": dv_p3, "is_causal": 0},
    ]
    sk0 = 10
    sv0 = sum(h["dv"] for h in l0_heads)
    Wq0 = np.zeros((d_model, sk0), dtype=np.float64)
    Wk0 = np.zeros((d_model, sk0), dtype=np.float64)
    Wv0 = np.zeros((d_model, sv0), dtype=np.float64)
    Wo0 = np.zeros((sv0, d_model), dtype=np.float64)

    for hi, delta in enumerate((-2, -1, +1, +2, +3)):
        make_shift_qk(Wq0, Wk0, 2 * hi, delta)

    v = 0
    for j in range(3): Wv0[28 + j, v + j] = 1.0; Wo0[v + j, 44 + j] = 1.0
    v += 3
    for j in range(3): Wv0[28 + j, v + j] = 1.0; Wo0[v + j, 47 + j] = 1.0
    v += 3
    for j in range(3): Wv0[28 + j, v + j] = 1.0; Wo0[v + j, 50 + j] = 1.0
    for c in range(N_A): Wv0[c, v + 3 + c] = 1.0; Wo0[v + 3 + c, 59 + c] = 1.0
    v += 3 + N_A
    for j in range(3): Wv0[28 + j, v + j] = 1.0; Wo0[v + j, 53 + j] = 1.0
    for c in range(N_A): Wv0[c, v + 3 + c] = 1.0; Wo0[v + 3 + c, 87 + c] = 1.0
    v += 3 + N_A
    for j in range(3): Wv0[28 + j, v + j] = 1.0; Wo0[v + j, 56 + j] = 1.0
    for k, ch in enumerate(P3_CHARS): Wv0[IN_TO_ID[ch], v + 3 + k] = 1.0; Wo0[v + 3 + k, 115 + k] = 1.0

    units: list[tuple[dict[int, float], float, dict[int, float], str]] = []
    # i-2: V=44,C=45; i-1: V=47,C=48; i: V=28,C=29,ch=30,oh0=0..27;
    # i+1: V=50,C=51,ch=52,oh1=59..86; i+2: V=53,C=54,oh2=87..114; i+3: V=56,p3=115..123
    units.append(({34: 1.0}, 0.0, {34: -1.0}, "reset_cut_local"))
    units.append(({40: 1.0}, 0.0, {40: -1.0}, "reset_word_end"))

    units.append(({28: 1.0, 50: 1.0}, -1.5, {34: 2.0}, "rule1_VV"))
    units.append(({28: 1.0, 51: 1.0, 53: 1.0}, -2.5, {34: 2.0}, "rule2_VCV"))
    for c1, c2 in DAKOTA_ONSETS:
        units.append(({28: 1.0, 59 + IN_TO_ID[c1]: 1.0, 87 + IN_TO_ID[c2]: 1.0, 56: 1.0}, -3.5, {34: 2.0}, f"onset_r3_{c1}{c2}"))
    units.append(({47: 1.0, 29: 1.0, 51: 1.0, 53: 1.0}, -3.5, {34: 2.0}, "rule4_VCCV_base"))
    for c1, c2 in DAKOTA_ONSETS:
        units.append(({47: 1.0, IN_TO_ID[c1]: 1.0, 59 + IN_TO_ID[c2]: 1.0, 53: 1.0}, -3.5, {34: -2.0}, f"onset_r4_{c1}{c2}"))
    for c2, c3 in DAKOTA_ONSETS:
        units.append(({47: 1.0, 29: 1.0, 59 + IN_TO_ID[c2]: 1.0, 87 + IN_TO_ID[c3]: 1.0, 56: 1.0}, -4.5, {34: 2.0}, f"onset_r5_{c2}{c3}"))
    units.append(({44: 1.0, 48: 1.0, 29: 1.0, 51: 1.0, 53: 1.0}, -4.5, {34: 2.0}, "rule6_VCCCV_base"))
    for c2, c3 in DAKOTA_ONSETS:
        units.append(({44: 1.0, 48: 1.0, IN_TO_ID[c2]: 1.0, 59 + IN_TO_ID[c3]: 1.0, 53: 1.0}, -4.5, {34: -2.0}, f"onset_r6_{c2}{c3}"))
    units.append(({44: 1.0, 48: 1.0, 29: 1.0, 51: 1.0, 54: 1.0, 56: 1.0}, -5.5, {34: 2.0}, "rule7_VCCCCV"))

    units.append(({30: 1.0, 52: -1.0}, -0.5, {40: 2.0}, "word_end"))

    for pref in ST0_PREFIXES:
        w = {33: 1.0, 39: -1.0, IN_TO_ID[pref[0]]: 1.0, 59 + IN_TO_ID[pref[1]]: 1.0}
        if len(pref) >= 3:
            w[87 + IN_TO_ID[pref[2]]] = 1.0
        if len(pref) >= 4:
            w[P3_TO_SLOT[pref[3]]] = 1.0
        units.append((w, -(len(pref) + 0.5), {39: 2.0}, f"st0_pref_{pref}"))

    for d in range(44, 124):
        units.append(({d: 1.0}, 0.0, {d: -1.0}, f"clr0_{d}"))

    d_ff0 = len(units)
    W1_0 = np.zeros((d_model, d_ff0), dtype=np.float64)
    b1_0 = np.zeros(d_ff0, dtype=np.float64)
    W2_0 = np.zeros((d_ff0, d_model), dtype=np.float64)
    b2_0 = np.zeros(d_model, dtype=np.float64)
    onset_unit_indices: list[int] = []
    for ui, (w_in, bias, w_out, tag) in enumerate(units):
        for dim, val in w_in.items(): W1_0[dim, ui] = val
        b1_0[ui] = bias
        for dim, val in w_out.items(): W2_0[ui, dim] = val
        if tag.startswith("onset_r"):
            onset_unit_indices.append(ui)

    l1_heads = [
        {"dk": 2, "dv": 5, "is_causal": 0},
        {"dk": 2, "dv": 3, "is_causal": 0},
    ]
    Wq1 = np.zeros((d_model, 4), dtype=np.float64)
    Wk1 = np.zeros((d_model, 4), dtype=np.float64)
    Wv1 = np.zeros((d_model, 8), dtype=np.float64)
    Wo1 = np.zeros((8, d_model), dtype=np.float64)
    make_shift_qk(Wq1, Wk1, 0, -1)
    make_shift_qk(Wq1, Wk1, 2, +1)

    for k, src_d in enumerate((35, 38, 37, 39, 41)):
        Wv1[src_d, k] = 1.0; Wo1[k, 124 + k] = 1.0
    for k, src_d in enumerate((36, 41, 28)):
        Wv1[src_d, 5 + k] = 1.0; Wo1[5 + k, 129 + k] = 1.0

    u1: list[tuple[dict[int, float], float, dict[int, float], str]] = []
    u1.append(({35: 1.0}, 0.0, {35: -1.0}, "clr_v_left"))
    u1.append(({28: 1.0, 124: 1.0, 30: 2.0}, -2.0, {35: 1.0}, "set_v_left_a"))
    u1.append(({28: 1.0, 124: 1.0, 30: 2.0}, -3.0, {35: -1.0}, "set_v_left_b"))

    u1.append(({36: 1.0}, 0.0, {36: -1.0}, "clr_v_right"))
    u1.append(({131: 1.0, 129: 1.0, 30: 2.0}, -2.0, {36: 1.0}, "set_v_right_a"))
    u1.append(({131: 1.0, 129: 1.0, 30: 2.0}, -3.0, {36: -1.0}, "set_v_right_b"))

    u1.append(({37: 1.0}, 0.0, {37: -1.0}, "clr_cut_final"))
    u1.append(({34: 1.0, 35: 1.0, 36: 1.0}, -2.5, {37: 2.0}, "set_cut_final"))

    u1.append(({38: 1.0}, 0.0, {38: -1.0}, "clr_syl_idx"))
    u1.append(({125: 1.0, 126: 1.0, 30: 100.0}, -100.0, {38: 1.0}, "set_syl_idx"))

    u1.append(({39: 1.0}, 0.0, {39: -1.0}, "clr_st0"))
    u1.append(({39: 1.0, 127: 1.0, 30: 2.0}, -2.0, {39: 1.0}, "set_st0_a"))
    u1.append(({39: 1.0, 127: 1.0, 30: 2.0}, -3.0, {39: -1.0}, "set_st0_b"))

    u1.append(({41: 1.0}, 0.0, {41: -1.0}, "clr_has_cut"))
    u1.append(({37: 1.0, 128: 1.0, 130: 1.0, 30: 3.0}, -3.0, {41: 1.0}, "set_has_cut_a"))
    u1.append(({37: 1.0, 128: 1.0, 130: 1.0, 30: 3.0}, -4.0, {41: -1.0}, "set_has_cut_b"))

    u1.append(({42: 1.0}, 0.0, {42: -1.0}, "clr_stress_cut"))
    u1.append(({43: 1.0}, 0.0, {43: -1.0}, "clr_stress_end"))

    u1.append(({37: 1.0, 39: 1.0, 38: -1.0}, -1.5, {42: 2.0}, "stress_cut_syl0"))
    u1.append(({38: 1.0, 37: 100.0, 39: -100.0}, -100.0, {42: 1.0}, "stress_cut_syl1_a"))
    u1.append(({38: 1.0, 37: 100.0, 39: -100.0}, -101.0, {42: -2.0}, "stress_cut_syl1_b"))
    u1.append(({38: 1.0, 37: 100.0, 39: -100.0}, -102.0, {42: 1.0}, "stress_cut_syl1_c"))

    u1.append(({40: 1.0, 41: -1.0}, -0.5, {43: 2.0}, "stress_end_mono"))
    u1.append(({38: 1.0, 40: 100.0, 41: 100.0, 39: -100.0}, -200.0, {43: 1.0}, "stress_end_syl1_a"))
    u1.append(({38: 1.0, 40: 100.0, 41: 100.0, 39: -100.0}, -201.0, {43: -2.0}, "stress_end_syl1_b"))
    u1.append(({38: 1.0, 40: 100.0, 41: 100.0, 39: -100.0}, -202.0, {43: 1.0}, "stress_end_syl1_c"))

    for d in range(124, 132):
        u1.append(({d: 1.0}, 0.0, {d: -1.0}, f"clr1_{d}"))

    d_ff1 = len(u1)
    W1_1 = np.zeros((d_model, d_ff1), dtype=np.float64)
    b1_1 = np.zeros(d_ff1, dtype=np.float64)
    W2_1 = np.zeros((d_ff1, d_model), dtype=np.float64)
    b2_1 = np.zeros(d_model, dtype=np.float64)
    tag_to_u1: dict[str, int] = {}
    for ui, (w_in, bias, w_out, tag) in enumerate(u1):
        for dim, val in w_in.items(): W1_1[dim, ui] = val
        b1_1[ui] = bias
        for dim, val in w_out.items(): W2_1[ui, dim] = val
        tag_to_u1[tag] = ui

    W_out = np.zeros((d_model, n_out), dtype=np.float64)
    b_out = np.array([0.5, 0.0, 0.0, 0.0], dtype=np.float64)
    W_out[37, 1] = 2.0
    W_out[42, 2] = 3.0
    W_out[43, 3] = 3.0

    model = {
        "name": "dakota_syllabify",
        "source_family": "dakota_wsp",
        "d_model": d_model,
        "n_layers": 2,
        "n_fields": 2,
        "n_in_fields": 1,
        "position_field": 1,
        "vocab_out": n_out,
        "readout_mode": 0,  # all tokens
        "mask_mode": 0,     # bidirectional fixed-point looped
        "max_tokens": MAX_TOKENS,
        "max_new": 1,
        "end_id": -1,
        "out_tok_n_fields": 0,
        "out_tok_slot": 0,
        "out_tok_template": [],
        "loop_const": 4,
        "loop_lin": 1,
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
                "heads": l0_heads,
                "Wq": Wq0, "Wk": Wk0, "Wv": Wv0, "Wo": Wo0,
                "W1": W1_0, "b1": b1_0, "W2": W2_0, "b2": b2_0,
            },
            {
                "heads": l1_heads,
                "Wq": Wq1, "Wk": Wk1, "Wv": Wv1, "Wo": Wo1,
                "W1": W1_1, "b1": b1_1, "W2": W2_1, "b2": b2_1,
            },
        ],
        "io": {
            "in_vocab": IN_VOCAB,
            "out_labels": OUT_LABELS,
            "onset_unit_indices": onset_unit_indices,
            "l1_tags": tag_to_u1,
        },
        "alphabet": OUT_LABELS,
    }
    meta = {
        "source_family": "dakota_wsp",
        "description": "Analytically compiled looped-transformer Dakota syllabifier & stress marker (Riggs 1890)",
    }
    from __init__ import finalize_layer_metadata
    return finalize_layer_metadata(model), meta


def apply_syllabify_surgery(model: dict[str, Any], edit_name: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """Apply closed-form Weight-Space Surgery directly to dakota_syllabify weights (zero training)."""
    m = copy.deepcopy(model)
    edited = 0
    if edit_name == "disable_onset_clusters":
        W2_0 = m["layers"][0]["W2"]
        for ui in m["io"]["onset_unit_indices"]:
            if W2_0[ui, 34] != 0.0:
                W2_0[ui, 34] = 0.0
                edited += 1
        desc = "Disable all 45 Dakota onset consonant clusters across Maximal-Onset rules (causal ablation)"
    elif edit_name == "stress_initial_2w":
        # Shift default primary stress from Dakota peninitial (syl 1) -> initial (syl 0) in 2 weights:
        # For is_char=1, sum = st0 + prev_st0 in {0, 1, 2}:
        #   ReLU(sum + 2 - 1) - ReLU(sum + 2 - 2) = (sum + 1) - sum = 1.0 ALWAYS.
        # For is_char=0: sum = 0 -> ReLU(-1) - ReLU(-2) = 0.0 ALWAYS.
        b1_1 = m["layers"][1]["b1"]
        tags = m["io"]["l1_tags"]
        b1_1[tags["set_st0_a"]] = -1.0
        b1_1[tags["set_st0_b"]] = -2.0
        edited = 2
        desc = "Shift default primary stress from Dakota peninitial (syl 1) to initial (syl 0) in 2 weights"
    else:
        raise ValueError(f"Unknown dakota_syllabify surgery {edit_name!r}")

    return m, {"edit": edit_name, "weights_modified": edited, "description": desc}


def pack_all_syllabify(out_dir: Path) -> dict[str, dict[str, Any]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    model, meta = build_dakota_syllabify_model()
    summaries: dict[str, dict[str, Any]] = {}

    p_base = out_dir / "dakota_syllabify.wsp"
    summaries["baseline"] = pk.pack_model_to_wsp(model, p_base, source_meta=meta)
    vf.verify_wsp(p_base)

    for name in ("disable_onset_clusters", "stress_initial_2w"):
        edited, sm = apply_syllabify_surgery(model, name)
        p_ed = out_dir / f"dakota_syllabify_{name}.wsp"
        summaries[name] = {**pk.pack_model_to_wsp(edited, p_ed, source_meta=meta, surgery_meta=sm), **sm}
        vf.verify_wsp(p_ed)
    return summaries


if __name__ == "__main__":
    import json
    s = pack_all_syllabify(ROOT / "build" / "stores")
    print(json.dumps(s, indent=2))
