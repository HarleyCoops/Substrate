#!/usr/bin/env python3
"""Analytical Weight-Space Program: Autoregressive Dakota Verb Conjugator & Morphology Engine.

Compiles textbook Santee/Yankton Dakota (Riggs 1890) verbal morphology into a
4-layer sparse FP64 autoregressive transformer (`SUBWSP1` v1) using exact `dk = 2`
quadratic-pointer attention (`q = [2*M*src_idx, M]`, `k_j = [j, -j^2]`).

Runs natively on the UNCHANGED 42,112-byte zero-libc ARM64 binary `build/wsp-pi5`
with ZERO training.

Live Weight-Space Surgery (zero retraining):
  - `dakota_to_lakota` (22 weights): Santee Dakota (`md/d`, `hd/md/d`, Riggs diacritics)
    -> Teton Lakota (`bl/l`, `gl/mn/l`, SLO diacritics).
  - `disable_animate_pi` (4 weights): suppresses `-pi` animate pluralization
    (`manipi -> mani`, `waćipi -> waći`).
  - `disable_ablaut` (1 weight): suppresses stem-final `a -> e` ablaut before `-śni` / `-kta`.
"""

from __future__ import annotations

import copy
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
N_A = len(RIGGS_LETTERS)  # 28
VOWELS = set("aeiou")

# Shared token vocabulary (46 tokens):
#  0..27 : 28 Riggs letters
# 28..32 : Modern SLO diacritics č, š, ž, ȟ, ǧ
# 33     : Lakota 'l'
# 34     : <SEP>
# 35     : <EOS>  (end_id = 35)
# 36..41 : OP tokens: 1SG, 2SG, 1PL, 3PL_ANIM, NEG_SNI, FUT_KTA
# 42..45 : POS tokens: v.a., v.n., v., v.pos.
OPS = ["1SG", "2SG", "1PL", "3PL_ANIM", "NEG_SNI", "FUT_KTA"]
POS_LIST = ["v.a.", "v.n.", "v.", "v.pos."]
VOCAB = RIGGS_LETTERS + ["č", "š", "ž", "ȟ", "ǧ", "l", "<SEP>", "<EOS>"] + OPS + POS_LIST
TOK_TO_ID = {t: i for i, t in enumerate(VOCAB)}

ID_SEP = TOK_TO_ID["<SEP>"]
ID_EOS = TOK_TO_ID["<EOS>"]
ID_L = TOK_TO_ID["l"]
N_OUT = ID_EOS + 1  # 36 classes (0..35)
MAX_TOKENS = 96

PREF3 = ["aba", "abo", "ana", "oba", "obo", "ona", "iba", "ibo", "ina", "ahi"]
PREF2 = ["na", "bo", "ba", "wo", "wi", "ao"]
PREF1 = ["a", "o", "i"]


def normalize_pos(pos: str) -> str:
    p = (pos or "v.a.").strip().lower().replace(" ", "")
    if p in ("v.n.", "vn", "stative"):
        return "v.n."
    if p in ("v.pos.", "vpos"):
        return "v.pos."
    if p in ("v.", "v"):
        return "v."
    return "v.a."


def tokenize_morph(op: str, pos: str, stem: str) -> list[list[int]]:
    op_key = op.strip().upper()
    if op_key not in OPS:
        raise ValueError(f"Unsupported morph op {op!r}; expected one of {OPS}")
    pos_key = normalize_pos(pos)
    w = stem.strip().lower().replace("-", "").replace("'", "")
    if not w:
        raise ValueError("Empty Dakota stem")
    toks = [[TOK_TO_ID[op_key]], [TOK_TO_ID[pos_key]]]
    for ch in w[:40]:
        if ch not in TOK_TO_ID:
            raise ValueError(f"Unsupported character {ch!r} in Dakota stem {stem!r}")
        toks.append([TOK_TO_ID[ch]])
    toks.append([ID_SEP])
    return toks


def decode_morph(out_ids: list[int]) -> str:
    out: list[str] = []
    for i in out_ids:
        if i == ID_EOS:
            break
        if 0 <= i <= ID_L:
            out.append(VOCAB[i])
    return "".join(out)


def build_dakota_morph_model() -> tuple[dict[str, Any], dict[str, Any]]:
    """Analytically construct a 4-layer sparse FP64 autoregressive transformer for Dakota morphology."""
    # Symbolic dimension allocation (zero hardcoded magic collisions!)
    cur = 0

    def alloc(n: int) -> int:
        nonlocal cur
        base = cur
        cur += n
        return base

    D_CHAR = alloc(N_A)      # 28 Riggs letters one-hot
    D_IS_SEP = alloc(1)
    D_IS_V = alloc(1)
    D_IS_LET = alloc(1)
    D_OP = alloc(6)          # 1SG, 2SG, 1PL, 3PL_ANIM, NEG_SNI, FUT_KTA
    D_STAT = alloc(1)
    D_ACT = alloc(1)
    D_POS = alloc(1)
    D_POS2 = alloc(1)
    D_ONE = alloc(1)

    # Layer 0 gathered prompt features
    D_SEP_POS = alloc(1)
    D_G_OP = alloc(6)
    D_G_STAT = alloc(1)
    D_G_ACT = alloc(1)
    D_S0 = alloc(N_A)
    D_S0_V = alloc(1)
    D_S1 = alloc(N_A)
    D_S2 = alloc(N_A)
    D_SM1 = alloc(N_A)
    D_SM2 = alloc(N_A)
    SUF_SUB = ["k", "i", "y", "e", "ć", "a"]
    SUF_IDX = {ch: k for k, ch in enumerate(SUF_SUB)}
    D_SM3 = alloc(len(SUF_SUB))
    D_LGE3 = alloc(1)
    D_SM4 = alloc(len(SUF_SUB))
    D_LGE4 = alloc(1)

    # Layer 0 MLP raw pattern flags on <SEP>
    D_RAW_KIYA = alloc(1)
    D_RAW_YECA = alloc(1)
    D_RAW_YA = alloc(1)
    D_RAW_KI0 = alloc(1)
    D_RAW_VKI = alloc(1)
    D_RAW_C2Y = alloc(1)
    D_RAW_P3 = alloc(1)
    D_RAW_P2 = alloc(1)
    D_RAW_P1 = alloc(1)
    D_RAW_ENDA = alloc(1)
    D_RAW_PERS = alloc(1)

    # Layer 1 MLP compiled plan on <SEP> (17 contiguous slots)
    D_PLAN = alloc(17)
    P_INS = D_PLAN + 0
    P_ALEN = D_PLAN + 1
    P_SLEN = D_PLAN + 2
    P_ULEN = D_PLAN + 3
    P_WA = D_PLAN + 4
    P_YA = D_PLAN + 5
    P_MA = D_PLAN + 6
    P_NI = D_PLAN + 7
    P_UN = D_PLAN + 8
    P_UNK = D_PLAN + 9
    P_WE = D_PLAN + 10
    P_C2_1 = D_PLAN + 11
    P_C2_2 = D_PLAN + 12
    P_SPI = D_PLAN + 13
    P_SSNI = D_PLAN + 14
    P_SKTA = D_PLAN + 15
    P_ABL = D_PLAN + 16

    # Layer 2 broadcast plan on last token (17 contiguous slots)
    D_BPLAN = alloc(17)
    B_INS = D_BPLAN + 0
    B_ALEN = D_BPLAN + 1
    B_SLEN = D_BPLAN + 2
    B_ULEN = D_BPLAN + 3
    B_WA = D_BPLAN + 4
    B_YA = D_BPLAN + 5
    B_MA = D_BPLAN + 6
    B_NI = D_BPLAN + 7
    B_UN = D_BPLAN + 8
    B_UNK = D_BPLAN + 9
    B_WE = D_BPLAN + 10
    B_C2_1 = D_BPLAN + 11
    B_C2_2 = D_BPLAN + 12
    B_SPI = D_BPLAN + 13
    B_SSNI = D_BPLAN + 14
    B_SKTA = D_BPLAN + 15
    B_ABL = D_BPLAN + 16

    # Layer 2 MLP region flags & dynamic pointers
    D_REGA = alloc(1)
    D_REGB = alloc(1)
    D_REGC = alloc(1)
    D_REGD = alloc(1)
    D_REGE = alloc(1)
    D_BEQ = alloc(3)
    D_DEQ = alloc(3)
    D_FINC = alloc(1)
    D_PTRA = alloc(1)
    D_PTRC = alloc(1)

    # Layer 3 dynamic copy buffers & final logits + Lakota surgery triggers
    D_COPYA = alloc(N_A)
    D_COPYC = alloc(N_A)
    D_PA_M = alloc(1)
    D_NA_D = alloc(1)
    D_PC_M = alloc(1)
    D_NC_D = alloc(1)
    D_OUTBUF = alloc(N_OUT)
    D_DIG_HD = alloc(1)
    D_DIG_MD = alloc(1)
    D_DIG_D = alloc(1)
    D_C2S_0 = alloc(1)
    D_C2S_1 = alloc(1)
    D_C2S_2 = alloc(1)

    d_model = cur
    n_tok = len(VOCAB)

    def ci(ch: str) -> int:
        return RIGGS_LETTERS.index(ch)

    emb_tok = np.zeros((n_tok, d_model), dtype=np.float64)
    for i, ch in enumerate(RIGGS_LETTERS):
        emb_tok[i, D_CHAR + i] = 1.0
        emb_tok[i, D_IS_LET] = 1.0
        if ch in VOWELS:
            emb_tok[i, D_IS_V] = 1.0
    emb_tok[ID_SEP, D_IS_SEP] = 1.0
    for oi, op in enumerate(OPS):
        emb_tok[TOK_TO_ID[op], D_OP + oi] = 1.0
    emb_tok[TOK_TO_ID["v.n."], D_STAT] = 1.0
    for ap in ("v.a.", "v.", "v.pos."):
        emb_tok[TOK_TO_ID[ap], D_ACT] = 1.0

    emb_pos = np.zeros((MAX_TOKENS, d_model), dtype=np.float64)
    for p in range(MAX_TOKENS):
        emb_pos[p, D_POS] = float(p)
        emb_pos[p, D_POS2] = -float(p * p)
        emb_pos[p, D_ONE] = 1.0

    M_PTR = 200.0
    M_SEP = 500.0

    def set_fixed_ptr(Wq: np.ndarray, Wk: np.ndarray, q0: int, target: float) -> None:
        Wq[D_ONE, q0] = 2.0 * M_PTR * target
        Wq[D_ONE, q0 + 1] = M_PTR
        Wk[D_POS, q0] = 1.0
        Wk[D_POS2, q0 + 1] = 1.0

    def set_rel_ptr(Wq: np.ndarray, Wk: np.ndarray, q0: int, src_dim: int, delta: float) -> None:
        Wq[src_dim, q0] = 2.0 * M_PTR
        if delta != 0.0:
            Wq[D_ONE, q0] = 2.0 * M_PTR * delta
        Wq[D_ONE, q0 + 1] = M_PTR
        Wk[D_POS, q0] = 1.0
        Wk[D_POS2, q0 + 1] = 1.0

    def compile_mlp(unit_list: list[tuple[dict[int, float], float, dict[int, float], str]]):
        dff = len(unit_list)
        W1 = np.zeros((d_model, dff), dtype=np.float64)
        b1 = np.zeros(dff, dtype=np.float64)
        W2 = np.zeros((dff, d_model), dtype=np.float64)
        b2 = np.zeros(d_model, dtype=np.float64)
        tags: dict[str, int] = {}
        for ui, (wi, bi, wo, tg) in enumerate(unit_list):
            for dm, val in wi.items():
                W1[dm, ui] = val
            b1[ui] = bi
            for dm, val in wo.items():
                W2[ui, dm] = val
            tags[tg] = ui
        return W1, b1, W2, b2, tags

    def bool_and(w: dict[int, float], n_pos: int, out_dim: int, tag: str, out_scale: float = 1.0):
        return (w, -(n_pos - 0.5), {out_dim: 2.0 * out_scale}, tag)

    # =========================================================================
    # LAYER 0: Prompt feature gathering + raw pattern detection on <SEP>
    # =========================================================================
    l0_heads = [
        {"dk": 1, "dv": 1, "is_causal": 0},
        {"dk": 2, "dv": 6, "is_causal": 0},
        {"dk": 2, "dv": 2, "is_causal": 0},
        {"dk": 2, "dv": N_A + 1, "is_causal": 0},
        {"dk": 2, "dv": N_A, "is_causal": 0},
        {"dk": 2, "dv": N_A, "is_causal": 0},
        {"dk": 2, "dv": N_A, "is_causal": 0},
        {"dk": 2, "dv": N_A, "is_causal": 0},
        {"dk": 2, "dv": len(SUF_SUB) + 1, "is_causal": 0},
        {"dk": 2, "dv": len(SUF_SUB) + 1, "is_causal": 0},
    ]
    sk0 = sum(h["dk"] for h in l0_heads)
    sv0 = sum(h["dv"] for h in l0_heads)
    Wq0 = np.zeros((d_model, sk0), dtype=np.float64)
    Wk0 = np.zeros((d_model, sk0), dtype=np.float64)
    Wv0 = np.zeros((d_model, sv0), dtype=np.float64)
    Wo0 = np.zeros((sv0, d_model), dtype=np.float64)

    Wq0[D_ONE, 0] = M_SEP; Wk0[D_IS_SEP, 0] = 1.0
    set_fixed_ptr(Wq0, Wk0, 1, 0.0)
    set_fixed_ptr(Wq0, Wk0, 3, 1.0)
    set_fixed_ptr(Wq0, Wk0, 5, 2.0)
    set_fixed_ptr(Wq0, Wk0, 7, 3.0)
    set_fixed_ptr(Wq0, Wk0, 9, 4.0)
    set_rel_ptr(Wq0, Wk0, 11, D_POS, -1.0)
    set_rel_ptr(Wq0, Wk0, 13, D_POS, -2.0)
    set_rel_ptr(Wq0, Wk0, 15, D_POS, -3.0)
    set_rel_ptr(Wq0, Wk0, 17, D_POS, -4.0)

    v = 0
    Wv0[D_POS, v] = 1.0; Wo0[v, D_SEP_POS] = 1.0; v += 1
    for j in range(6): Wv0[D_OP + j, v + j] = 1.0; Wo0[v + j, D_G_OP + j] = 1.0
    v += 6
    Wv0[D_STAT, v] = 1.0; Wo0[v, D_G_STAT] = 1.0
    Wv0[D_ACT, v + 1] = 1.0; Wo0[v + 1, D_G_ACT] = 1.0
    v += 2
    for j in range(N_A): Wv0[D_CHAR + j, v + j] = 1.0; Wo0[v + j, D_S0 + j] = 1.0
    Wv0[D_IS_V, v + N_A] = 1.0; Wo0[v + N_A, D_S0_V] = 1.0
    v += N_A + 1
    for dst in (D_S1, D_S2, D_SM1, D_SM2):
        for j in range(N_A): Wv0[D_CHAR + j, v + j] = 1.0; Wo0[v + j, dst + j] = 1.0
        v += N_A
    for dst, ldim in ((D_SM3, D_LGE3), (D_SM4, D_LGE4)):
        for k, ch in enumerate(SUF_SUB): Wv0[D_CHAR + ci(ch), v + k] = 1.0; Wo0[v + k, dst + k] = 1.0
        Wv0[D_IS_LET, v + len(SUF_SUB)] = 1.0; Wo0[v + len(SUF_SUB), ldim] = 1.0
        v += len(SUF_SUB) + 1
    assert v == sv0

    OP_1SG, OP_2SG, OP_1PL, OP_3PL, OP_NEG, OP_FUT = [D_G_OP + i for i in range(6)]
    u0: list[tuple[dict[int, float], float, dict[int, float], str]] = []
    for opd in (OP_1SG, OP_2SG, OP_1PL):
        u0.append(bool_and({
            D_IS_SEP: 1.0, D_G_ACT: 1.0, opd: 1.0, D_LGE4: 1.0,
            D_SM4 + SUF_IDX["k"]: 1.0, D_SM3 + SUF_IDX["i"]: 1.0,
            D_SM2 + ci("y"): 1.0, D_SM1 + ci("a"): 1.0,
        }, 8, D_RAW_KIYA, f"raw_kiya_{opd}"))
        u0.append(bool_and({
            D_IS_SEP: 1.0, D_G_ACT: 1.0, opd: 1.0, D_LGE4: 1.0,
            D_SM4 + SUF_IDX["y"]: 1.0, D_SM3 + SUF_IDX["e"]: 1.0,
            D_SM2 + ci("ć"): 1.0, D_SM1 + ci("a"): 1.0,
        }, 8, D_RAW_YECA, f"raw_yeca_{opd}"))
        u0.append(bool_and({
            D_IS_SEP: 1.0, D_G_ACT: 1.0, opd: 1.0, D_LGE4: 1.0,
            D_SM2 + ci("y"): 1.0, D_SM1 + ci("a"): 1.0,
        }, 6, D_RAW_YA, f"raw_ya_{opd}"))
        u0.append(bool_and({D_IS_SEP: 1.0, opd: 1.0}, 2, D_RAW_PERS, f"raw_pers_{opd}"))

    u0.append(bool_and({D_IS_SEP: 1.0, D_G_ACT: 1.0, OP_1SG: 1.0, D_LGE4: 1.0, D_S0 + ci("k"): 1.0, D_S1 + ci("i"): 1.0}, 6, D_RAW_KI0, "raw_ki0"))
    for vch in ("a", "o", "i"):
        u0.append(bool_and({
            D_IS_SEP: 1.0, D_G_ACT: 1.0, OP_1SG: 1.0, D_LGE4: 1.0,
            D_S0 + ci(vch): 1.0, D_S1 + ci("k"): 1.0, D_S2 + ci("i"): 1.0,
        }, 7, D_RAW_VKI, f"raw_vki_{vch}"))
    for opd in (OP_1SG, OP_2SG):
        for vch in ("u", "a"):
            u0.append(bool_and({D_IS_SEP: 1.0, D_G_ACT: 1.0, opd: 1.0, D_S0 + ci("y"): 1.0, D_S1 + ci(vch): 1.0}, 5, D_RAW_C2Y, f"raw_c2y_{opd}_{vch}"))
    for p3 in PREF3:
        u0.append(bool_and({
            D_IS_SEP: 1.0, D_LGE4: 1.0, D_S0 + ci(p3[0]): 1.0, D_S1 + ci(p3[1]): 1.0, D_S2 + ci(p3[2]): 1.0,
        }, 5, D_RAW_P3, f"raw_p3_{p3}"))
    for p2 in PREF2:
        u0.append(bool_and({D_IS_SEP: 1.0, D_LGE4: 1.0, D_S0 + ci(p2[0]): 1.0, D_S1 + ci(p2[1]): 1.0}, 4, D_RAW_P2, f"raw_p2_{p2}"))
    for p1 in PREF1:
        u0.append(bool_and({D_IS_SEP: 1.0, D_LGE3: 1.0, D_S0 + ci(p1): 1.0}, 3, D_RAW_P1, f"raw_p1_{p1}"))
    u0.append(bool_and({D_IS_SEP: 1.0, D_SM1 + ci("a"): 1.0}, 2, D_RAW_ENDA, "raw_enda"))

    W1_0, b1_0, W2_0, b2_0, _ = compile_mlp(u0)

    # =========================================================================
    # LAYER 1 (MLP-only, n_heads=0): Priority resolution -> compiled plan on <SEP>
    # =========================================================================
    u1: list[tuple[dict[int, float], float, dict[int, float], str]] = []
    # Dynamic ins_pos for causatives: L-4 = sep_pos - 6, L-2 = sep_pos - 4
    u1.append(({D_SEP_POS: 1.0, D_RAW_KIYA: 100.0}, -106.0, {P_INS: 1.0}, "ins_kiya"))
    u1.append(({D_SEP_POS: 1.0, D_RAW_YECA: 100.0, D_RAW_KIYA: -100.0}, -106.0, {P_INS: 1.0}, "ins_yeca"))
    u1.append(({D_SEP_POS: 1.0, D_RAW_YA: 100.0, D_RAW_KIYA: -100.0, D_RAW_YECA: -100.0}, -104.0, {P_INS: 1.0}, "ins_ya"))
    # Constant ins_pos for dative vki (1) and prefix classes p3(3), p2(2), p1(1) on 1SG/2SG
    u1.append(bool_and({D_RAW_VKI: 1.0, D_RAW_KIYA: -2.0, D_RAW_YECA: -2.0, D_RAW_YA: -2.0, D_RAW_KI0: -2.0}, 1, P_INS, "ins_vki", 1.0))
    for opd in (OP_1SG, OP_2SG):
        u1.append(bool_and({opd: 1.0, D_RAW_P3: 1.0, D_RAW_KIYA: -2.0, D_RAW_YECA: -2.0, D_RAW_YA: -2.0, D_RAW_KI0: -2.0, D_RAW_VKI: -2.0, D_RAW_C2Y: -2.0}, 2, P_INS, f"ins_p3_{opd}", 3.0))
        u1.append(bool_and({opd: 1.0, D_RAW_P2: 1.0, D_RAW_KIYA: -2.0, D_RAW_YECA: -2.0, D_RAW_YA: -2.0, D_RAW_KI0: -2.0, D_RAW_VKI: -2.0, D_RAW_C2Y: -2.0, D_RAW_P3: -2.0}, 2, P_INS, f"ins_p2_{opd}", 2.0))
        u1.append(bool_and({opd: 1.0, D_RAW_P1: 1.0, D_RAW_KIYA: -2.0, D_RAW_YECA: -2.0, D_RAW_YA: -2.0, D_RAW_KI0: -2.0, D_RAW_VKI: -2.0, D_RAW_C2Y: -2.0, D_RAW_P3: -2.0, D_RAW_P2: -2.0}, 2, P_INS, f"ins_p1_{opd}", 1.0))

    # Dative ki->we & Class II y->md/d
    u1.append(({D_RAW_KI0: 1.0, D_RAW_KIYA: -2.0, D_RAW_YECA: -2.0, D_RAW_YA: -2.0}, -0.5, {P_SLEN: 4.0, P_WE: 2.0, P_ALEN: 4.0}, "cls_ki0"))
    u1.append(({D_RAW_VKI: 1.0, D_RAW_KIYA: -2.0, D_RAW_YECA: -2.0, D_RAW_YA: -2.0, D_RAW_KI0: -2.0}, -0.5, {P_SLEN: 4.0, P_WE: 2.0, P_ALEN: 4.0}, "cls_vki"))
    u1.append(({OP_1SG: 1.0, D_RAW_C2Y: 1.0, D_RAW_KIYA: -2.0, D_RAW_YECA: -2.0, D_RAW_YA: -2.0, D_RAW_KI0: -2.0, D_RAW_VKI: -2.0}, -1.5, {P_SLEN: 2.0, P_C2_1: 2.0, P_ALEN: 4.0}, "cls_c2_1sg"))
    u1.append(({OP_2SG: 1.0, D_RAW_C2Y: 1.0, D_RAW_KIYA: -2.0, D_RAW_YECA: -2.0, D_RAW_YA: -2.0, D_RAW_KI0: -2.0, D_RAW_VKI: -2.0}, -1.5, {P_SLEN: 2.0, P_C2_2: 2.0, P_ALEN: 2.0}, "cls_c2_2sg"))

    # Causative person affixes ({D_RAW_YECA, D_RAW_YA} are disjoint and cover all 3 causatives!)
    for cd, ctg in ((D_RAW_YECA, "yeca"), (D_RAW_YA, "ya")):
        u1.append(({D_IS_SEP: 1.0, OP_1SG: 1.0, D_G_ACT: 1.0, cd: 1.0}, -3.5, {P_WA: 2.0, P_ALEN: 4.0}, f"aff_wa_c_{ctg}"))
        u1.append(({D_IS_SEP: 1.0, OP_2SG: 1.0, D_G_ACT: 1.0, cd: 1.0}, -3.5, {P_YA: 2.0, P_ALEN: 4.0}, f"aff_ya_c_{ctg}"))
        u1.append(({D_IS_SEP: 1.0, OP_1PL: 1.0, D_G_ACT: 1.0, cd: 1.0}, -3.5, {P_UN: 2.0, P_ALEN: 4.0}, f"aff_un_c_{ctg}"))

    # Non-causative standard affixes
    v_std = {D_RAW_YECA: -2.0, D_RAW_YA: -2.0, D_RAW_KI0: -2.0, D_RAW_VKI: -2.0, D_RAW_C2Y: -2.0}
    u1.append(({D_IS_SEP: 1.0, OP_1SG: 1.0, D_G_ACT: 1.0, **v_std}, -2.5, {P_WA: 2.0, P_ALEN: 4.0}, "aff_wa_std"))
    u1.append(({D_IS_SEP: 1.0, OP_2SG: 1.0, D_G_ACT: 1.0, **v_std}, -2.5, {P_YA: 2.0, P_ALEN: 4.0}, "aff_ya_std"))
    u1.append(({D_IS_SEP: 1.0, OP_1SG: 1.0, D_G_STAT: 1.0}, -2.5, {P_MA: 2.0, P_ALEN: 4.0}, "aff_ma_stat"))
    u1.append(({D_IS_SEP: 1.0, OP_2SG: 1.0, D_G_STAT: 1.0}, -2.5, {P_NI: 2.0, P_ALEN: 4.0}, "aff_ni_stat"))
    u1.append(({D_IS_SEP: 1.0, OP_1PL: 1.0, D_S0_V: 1.0, D_RAW_YECA: -2.0, D_RAW_YA: -2.0}, -2.5, {P_UNK: 2.0, P_ALEN: 6.0}, "aff_unk_1pl"))
    u1.append(({D_IS_SEP: 1.0, OP_1PL: 1.0, D_S0_V: -2.0, D_RAW_YECA: -2.0, D_RAW_YA: -2.0}, -1.5, {P_UN: 2.0, P_ALEN: 4.0}, "aff_un_1pl"))

    # Suffixes & ablaut (surgical targets!)
    u1.append(({D_IS_SEP: 1.0, OP_1PL: 1.0}, -1.5, {P_SPI: 2.0, P_ULEN: 4.0}, "suf_pi_1pl"))
    u1.append(({D_IS_SEP: 1.0, OP_3PL: 1.0}, -1.5, {P_SPI: 2.0, P_ULEN: 4.0}, "suf_pi_3pl"))
    u1.append(({D_IS_SEP: 1.0, OP_NEG: 1.0}, -1.5, {P_SSNI: 2.0, P_ULEN: 6.0}, "suf_sni"))
    u1.append(({D_IS_SEP: 1.0, OP_FUT: 1.0}, -1.5, {P_SKTA: 2.0, P_ULEN: 6.0}, "suf_kta"))
    u1.append(({D_IS_SEP: 1.0, D_RAW_ENDA: 1.0, OP_NEG: 1.0, OP_FUT: 1.0}, -2.5, {P_ABL: 2.0}, "do_ablaut"))

    W1_1, b1_1, W2_1, b2_1, l1_tags = compile_mlp(u1)

    # =========================================================================
    # LAYER 2: Broadcast compiled plan from <SEP> -> compute regions & pointers
    # =========================================================================
    l2_heads = [{"dk": 1, "dv": 17, "is_causal": 0}]
    Wq2 = np.zeros((d_model, 1), dtype=np.float64)
    Wk2 = np.zeros((d_model, 1), dtype=np.float64)
    Wv2 = np.zeros((d_model, 17), dtype=np.float64)
    Wo2 = np.zeros((17, d_model), dtype=np.float64)
    Wq2[D_ONE, 0] = M_SEP; Wk2[D_IS_SEP, 0] = 1.0
    for j in range(17):
        Wv2[D_PLAN + j, j] = 1.0; Wo2[j, D_BPLAN + j] = 1.0

    u2: list[tuple[dict[int, float], float, dict[int, float], str]] = []

    def add_ge(expr: dict[int, float], const: float, pos_out: dict[int, float], tag: str):
        u2.append((expr, const + 1.0, pos_out, f"{tag}_a"))
        u2.append((expr, const, {d: -val for d, val in pos_out.items()}, f"{tag}_b"))

    def add_eq(expr: dict[int, float], const: float, target: float, out_dim: int, tag: str):
        c = const - target
        u2.append((expr, c + 1.0, {out_dim: 1.0}, f"{tag}_a"))
        u2.append((expr, c, {out_dim: -2.0}, f"{tag}_b"))
        u2.append((expr, c - 1.0, {out_dim: 1.0}, f"{tag}_c"))

    e_b0 = {D_POS: 1.0, D_SEP_POS: -1.0, B_INS: -1.0}
    add_ge(e_b0, 0.0, {D_REGA: -1.0, D_REGB: 1.0}, "ge_B0")
    e_b1 = {D_POS: 1.0, D_SEP_POS: -1.0, B_INS: -1.0, B_ALEN: -1.0}
    add_ge(e_b1, 0.0, {D_REGB: -1.0, D_REGC: 1.0}, "ge_B1")
    e_b2 = {D_POS: 1.0, D_SEP_POS: -2.0, B_SLEN: 1.0, B_ALEN: -1.0}
    add_ge(e_b2, 2.0, {D_REGC: -1.0, D_REGD: 1.0}, "ge_B2")
    e_b3 = {D_POS: 1.0, D_SEP_POS: -2.0, B_SLEN: 1.0, B_ALEN: -1.0, B_ULEN: -1.0}
    add_ge(e_b3, 2.0, {D_REGD: -1.0, D_REGE: 1.0}, "ge_B3")

    for off in (0, 1, 2):
        add_eq(e_b0, 0.0, float(off), D_BEQ + off, f"b_eq_{off}")
        add_eq(e_b2, 2.0, float(off), D_DEQ + off, f"d_eq_{off}")
    add_eq(e_b2, 2.0, -1.0, D_FINC, "is_final_stem_c")

    u2.append(({D_POS: 1.0, D_SEP_POS: -1.0}, 2.0, {D_PTRA: 1.0}, "ptr_A"))
    u2.append(({D_POS: 1.0, D_SEP_POS: -1.0, B_ALEN: -1.0, B_SLEN: 1.0}, 2.0, {D_PTRC: 1.0}, "ptr_C"))

    W1_2, b1_2, W2_2, b2_2, _ = compile_mlp(u2)
    b2_2[D_REGA] = 1.0

    # =========================================================================
    # LAYER 3: Dynamic quadratic-pointer copy + region gating + ablaut + surgery
    # =========================================================================
    l3_heads = [
        {"dk": 2, "dv": N_A, "is_causal": 0},
        {"dk": 2, "dv": N_A, "is_causal": 0},
        {"dk": 2, "dv": 1, "is_causal": 0},
        {"dk": 2, "dv": 1, "is_causal": 0},
        {"dk": 2, "dv": 1, "is_causal": 0},
        {"dk": 2, "dv": 1, "is_causal": 0},
    ]
    sk3 = 12
    sv3 = 2 * N_A + 4
    Wq3 = np.zeros((d_model, sk3), dtype=np.float64)
    Wk3 = np.zeros((d_model, sk3), dtype=np.float64)
    Wv3 = np.zeros((d_model, sv3), dtype=np.float64)
    Wo3 = np.zeros((sv3, d_model), dtype=np.float64)

    set_rel_ptr(Wq3, Wk3, 0, D_PTRA, 0.0)
    set_rel_ptr(Wq3, Wk3, 2, D_PTRC, 0.0)
    set_rel_ptr(Wq3, Wk3, 4, D_PTRA, -1.0)
    set_rel_ptr(Wq3, Wk3, 6, D_PTRA, +1.0)
    set_rel_ptr(Wq3, Wk3, 8, D_PTRC, -1.0)
    set_rel_ptr(Wq3, Wk3, 10, D_PTRC, +1.0)

    for j in range(N_A):
        Wv3[D_CHAR + j, j] = 1.0; Wo3[j, D_COPYA + j] = 1.0
        Wv3[D_CHAR + j, N_A + j] = 1.0; Wo3[N_A + j, D_COPYC + j] = 1.0
    o4 = 2 * N_A
    Wv3[D_CHAR + ci("m"), o4 + 0] = 1.0; Wo3[o4 + 0, D_PA_M] = 1.0
    Wv3[D_CHAR + ci("d"), o4 + 1] = 1.0; Wo3[o4 + 1, D_NA_D] = 1.0
    Wv3[D_CHAR + ci("m"), o4 + 2] = 1.0; Wo3[o4 + 2, D_PC_M] = 1.0
    Wv3[D_CHAR + ci("d"), o4 + 3] = 1.0; Wo3[o4 + 3, D_NC_D] = 1.0

    u3: list[tuple[dict[int, float], float, dict[int, float], str]] = []
    for j in range(N_A):
        u3.append(bool_and({D_REGA: 1.0, D_COPYA + j: 1.0}, 2, D_OUTBUF + j, f"emitA_{j}"))
        u3.append(bool_and({D_REGC: 1.0, D_COPYC + j: 1.0}, 2, D_OUTBUF + j, f"emitC_{j}"))

    # Stem-final ablaut a -> e
    u3.append(({D_REGC: 1.0, D_FINC: 1.0, B_ABL: 1.0, D_COPYC + ci("a"): 1.0}, -3.5, {D_OUTBUF + ci("a"): -4.0, D_OUTBUF + ci("e"): 4.0}, "apply_ablaut"))

    # Region B affixes
    for fdim, chars, name in (
        (B_WA, "wa", "wa"), (B_YA, "ya", "ya"), (B_MA, "ma", "ma"),
        (B_NI, "ni", "ni"), (B_UN, "uŋ", "un"), (B_UNK, "uŋk", "unk"), (B_WE, "we", "we"),
    ):
        for off, ch in enumerate(chars):
            u3.append(bool_and({D_REGB: 1.0, fdim: 1.0, D_BEQ + off: 1.0}, 3, D_OUTBUF + ci(ch), f"aff_{name}_{off}"))

    u3.append(({D_REGB: 1.0, B_C2_1: 1.0, D_BEQ + 0: 1.0}, -2.5, {D_OUTBUF + ci("m"): 2.0, D_C2S_0: 2.0}, "aff_c2_1sg_0"))
    u3.append(({D_REGB: 1.0, B_C2_1: 1.0, D_BEQ + 1: 1.0}, -2.5, {D_OUTBUF + ci("d"): 2.0, D_C2S_1: 2.0}, "aff_c2_1sg_1"))
    u3.append(({D_REGB: 1.0, B_C2_2: 1.0, D_BEQ + 0: 1.0}, -2.5, {D_OUTBUF + ci("d"): 2.0, D_C2S_2: 2.0}, "aff_c2_2sg_0"))

    # Region D suffixes
    for fdim, chars, name in ((B_SPI, "pi", "pi"), (B_SSNI, "śni", "sni"), (B_SKTA, "kta", "kta")):
        for off, ch in enumerate(chars):
            u3.append(bool_and({D_REGD: 1.0, fdim: 1.0, D_DEQ + off: 1.0}, 3, D_OUTBUF + ci(ch), f"suf_{name}_{off}"))

    # Region E <EOS>
    u3.append(({D_REGE: 1.0}, 0.0, {D_OUTBUF + ID_EOS: 1.0}, "emit_eos"))

    # Dialect digraph detectors on copied stem chars
    u3.append(bool_and({D_REGA: 1.0, D_COPYA + ci("h"): 1.0, D_NA_D: 1.0}, 3, D_DIG_HD, "dig_hd_A"))
    u3.append(bool_and({D_REGC: 1.0, D_COPYC + ci("h"): 1.0, D_NC_D: 1.0}, 3, D_DIG_HD, "dig_hd_C"))
    u3.append(bool_and({D_REGA: 1.0, D_COPYA + ci("d"): 1.0, D_PA_M: 1.0}, 3, D_DIG_MD, "dig_md_A"))
    u3.append(bool_and({D_REGC: 1.0, D_COPYC + ci("d"): 1.0, D_PC_M: 1.0}, 3, D_DIG_MD, "dig_md_C"))
    u3.append(({D_REGA: 1.0, D_COPYA + ci("d"): 1.0, D_PA_M: -1.0}, -1.5, {D_DIG_D: 2.0}, "dig_d_A"))
    u3.append(({D_REGC: 1.0, D_COPYC + ci("d"): 1.0, D_PC_M: -1.0}, -1.5, {D_DIG_D: 2.0}, "dig_d_C"))

    W1_3, b1_3, W2_3, b2_3, l3_tags = compile_mlp(u3)

    W_out = np.zeros((d_model, N_OUT), dtype=np.float64)
    b_out = np.zeros(N_OUT, dtype=np.float64)
    for i in range(N_OUT):
        W_out[D_OUTBUF + i, i] = 1.0

    z0 = np.zeros((d_model, 0), dtype=np.float64)
    z0t = np.zeros((0, d_model), dtype=np.float64)

    dims_meta = {
        "D_OUTBUF": D_OUTBUF,
        "D_DIG_HD": D_DIG_HD, "D_DIG_MD": D_DIG_MD, "D_DIG_D": D_DIG_D,
        "D_C2S_0": D_C2S_0, "D_C2S_1": D_C2S_1, "D_C2S_2": D_C2S_2,
        "P_SPI": P_SPI, "P_ULEN": P_ULEN, "P_ABL": P_ABL,
    }

    model = {
        "name": "dakota_morph",
        "source_family": "dakota_wsp",
        "d_model": d_model,
        "n_layers": 4,
        "n_fields": 2,
        "n_in_fields": 1,
        "position_field": 1,
        "vocab_out": N_OUT,
        "readout_mode": 1,
        "mask_mode": 0,
        "max_tokens": MAX_TOKENS,
        "max_new": 48,
        "end_id": ID_EOS,
        "out_tok_n_fields": 1,
        "out_tok_slot": 0,
        "out_tok_template": [0],
        "loop_const": 1,
        "loop_lin": 0,
        "loop_div": 1,
        "loop_log2": 0,
        "loop_n_mode": 1,
        "flags": 0,
        "fields": ["tok", "pos"],
        "embs": [emb_tok, emb_pos],
        "W_out": W_out,
        "b_out": b_out,
        "layers": [
            {"heads": l0_heads, "Wq": Wq0, "Wk": Wk0, "Wv": Wv0, "Wo": Wo0, "W1": W1_0, "b1": b1_0, "W2": W2_0, "b2": b2_0},
            {"heads": [], "Wq": z0, "Wk": z0, "Wv": z0, "Wo": z0t, "W1": W1_1, "b1": b1_1, "W2": W2_1, "b2": b2_1},
            {"heads": l2_heads, "Wq": Wq2, "Wk": Wk2, "Wv": Wv2, "Wo": Wo2, "W1": W1_2, "b1": b1_2, "W2": W2_2, "b2": b2_2},
            {"heads": l3_heads, "Wq": Wq3, "Wk": Wk3, "Wv": Wv3, "Wo": Wo3, "W1": W1_3, "b1": b1_3, "W2": W2_3, "b2": b2_3},
        ],
        "io": {
            "vocab": VOCAB,
            "ops": OPS,
            "pos_list": POS_LIST,
            "l1_tags": l1_tags,
            "l3_tags": l3_tags,
            "dims": dims_meta,
        },
        "alphabet": VOCAB[:N_OUT],
    }
    meta = {
        "source_family": "dakota_wsp",
        "description": "Analytically compiled autoregressive Dakota verb conjugator & morphology engine (Riggs 1890)",
    }
    from __init__ import finalize_layer_metadata
    return finalize_layer_metadata(model), meta


def apply_morph_surgery(model: dict[str, Any], edit_name: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """Apply closed-form Weight-Space Surgery directly to dakota_morph weights (zero training)."""
    m = copy.deepcopy(model)
    dm = m["io"]["dims"]
    edited = 0

    def ci(ch: str) -> int:
        return RIGGS_LETTERS.index(ch)

    if edit_name == "dakota_to_lakota":
        W_out = m["W_out"]
        W_out[dm["D_DIG_HD"], ci("h")] = -2.0; W_out[dm["D_DIG_HD"], ci("g")] = 2.0
        W_out[dm["D_DIG_MD"], ci("d")] = -2.0; W_out[dm["D_DIG_MD"], ci("n")] = 2.0
        W_out[dm["D_DIG_D"], ci("d")] = -2.0;  W_out[dm["D_DIG_D"], ID_L] = 2.0
        W_out[dm["D_C2S_0"], ci("m")] = -2.0;  W_out[dm["D_C2S_0"], ci("b")] = 2.0
        W_out[dm["D_C2S_1"], ci("d")] = -2.0;  W_out[dm["D_C2S_1"], ID_L] = 2.0
        W_out[dm["D_C2S_2"], ci("d")] = -2.0;  W_out[dm["D_C2S_2"], ID_L] = 2.0
        edited += 12
        for src, dst in [("ć", "č"), ("ś", "š"), ("ź", "ž"), ("ḣ", "ȟ"), ("ġ", "ǧ")]:
            si = ci(src)
            di = TOK_TO_ID[dst]
            W_out[dm["D_OUTBUF"] + si, si] = 0.0
            W_out[dm["D_OUTBUF"] + si, di] = 1.0
            edited += 2
        desc = "Santee Dakota -> Teton Lakota dialect + SLO orthography (md->bl, hd->gl, d->l, ć->č, ś->š)"
    elif edit_name == "disable_animate_pi":
        W2_1 = m["layers"][1]["W2"]
        tags = m["io"]["l1_tags"]
        for tname in ("suf_pi_1pl", "suf_pi_3pl"):
            u = tags[tname]
            W2_1[u, dm["P_SPI"]] = 0.0
            W2_1[u, dm["P_ULEN"]] = 0.0
            edited += 2
        desc = "Disable animate plural -pi suffix (manipi->mani, waćipi->waći; analytical twin of INTELLECT-4 Dec 26 ablation)"
    elif edit_name == "disable_ablaut":
        W2_1 = m["layers"][1]["W2"]
        u = m["io"]["l1_tags"]["do_ablaut"]
        W2_1[u, dm["P_ABL"]] = 0.0
        edited = 1
        desc = "Disable stem-final a->e ablaut before -śni / -kta (sapeśni->sapaśni, yutekta->yutakta)"
    else:
        raise ValueError(f"Unknown dakota_morph surgery {edit_name!r}")

    return m, {"edit": edit_name, "weights_modified": edited, "description": desc}


def pack_all_morph(out_dir: Path) -> dict[str, dict[str, Any]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    model, meta = build_dakota_morph_model()
    summaries: dict[str, dict[str, Any]] = {}

    p_base = out_dir / "dakota_morph.wsp"
    summaries["baseline"] = pk.pack_model_to_wsp(model, p_base, source_meta=meta)
    vf.verify_wsp(p_base)

    for name in ("dakota_to_lakota", "disable_animate_pi", "disable_ablaut"):
        edited, sm = apply_morph_surgery(model, name)
        p_ed = out_dir / f"dakota_morph_{name}.wsp"
        summaries[name] = {**pk.pack_model_to_wsp(edited, p_ed, source_meta=meta, surgery_meta=sm), **sm}
        vf.verify_wsp(p_ed)
    return summaries


if __name__ == "__main__":
    import json
    s = pack_all_morph(ROOT / "build" / "stores")
    print(json.dumps(s, indent=2))
