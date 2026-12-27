#!/usr/bin/env python3
"""Unit tests for SUBWSP1 v1 packer, verifier, corruption rejection, and weight-space surgery."""

from __future__ import annotations

import os
import shutil
import struct
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
STORE_DIR = ROOT / "store"
if str(STORE_DIR) not in sys.path:
    sys.path.insert(0, str(STORE_DIR))

import pack as pk  # noqa: E402
import surgery as sg  # noqa: E402
import verify as vf  # noqa: E402


def find_looped_wsp_weights() -> Path | None:
    candidates = []
    if os.environ.get("LOOPED_WSP_WEIGHTS"):
        candidates.append(Path(os.environ["LOOPED_WSP_WEIGHTS"]))
    candidates.extend(
        [
            ROOT / "weights",
            Path("/home/christian/substrate-looped-wsp/LoopedWSP/weights"),
            Path(r"C:\Users\chris\.gemini\antigravity\brain\5cb3a328-9fc0-4148-9775-23e91c4b7031\scratch\LoopedWSP\weights"),
        ]
    )
    for c in candidates:
        if (c / "networks" / "maze.npz").exists():
            return c
    return None


def make_synthetic_model() -> dict:
    rng = np.random.default_rng(20261227)
    d = 12
    emb0 = np.zeros((8, d), dtype=np.float64)
    emb0[0, 0] = 1.0
    emb0[1, 1] = -2.5
    emb0[3, 4] = 7.25
    emb1 = np.zeros((16, d), dtype=np.float64)
    for p in range(16):
        emb1[p, 2] = float(p)
        emb1[p, 3] = float(p * p)
    W_out = np.zeros((d, 5), dtype=np.float64)
    W_out[0, 1] = 1.5
    W_out[5, 4] = -3.0
    b_out = np.array([0.1, 0.0, -0.5, 0.0, 2.0], dtype=np.float64)

    # Layer 0: 2 heads (dk=3,dv=2 causal; dk=2,dv=4 none), d_ff=0 (tests empty MLP like boolean_expressions)
    Wq0 = np.zeros((d, 5), dtype=np.float64)
    Wk0 = np.zeros((d, 5), dtype=np.float64)
    Wv0 = np.zeros((d, 6), dtype=np.float64)
    Wo0 = np.zeros((6, d), dtype=np.float64)
    Wq0[0, 0] = 10.0
    Wk0[2, 0] = -10.0
    Wv0[1, 1] = 3.0
    Wo0[1, 5] = 0.5
    L0 = {
        "heads": [
            {"dk": 3, "dv": 2, "q_off": 0, "v_off": 0, "is_causal": 1},
            {"dk": 2, "dv": 4, "q_off": 3, "v_off": 2, "is_causal": 0},
        ],
        "sk": 5,
        "sv": 6,
        "d_ff": 0,
        "Wq": Wq0,
        "Wk": Wk0,
        "Wv": Wv0,
        "Wo": Wo0,
        "W1": np.zeros((d, 0), dtype=np.float64),
        "b1": np.zeros(0, dtype=np.float64),
        "W2": np.zeros((0, d), dtype=np.float64),
        "b2": np.zeros(d, dtype=np.float64),
    }

    # Layer 1: 0 heads (tests MLP-only layer like sudoku_extreme / web_of_lies), d_ff=7
    W1_1 = np.zeros((d, 7), dtype=np.float64)
    W1_1[0, 0] = 2.0
    W1_1[5, 0] = -1.0
    W1_1[4, 3] = 4.0
    b1_1 = np.array([-0.5, 0.0, 0.0, -1.5, 0.0, 0.0, 1.0], dtype=np.float64)
    W2_1 = np.zeros((7, d), dtype=np.float64)
    W2_1[0, 6] = 1.0
    W2_1[3, 7] = -2.0
    b2_1 = np.zeros(d, dtype=np.float64)
    b2_1[8] = 0.25
    L1 = {
        "heads": [],
        "sk": 0,
        "sv": 0,
        "d_ff": 7,
        "Wq": np.zeros((d, 0), dtype=np.float64),
        "Wk": np.zeros((d, 0), dtype=np.float64),
        "Wv": np.zeros((d, 0), dtype=np.float64),
        "Wo": np.zeros((0, d), dtype=np.float64),
        "W1": W1_1,
        "b1": b1_1,
        "W2": W2_1,
        "b2": b2_1,
    }
    _ = rng
    return {
        "name": "synthetic_edge",
        "family": "more_networks",
        "d_model": d,
        "fields": ["tok", "pos"],
        "embs": [emb0, emb1],
        "position_field": 1,
        "vocab_out": 5,
        "readout_mode": 0,
        "mask_mode": 0,
        "max_tokens": 16,
        "max_new": 1,
        "end_id": -1,
        "out_tok_template": [],
        "out_tok_slot": 0,
        "loop_const": -1,
        "loop_lin": 2,
        "loop_div": 1,
        "loop_log2": 1,
        "loop_n_mode": 0,
        "flags": 0,
        "W_out": W_out,
        "b_out": b_out,
        "layers": [L0, L1],
        "io": {},
        "alphabet": ["a", "b", "c", "d", "e"],
    }


class TestSubWspStore(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = Path(tempfile.mkdtemp(prefix="subwsp_test_"))

    def tearDown(self) -> None:
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_synthetic_pack_verify_and_corruption_rejection(self) -> None:
        wsp = self.tmpdir / "syn.wsp"
        pk.pack_model_to_wsp(make_synthetic_model(), wsp)
        res = vf.verify_wsp(wsp)
        self.assertEqual(res["status"], "ok")
        raw = wsp.read_bytes()
        self.assertEqual(len(raw) % 4096, 0)

        # Bad magic
        bad = bytearray(raw)
        bad[0] = ord("X")
        p_bad = self.tmpdir / "bad_magic.wsp"
        p_bad.write_bytes(bad)
        with self.assertRaises(ValueError):
            vf.verify_wsp(p_bad)

        # Truncated file
        p_trunc = self.tmpdir / "trunc.wsp"
        p_trunc.write_bytes(raw[:-4096])
        with self.assertRaises(ValueError):
            vf.verify_wsp(p_trunc)

        # Corrupted manifest byte -> SHA-256 failure
        bad_m = bytearray(raw)
        bad_m[4096] ^= 0x01
        p_m = self.tmpdir / "bad_manifest.wsp"
        p_m.write_bytes(bad_m)
        with self.assertRaises(ValueError):
            vf.verify_wsp(p_m)

        # Corrupted payload weight -> tensor SHA-256 failure
        hdr = vf.parse_header(raw)
        bad_p = bytearray(raw)
        bad_p[hdr["payload_offset"] + 64] ^= 0xFF
        p_p = self.tmpdir / "bad_payload.wsp"
        p_p.write_bytes(bad_p)
        with self.assertRaises(ValueError):
            vf.verify_wsp(p_p)

    def test_real_looped_wsp_models_and_surgery(self) -> None:
        wroot = find_looped_wsp_weights()
        if wroot is None:
            self.skipTest("LoopedWSP weights directory not present")

        # Pack and bit-exact verify all 10 networks/ and representative more_networks/
        net_names = [
            "maze",
            "hanoi",
            "checker",
            "parity",
            "chains",
            "graph",
            "boolean_expressions",
            "dyck_languages",
            "shuffled_objects",
            "web_of_lies",
        ]
        for name in net_names:
            src = wroot / "networks" / f"{name}.json"
            out = self.tmpdir / f"{name}.wsp"
            model, meta = pk.load_source_model(src)
            pk.pack_model_to_wsp(model, out, source_meta=meta)
            res = vf.verify_wsp(out, source_path=src)
            self.assertTrue(res["source_verified"], name)

        for folder in ("maze_size_1k", "sudoku_extreme", "clrs_lcs_length", "satlib", "planbench_blocksworld"):
            src = wroot / "more_networks" / folder
            out = self.tmpdir / f"{folder}.wsp"
            model, meta = pk.load_source_model(src)
            pk.pack_model_to_wsp(model, out, source_meta=meta)
            res = vf.verify_wsp(out, source_path=src)
            self.assertTrue(res["source_verified"], folder)

        # Verify exact Section 8 surgical edit counts (4, 6, 72)
        maze_model, maze_meta = pk.load_source_model(wroot / "networks" / "maze.json")
        for edit, expected_cnt in (("reverse_origin", 4), ("wall_phase", 6), ("reverse_tiebreak", 72)):
            edited, surg_meta = sg.apply_maze_surgery(maze_model, edit)
            self.assertEqual(surg_meta["weights_modified"], expected_cnt)
            out = self.tmpdir / f"maze_{edit}.wsp"
            pk.pack_model_to_wsp(edited, out, source_meta=maze_meta, surgery_meta=surg_meta)
            res = vf.verify_wsp(out)
            self.assertEqual(res["status"], "ok")


if __name__ == "__main__":
    unittest.main()
