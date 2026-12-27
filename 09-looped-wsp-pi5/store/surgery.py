#!/usr/bin/env python3
"""Weight-Space Surgery for LoopedWSP maze weights (arXiv:2612.41432 Section 8 & Appendix I).

Applies exact closed-form surgical edits directly to the maze transformer weights
with zero training, packing each edited variant into a verified SUBWSP1 (.wsp) store:
  - reverse_origin   (4 weights): swap wave seed (G -> S) and path seed (S -> G)
  - wall_phase       (6 weights): remove wall-blocker inputs (-8.0) on wave neurons u=0..5
  - reverse_tiebreak (72 weights): invert pointer priority D<L<R<U -> U<R<L<D on u=6..29
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import pack as pk  # noqa: E402
import verify as vf  # noqa: E402


def apply_maze_surgery(model: dict[str, Any], edit: str) -> tuple[dict[str, Any], dict[str, Any]]:
    m = copy.deepcopy(model)
    edits: list[dict[str, Any]] = []

    if edit == "reverse_origin":
        # emb[2] is emb.char: row 2 = 'S', row 3 = 'G'; dim 7 = m0 (wave seed), dim 14 = on (path seed)
        ec = m["embs"][2]
        changes = [
            (2, 14, 0.0),
            (2, 7, 1.0),
            (3, 7, 0.0),
            (3, 14, 1.0),
        ]
        for r, c, new_v in changes:
            old_v = float(ec[r, c])
            ec[r, c] = new_v
            edits.append({"tensor": "emb.2", "index": [r, c], "old": old_v, "new": new_v})
        desc = "Swap wave seed (G->S) and path seed (S->G) in emb.char (4 weights)"

    elif edit == "wall_phase":
        # Remove dim 4 (wall flag) -> wave neurons u=0..5 (-8.0 -> 0.0)
        W1 = m["layers"][0]["W1"]
        for u in range(6):
            old_v = float(W1[4, u])
            W1[4, u] = 0.0
            edits.append({"tensor": "L0.W1", "index": [4, u], "old": old_v, "new": 0.0})
        desc = "Zero wall-blocker inputs on the 6 BFS wave neurons L0.W1[4, 0..5] (6 weights)"

    elif edit == "reverse_tiebreak":
        # Pointer neurons u=6..29 correspond to 4 directions (D=0, L=1, R=2, U=3) x 3 residues x 2 snapping units.
        # Neighbor residue buffer indices for residue k-1 (mod 3):
        # For each dir d in 0..3: neighbor buffer base = 15 + 5*d, residue slots = [base+2, base+0, base+1] for k=0,1,2.
        W1 = m["layers"][0]["W1"]
        dir_buf = [
            [17, 15, 16],  # dir 0 (D) for k=0,1,2
            [22, 20, 21],  # dir 1 (L)
            [27, 25, 26],  # dir 2 (R)
            [32, 30, 31],  # dir 3 (U)
        ]
        for d in range(4):
            for k in range(3):
                for pair in range(2):
                    u = 6 + d * 6 + k * 2 + pair
                    # Clear old suppressions (earlier directions i < d)
                    for earlier in range(d):
                        row = dir_buf[earlier][k]
                        old_v = float(W1[row, u])
                        W1[row, u] = 0.0
                        edits.append({"tensor": "L0.W1", "index": [row, u], "old": old_v, "new": 0.0})
                    # Set new suppressions (later directions i > d, giving U < R < L < D)
                    for later in range(d + 1, 4):
                        row = dir_buf[later][k]
                        old_v = float(W1[row, u])
                        W1[row, u] = -2.0
                        edits.append({"tensor": "L0.W1", "index": [row, u], "old": old_v, "new": -2.0})
        desc = "Reverse shortest-path tie-break priority D<L<R<U -> U<R<L<D in L0.W1 pointer neurons (72 weights)"

    else:
        raise ValueError(f"Unknown edit: {edit!r}")

    surgery_meta = {
        "edit_name": edit,
        "description": desc,
        "weights_modified": len(edits),
        "edits": edits,
    }
    return m, surgery_meta


def main() -> None:
    ap = argparse.ArgumentParser(description="Apply Section 8 weight-space surgery to maze and pack .wsp")
    ap.add_argument("maze_source", type=Path, help="Path to networks/maze.json or networks/maze.npz")
    ap.add_argument("--edit", required=True, choices=("reverse_origin", "wall_phase", "reverse_tiebreak"))
    ap.add_argument("-o", "--output", type=Path, required=True)
    args = ap.parse_args()

    model, src_meta = pk.load_source_model(args.maze_source)
    edited, surg_meta = apply_maze_surgery(model, args.edit)
    res = pk.pack_model_to_wsp(edited, args.output, source_meta=src_meta, surgery_meta=surg_meta)
    vf.verify_wsp(args.output)
    res["surgery"] = {
        "edit_name": surg_meta["edit_name"],
        "weights_modified": surg_meta["weights_modified"],
        "description": surg_meta["description"],
    }
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
