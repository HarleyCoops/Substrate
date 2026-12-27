"""Analytical Weight-Space Programming compilers for Dakota1890 (Riggs 1890)."""
from __future__ import annotations

from typing import Any


def finalize_layer_metadata(model: dict[str, Any]) -> dict[str, Any]:
    """Populate `family`, per-layer `sk`/`sv`/`d_ff`, and per-head `q_off`/`v_off` for store/pack.py."""
    model.setdefault("family", model.get("source_family", "dakota_wsp"))
    for L in model["layers"]:
        q_off = 0
        v_off = 0
        for hd in L["heads"]:
            hd["q_off"] = q_off
            hd["v_off"] = v_off
            q_off += int(hd["dk"])
            v_off += int(hd["dv"])
        L["sk"] = q_off
        L["sv"] = v_off
        L["d_ff"] = int(L["W1"].shape[1])
    return model
