#!/usr/bin/env python3
"""Pack any LoopedWSP model (weights/networks/* or weights/more_networks/*) into SUBWSP1 v1 (.wsp).

Produces a 4 KiB-aligned binary container with O(1) CSR/CSC FP64 sparse descriptors
and a SHA-256-verified JSON manifest, matching Substrate's zero-JSON-in-assembly design.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import struct
import sys
from pathlib import Path
from typing import Any

import numpy as np

PAGE_SIZE = 4096
ALIGN_64 = 64
MAGIC = b"SUBWSP1\x00"
VERSION = 1
ENDIAN_TAG = 0x01020304

STORAGE_CSR = 0
STORAGE_CSC = 1
STORAGE_DENSE = 2

FLAG_GRID_5X5 = 1 << 0
HDR_FMT = "<8s2I7Q9Ii2Ii11I24I32s"
assert struct.calcsize(HDR_FMT) == 0x128


def align_up(n: int, alignment: int) -> int:
    return (n + alignment - 1) & ~(alignment - 1)


def canonicalize_f64(arr: np.ndarray) -> np.ndarray:
    a = np.ascontiguousarray(arr, dtype="<f8")
    return np.where(a == 0.0, 0.0, a)


def load_npz_array(z: np.lib.npyio.NpzFile, key: str) -> np.ndarray:
    if key in z:
        return canonicalize_f64(z[key])
    if key + ".shape" in z:
        shape = tuple(int(s) for s in z[key + ".shape"])
        a = np.zeros(math.prod(shape), dtype=np.float64)
        idx = z[key + ".idx"].astype(np.int64)
        if len(idx):
            a[idx] = np.asarray(z[key + ".val"], dtype=np.float64)
        return canonicalize_f64(a.reshape(shape))
    raise KeyError(f"Missing array {key!r} in npz")


def load_source_model(source: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load either networks/<name>.json+.npz or more_networks/<folder>/{network.json,weights.npz}."""
    if source.is_dir():
        cfg_path = source / "network.json"
        npz_path = source / "weights.npz"
        if not cfg_path.exists() or not npz_path.exists():
            raise FileNotFoundError(f"Expected network.json and weights.npz in {source}")
        family = "more_networks"
        model_name = source.name
    else:
        if source.suffix == ".json":
            cfg_path = source
            npz_path = source.with_suffix(".npz")
        elif source.suffix == ".npz":
            npz_path = source
            cfg_path = source.with_suffix(".json")
        else:
            cfg_path = Path(str(source) + ".json")
            npz_path = Path(str(source) + ".npz")
        if not cfg_path.exists() or not npz_path.exists():
            raise FileNotFoundError(f"Expected {cfg_path} and {npz_path}")
        family = "networks"
        model_name = cfg_path.stem

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    z = np.load(npz_path)

    if family == "networks":
        fields = list(cfg["fields"])
        embs = [load_npz_array(z, f"emb.{f}") for f in fields]
        d_model = int(embs[0].shape[1])
        pos_field = 1 if cfg.get("position_field", False) else 0
        mask_str = cfg["mask"]
        mask_mode = {"none": 0, "causal": 1, "prefix": 2}[mask_str]
        readout_mode = 0 if cfg["readout"] == "all" else 1
        max_tokens = int(cfg.get("max_tokens") or 0)
        max_new = 0 if cfg.get("max_new") is None else int(cfg["max_new"])
        end_id = -1 if cfg.get("end_id") is None else int(cfg["end_id"])
        out_tok = cfg.get("out_token")
        if out_tok is not None:
            out_tok_template = [int(x) for x in out_tok["template"]]
            out_tok_slot = int(out_tok["slot"])
        else:
            out_tok_template = []
            out_tok_slot = 0
        loop_rule = cfg["loops"]
        loop_n_mode = 1 if loop_rule.get("n", "input") == "call" else 0
        W_out = load_npz_array(z, "out.W")
        b_out = load_npz_array(z, "out.b").reshape(-1)
        layers = []
        for l_idx, head_pairs in enumerate(cfg["layers"]):
            heads = []
            q_off, v_off = 0, 0
            for dk, dv in head_pairs:
                heads.append(
                    {
                        "dk": int(dk),
                        "dv": int(dv),
                        "q_off": q_off,
                        "v_off": v_off,
                        "is_causal": 1 if mask_mode == 1 else 0,
                    }
                )
                q_off += int(dk)
                v_off += int(dv)
            W1 = load_npz_array(z, f"L{l_idx}.W1")
            b1 = load_npz_array(z, f"L{l_idx}.b1").reshape(-1)
            W2 = load_npz_array(z, f"L{l_idx}.W2")
            b2 = load_npz_array(z, f"L{l_idx}.b2").reshape(-1)
            layer_dict: dict[str, Any] = {
                "heads": heads,
                "sk": q_off,
                "sv": v_off,
                "d_ff": int(W1.shape[1]),
                "W1": W1,
                "b1": b1,
                "W2": W2,
                "b2": b2,
            }
            if heads:
                layer_dict["Wq"] = load_npz_array(z, f"L{l_idx}.Wq")
                layer_dict["Wk"] = load_npz_array(z, f"L{l_idx}.Wk")
                layer_dict["Wv"] = load_npz_array(z, f"L{l_idx}.Wv")
                layer_dict["Wo"] = load_npz_array(z, f"L{l_idx}.Wo")
            else:
                layer_dict["Wq"] = np.zeros((d_model, 0), dtype=np.float64)
                layer_dict["Wk"] = np.zeros((d_model, 0), dtype=np.float64)
                layer_dict["Wv"] = np.zeros((d_model, 0), dtype=np.float64)
                layer_dict["Wo"] = np.zeros((0, d_model), dtype=np.float64)
            layers.append(layer_dict)
        flags = FLAG_GRID_5X5 if model_name == "maze" else 0
        io_meta = cfg.get("io", {})
        alphabet = None
    else:
        fields = list(cfg["fields"])
        d_model = int(cfg["d_model"])
        embs = [load_npz_array(z, f"emb.{i}") for i in range(len(fields))]
        pos_field = 0
        mask_mode = 0  # per-head mask flags, no KV cache
        readout_mode = 0  # emit at every position
        max_tokens = 0
        max_new = 1
        end_id = -1
        out_tok_template = []
        out_tok_slot = 0
        loop_rule = cfg["loops"]
        loop_n_mode = 0
        W_out = load_npz_array(z, "out.W")
        b_out = load_npz_array(z, "out.b").reshape(-1)
        layers = []
        for l_idx, L_cfg in enumerate(cfg["layers"]):
            heads = []
            q_off, v_off = 0, 0
            for hd in L_cfg["heads"]:
                dk, dv = int(hd["dk"]), int(hd["dv"])
                heads.append(
                    {
                        "dk": dk,
                        "dv": dv,
                        "q_off": q_off,
                        "v_off": v_off,
                        "is_causal": 1 if hd["mask"] == "causal" else 0,
                    }
                )
                q_off += dk
                v_off += dv
            W1 = load_npz_array(z, f"L{l_idx}.W1")
            b1 = load_npz_array(z, f"L{l_idx}.b1").reshape(-1)
            W2 = load_npz_array(z, f"L{l_idx}.W2")
            b2 = load_npz_array(z, f"L{l_idx}.b2").reshape(-1)
            layer_dict = {
                "heads": heads,
                "sk": q_off,
                "sv": v_off,
                "d_ff": int(L_cfg["d_ff"]),
                "W1": W1,
                "b1": b1,
                "W2": W2,
                "b2": b2,
            }
            if heads:
                layer_dict["Wq"] = load_npz_array(z, f"L{l_idx}.Wq")
                layer_dict["Wk"] = load_npz_array(z, f"L{l_idx}.Wk")
                layer_dict["Wv"] = load_npz_array(z, f"L{l_idx}.Wv")
                layer_dict["Wo"] = load_npz_array(z, f"L{l_idx}.Wo")
            else:
                layer_dict["Wq"] = np.zeros((d_model, 0), dtype=np.float64)
                layer_dict["Wk"] = np.zeros((d_model, 0), dtype=np.float64)
                layer_dict["Wv"] = np.zeros((d_model, 0), dtype=np.float64)
                layer_dict["Wo"] = np.zeros((0, d_model), dtype=np.float64)
            layers.append(layer_dict)
        flags = 0
        io_meta = {}
        alphabet = list(cfg["alphabet"])

    model = {
        "name": model_name,
        "family": family,
        "d_model": d_model,
        "fields": fields,
        "embs": embs,
        "position_field": pos_field,
        "vocab_out": int(W_out.shape[1]),
        "readout_mode": readout_mode,
        "mask_mode": mask_mode,
        "max_tokens": max_tokens,
        "max_new": max_new,
        "end_id": end_id,
        "out_tok_template": out_tok_template,
        "out_tok_slot": out_tok_slot,
        "loop_const": int(loop_rule["const"]),
        "loop_lin": int(loop_rule["lin"]),
        "loop_div": int(loop_rule["div"]),
        "loop_log2": int(loop_rule["log2"]),
        "loop_n_mode": loop_n_mode,
        "flags": flags,
        "W_out": W_out,
        "b_out": b_out,
        "layers": layers,
        "io": io_meta,
        "alphabet": alphabet,
    }
    meta = {
        "source_cfg": cfg_path.name,
        "source_npz": npz_path.name,
        "source_cfg_sha256": hashlib.sha256(cfg_path.read_bytes()).hexdigest(),
        "source_npz_sha256": hashlib.sha256(npz_path.read_bytes()).hexdigest(),
    }
    return model, meta


class PayloadBuilder:
    def __init__(self) -> None:
        self.buf = bytearray()
        self.records: list[dict[str, Any]] = []

    def append_aligned(self, data: bytes) -> int:
        if not data:
            return 0
        pad = (-len(self.buf)) % ALIGN_64
        if pad:
            self.buf.extend(b"\x00" * pad)
        rel_off = len(self.buf)
        self.buf.extend(data)
        return rel_off

    def add_sparse_csr(self, name: str, arr: Any) -> dict[str, Any]:
        if isinstance(arr, dict) and arr.get("sparse_coo"):
            n_rows, n_cols = int(arr["shape"][0]), int(arr["shape"][1])
            rows = np.asarray(arr["rows"], dtype=np.int64)
            cols = np.asarray(arr["cols"], dtype=np.int64)
            vals = np.asarray(arr["vals"], dtype="<f8")
            vals = np.where(vals == 0.0, 0.0, vals)
            nz = vals != 0.0
            rows, cols, vals = rows[nz], cols[nz], vals[nz]
            if len(vals):
                order = np.lexsort((cols, rows))
                rows, cols, vals = rows[order], cols[order], vals[order]
            cols_u = np.ascontiguousarray(cols, dtype="<u4")
            vals_f = np.ascontiguousarray(vals, dtype="<f8")
            counts = np.bincount(rows, minlength=n_rows) if n_rows > 0 else np.zeros(0, dtype=np.int64)
            ptr = np.zeros(n_rows + 1, dtype="<u4")
            if n_rows > 0:
                ptr[1:] = np.cumsum(counts, dtype=np.uint32)
            nnz = int(len(vals_f))
            ptr_rel = self.append_aligned(ptr.tobytes()) if n_rows > 0 else -1
            idx_rel = self.append_aligned(cols_u.tobytes()) if nnz > 0 else -1
            val_rel = self.append_aligned(vals_f.tobytes()) if nnz > 0 else -1
            h = hashlib.sha256()
            h.update(struct.pack("<III", STORAGE_CSR, n_rows, n_cols))
            if n_rows > 0:
                h.update(ptr.tobytes())
            if nnz > 0:
                h.update(cols_u.tobytes())
                h.update(vals_f.tobytes())
            rec = {
                "name": name,
                "storage": STORAGE_CSR,
                "n_rows": n_rows,
                "n_cols": n_cols,
                "nnz": nnz,
                "ptr_rel": ptr_rel,
                "idx_rel": idx_rel,
                "val_rel": val_rel,
                "sha256": h.hexdigest(),
                "hash_mode": "sparse",
            }
            self.records.append(rec)
            return rec
        arr = canonicalize_f64(arr)
        assert arr.ndim == 2
        n_rows, n_cols = int(arr.shape[0]), int(arr.shape[1])
        nz_r, nz_c = np.nonzero(arr)
        # np.nonzero returns row-major sorted (r, c), so c is strictly ascending per row.
        vals = np.ascontiguousarray(arr[nz_r, nz_c], dtype="<f8")
        cols = np.ascontiguousarray(nz_c, dtype="<u4")
        counts = np.bincount(nz_r, minlength=n_rows) if n_rows > 0 else np.zeros(0, dtype=np.int64)
        ptr = np.zeros(n_rows + 1, dtype="<u4")
        if n_rows > 0:
            ptr[1:] = np.cumsum(counts, dtype=np.uint32)
        nnz = int(len(vals))
        ptr_rel = self.append_aligned(ptr.tobytes()) if n_rows > 0 else -1
        idx_rel = self.append_aligned(cols.tobytes()) if nnz > 0 else -1
        val_rel = self.append_aligned(vals.tobytes()) if nnz > 0 else -1
        rec = {
            "name": name,
            "storage": STORAGE_CSR,
            "n_rows": n_rows,
            "n_cols": n_cols,
            "nnz": nnz,
            "ptr_rel": ptr_rel,
            "idx_rel": idx_rel,
            "val_rel": val_rel,
            "sha256": hashlib.sha256(arr.astype("<f8", copy=False).tobytes()).hexdigest(),
        }
        self.records.append(rec)
        return rec

    def add_sparse_csc(self, name: str, arr: Any) -> dict[str, Any]:
        if isinstance(arr, dict) and arr.get("sparse_coo"):
            n_rows, n_cols = int(arr["shape"][0]), int(arr["shape"][1])
            rows = np.asarray(arr["rows"], dtype=np.int64)
            cols = np.asarray(arr["cols"], dtype=np.int64)
            vals = np.asarray(arr["vals"], dtype="<f8")
            vals = np.where(vals == 0.0, 0.0, vals)
            nz = vals != 0.0
            rows, cols, vals = rows[nz], cols[nz], vals[nz]
            if len(vals):
                order = np.lexsort((rows, cols))
                rows, cols, vals = rows[order], cols[order], vals[order]
            rows_u = np.ascontiguousarray(rows, dtype="<u4")
            vals_f = np.ascontiguousarray(vals, dtype="<f8")
            counts = np.bincount(cols, minlength=n_cols) if n_cols > 0 else np.zeros(0, dtype=np.int64)
            ptr = np.zeros(n_cols + 1, dtype="<u4")
            if n_cols > 0:
                ptr[1:] = np.cumsum(counts, dtype=np.uint32)
            nnz = int(len(vals_f))
            ptr_rel = self.append_aligned(ptr.tobytes()) if n_cols > 0 else -1
            idx_rel = self.append_aligned(rows_u.tobytes()) if nnz > 0 else -1
            val_rel = self.append_aligned(vals_f.tobytes()) if nnz > 0 else -1
            h = hashlib.sha256()
            h.update(struct.pack("<III", STORAGE_CSC, n_rows, n_cols))
            if n_cols > 0:
                h.update(ptr.tobytes())
            if nnz > 0:
                h.update(rows_u.tobytes())
                h.update(vals_f.tobytes())
            rec = {
                "name": name,
                "storage": STORAGE_CSC,
                "n_rows": n_rows,
                "n_cols": n_cols,
                "nnz": nnz,
                "ptr_rel": ptr_rel,
                "idx_rel": idx_rel,
                "val_rel": val_rel,
                "sha256": h.hexdigest(),
                "hash_mode": "sparse",
            }
            self.records.append(rec)
            return rec
        arr = canonicalize_f64(arr)
        assert arr.ndim == 2
        n_rows, n_cols = int(arr.shape[0]), int(arr.shape[1])
        nz_c, nz_r = np.nonzero(arr.T)
        # arr.T nonzero gives column-major sorted (c, r), so r is strictly ascending per col.
        vals = np.ascontiguousarray(arr[nz_r, nz_c], dtype="<f8")
        rows = np.ascontiguousarray(nz_r, dtype="<u4")
        counts = np.bincount(nz_c, minlength=n_cols) if n_cols > 0 else np.zeros(0, dtype=np.int64)
        ptr = np.zeros(n_cols + 1, dtype="<u4")
        if n_cols > 0:
            ptr[1:] = np.cumsum(counts, dtype=np.uint32)
        nnz = int(len(vals))
        ptr_rel = self.append_aligned(ptr.tobytes()) if n_cols > 0 else -1
        idx_rel = self.append_aligned(rows.tobytes()) if nnz > 0 else -1
        val_rel = self.append_aligned(vals.tobytes()) if nnz > 0 else -1
        rec = {
            "name": name,
            "storage": STORAGE_CSC,
            "n_rows": n_rows,
            "n_cols": n_cols,
            "nnz": nnz,
            "ptr_rel": ptr_rel,
            "idx_rel": idx_rel,
            "val_rel": val_rel,
            "sha256": hashlib.sha256(arr.astype("<f8", copy=False).tobytes()).hexdigest(),
        }
        self.records.append(rec)
        return rec

    def add_dense_vec(self, name: str, vec: np.ndarray) -> dict[str, Any]:
        vec = canonicalize_f64(vec.reshape(-1))
        n_cols = int(vec.shape[0])
        nnz = int(np.count_nonzero(vec))
        val_rel = self.append_aligned(vec.tobytes()) if n_cols > 0 else -1
        rec = {
            "name": name,
            "storage": STORAGE_DENSE,
            "n_rows": 1 if n_cols > 0 else 0,
            "n_cols": n_cols,
            "nnz": nnz,
            "ptr_rel": -1,
            "idx_rel": -1,
            "val_rel": val_rel,
            "sha256": hashlib.sha256(vec.tobytes()).hexdigest(),
        }
        self.records.append(rec)
        return rec


def pack_mat_desc(rec: dict[str, Any], payload_offset: int) -> bytes:
    ptr_off = 0 if rec["ptr_rel"] < 0 else payload_offset + rec["ptr_rel"]
    idx_off = 0 if rec["idx_rel"] < 0 else payload_offset + rec["idx_rel"]
    val_off = 0 if rec["val_rel"] < 0 else payload_offset + rec["val_rel"]
    return struct.pack(
        "<QQQIIIIQ",
        ptr_off,
        idx_off,
        val_off,
        rec["n_rows"],
        rec["n_cols"],
        rec["nnz"],
        rec["storage"],
        0,
    )


def pack_model_to_wsp(
    model: dict[str, Any],
    out_path: Path,
    source_meta: dict[str, Any] | None = None,
    surgery_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    d_model = int(model["d_model"])
    layers = model["layers"]
    n_layers = len(layers)
    embs = model["embs"]
    n_fields = len(embs)
    pos_field = int(model["position_field"])
    n_in_fields = n_fields - pos_field
    if n_in_fields < 1:
        raise ValueError("Model must have at least 1 input field")

    out_tok_template = list(model["out_tok_template"])
    if len(out_tok_template) > 24:
        raise ValueError(f"out_tok_template length {len(out_tok_template)} exceeds 24")

    pb = PayloadBuilder()
    emb_recs = [pb.add_sparse_csr(f"emb.{i}", e) for i, e in enumerate(embs)]
    w_out_rec = pb.add_sparse_csc("out.W", model["W_out"])
    b_out_rec = pb.add_dense_vec("out.b", model["b_out"])

    layer_recs = []
    all_heads = []
    max_d_ff = 0
    max_sk = 0
    max_sv = 0
    for l_idx, L in enumerate(layers):
        head_start = len(all_heads)
        for hd in L["heads"]:
            all_heads.append(hd)
        max_d_ff = max(max_d_ff, int(L["d_ff"]))
        max_sk = max(max_sk, int(L["sk"]))
        max_sv = max(max_sv, int(L["sv"]))
        layer_recs.append(
            {
                "n_heads": len(L["heads"]),
                "head_start": head_start,
                "sk": int(L["sk"]),
                "sv": int(L["sv"]),
                "d_ff": int(L["d_ff"]),
                "Wq": pb.add_sparse_csc(f"L{l_idx}.Wq", L["Wq"]),
                "Wk": pb.add_sparse_csc(f"L{l_idx}.Wk", L["Wk"]),
                "Wv": pb.add_sparse_csc(f"L{l_idx}.Wv", L["Wv"]),
                "Wo": pb.add_sparse_csc(f"L{l_idx}.Wo", L["Wo"]),
                "W1": pb.add_sparse_csc(f"L{l_idx}.W1", L["W1"]),
                "b1": pb.add_dense_vec(f"L{l_idx}.b1", L["b1"]),
                "W2": pb.add_sparse_csr(f"L{l_idx}.W2", L["W2"]),
                "b2": pb.add_dense_vec(f"L{l_idx}.b2", L["b2"]),
            }
        )

    total_heads = len(all_heads)
    bindex_length = n_fields * 48 + 96 + n_layers * 416 + total_heads * 32

    # Build JSON manifest (Section 1)
    manifest_obj: dict[str, Any] = {
        "format": "SUBWSP1",
        "version": VERSION,
        "name": model["name"],
        "family": model["family"],
        "hparams": {
            "d_model": d_model,
            "n_layers": n_layers,
            "n_fields": n_fields,
            "n_in_fields": n_in_fields,
            "position_field": pos_field,
            "fields": model["fields"],
            "vocab_out": int(model["vocab_out"]),
            "readout_mode": int(model["readout_mode"]),
            "mask_mode": int(model["mask_mode"]),
            "max_tokens": int(model["max_tokens"]),
            "max_new": int(model["max_new"]),
            "end_id": int(model["end_id"]),
            "out_tok_template": out_tok_template,
            "out_tok_slot": int(model["out_tok_slot"]),
            "loops": {
                "const": int(model["loop_const"]),
                "lin": int(model["loop_lin"]),
                "div": int(model["loop_div"]),
                "log2": int(model["loop_log2"]),
                "n_mode": int(model["loop_n_mode"]),
            },
            "total_heads": total_heads,
            "max_d_ff": max_d_ff,
            "max_sk": max_sk,
            "max_sv": max_sv,
            "flags": int(model["flags"]),
        },
        "io": model.get("io", {}),
        "alphabet": model.get("alphabet"),
        "source": source_meta or {},
        "surgery": surgery_meta,
        "tensors": [
            {
                "name": r["name"],
                "storage": r["storage"],
                "shape": [r["n_rows"], r["n_cols"]],
                "nnz": r["nnz"],
                "sha256": r["sha256"],
                **({"hash_mode": r["hash_mode"]} if "hash_mode" in r else {}),
            }
            for r in pb.records
        ],
    }

    manifest_bytes = json.dumps(manifest_obj, separators=(",", ":"), sort_keys=True).encode("utf-8")
    manifest_sha256 = hashlib.sha256(manifest_bytes).digest()

    manifest_offset = PAGE_SIZE
    manifest_length = len(manifest_bytes)
    bindex_offset = align_up(manifest_offset + manifest_length, PAGE_SIZE)
    payload_offset = align_up(bindex_offset + bindex_length, PAGE_SIZE)
    payload_length = align_up(max(len(pb.buf), 1), PAGE_SIZE)
    file_size = payload_offset + payload_length

    # Section 0: 4096 B Header
    hdr = bytearray(PAGE_SIZE)
    tmpl_padded = out_tok_template + [0] * (24 - len(out_tok_template))
    struct.pack_into(
        HDR_FMT,
        hdr,
        0,
        MAGIC,
        VERSION,
        ENDIAN_TAG,
        file_size,
        manifest_offset,
        manifest_length,
        bindex_offset,
        bindex_length,
        payload_offset,
        payload_length,
        d_model,
        n_layers,
        n_fields,
        pos_field,
        int(model["vocab_out"]),
        int(model["readout_mode"]),
        int(model["mask_mode"]),
        int(model["max_tokens"]),
        int(model["max_new"]),
        int(model["end_id"]),
        len(out_tok_template),
        int(model["out_tok_slot"]),
        int(model["loop_const"]),
        int(model["loop_lin"]),
        int(model["loop_div"]),
        int(model["loop_log2"]),
        int(model["loop_n_mode"]),
        total_heads,
        max_d_ff,
        max_sk,
        max_sv,
        int(model["flags"]),
        n_in_fields,
        0,
        *tmpl_padded,
        manifest_sha256,
    )

    # Section 2: Binary Descriptor Table
    bindex = bytearray()
    for r in emb_recs:
        bindex.extend(pack_mat_desc(r, payload_offset))
    bindex.extend(pack_mat_desc(w_out_rec, payload_offset))
    bindex.extend(pack_mat_desc(b_out_rec, payload_offset))
    for lr in layer_recs:
        bindex.extend(
            struct.pack(
                "<IIIIII",
                lr["n_heads"],
                lr["head_start"],
                lr["sk"],
                lr["sv"],
                lr["d_ff"],
                0,
            )
        )
        for key in ("Wq", "Wk", "Wv", "Wo", "W1", "b1", "W2", "b2"):
            bindex.extend(pack_mat_desc(lr[key], payload_offset))
        bindex.extend(b"\x00" * 8)  # pad to 416 B
    for hd in all_heads:
        bindex.extend(
            struct.pack(
                "<IIIIIId",
                hd["dk"],
                hd["dv"],
                hd["q_off"],
                hd["v_off"],
                hd["is_causal"],
                0,
                1.0 / math.sqrt(float(hd["dk"])),
            )
        )
    assert len(bindex) == bindex_length, f"{len(bindex)} != {bindex_length}"

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        f.write(hdr)
        f.write(manifest_bytes)
        f.write(b"\x00" * (bindex_offset - (manifest_offset + manifest_length)))
        f.write(bindex)
        f.write(b"\x00" * (payload_offset - (bindex_offset + bindex_length)))
        f.write(pb.buf)
        f.write(b"\x00" * (payload_length - len(pb.buf)))

    total_nnz = sum(r["nnz"] for r in pb.records)
    return {
        "out_path": str(out_path),
        "name": model["name"],
        "family": model["family"],
        "file_size": file_size,
        "d_model": d_model,
        "n_layers": n_layers,
        "total_heads": total_heads,
        "total_nnz": total_nnz,
        "sha256": hashlib.sha256(out_path.read_bytes()).hexdigest(),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Pack a LoopedWSP model into SUBWSP1 v1 (.wsp)")
    ap.add_argument("source", type=Path, help="Path to networks/<name>.json|.npz or more_networks/<folder>")
    ap.add_argument("-o", "--output", type=Path, required=True, help="Destination .wsp file")
    args = ap.parse_args()
    model, meta = load_source_model(args.source)
    summary = pack_model_to_wsp(model, args.output, source_meta=meta)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
