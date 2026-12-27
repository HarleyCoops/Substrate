#!/usr/bin/env python3
"""Independent verifier for SUBWSP1 v1 (.wsp) sparse looped-transformer stores.

Validates header invariants, 4 KiB section alignment, manifest SHA-256, O(1) binary
descriptors, sparse CSR/CSC index bounds & strict ascending order, and (optionally)
bit-for-bit FP64 equivalence against the original LoopedWSP .npz/.json source.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import struct
import sys
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import pack as pk  # noqa: E402


HDR_FMT = pk.HDR_FMT


def parse_header(data: bytes) -> dict[str, Any]:
    if len(data) < pk.PAGE_SIZE:
        raise ValueError(f"File too small: {len(data)} < {pk.PAGE_SIZE}")
    if len(data) % pk.PAGE_SIZE != 0:
        raise ValueError(f"File size {len(data)} not a multiple of {pk.PAGE_SIZE}")
    vals = struct.unpack_from(HDR_FMT, data, 0)
    magic = vals[0]
    if magic != pk.MAGIC:
        raise ValueError(f"Bad magic: {magic!r}")
    if vals[1] != pk.VERSION:
        raise ValueError(f"Unsupported version: {vals[1]}")
    if vals[2] != pk.ENDIAN_TAG:
        raise ValueError(f"Bad endian_tag: {vals[2]:#x}")
    hdr = {
        "file_size": vals[3],
        "manifest_offset": vals[4],
        "manifest_length": vals[5],
        "bindex_offset": vals[6],
        "bindex_length": vals[7],
        "payload_offset": vals[8],
        "payload_length": vals[9],
        "d_model": vals[10],
        "n_layers": vals[11],
        "n_fields": vals[12],
        "position_field": vals[13],
        "vocab_out": vals[14],
        "readout_mode": vals[15],
        "mask_mode": vals[16],
        "max_tokens": vals[17],
        "max_new": vals[18],
        "end_id": vals[19],
        "out_tok_n_fields": vals[20],
        "out_tok_slot": vals[21],
        "loop_const": vals[22],
        "loop_lin": vals[23],
        "loop_div": vals[24],
        "loop_log2": vals[25],
        "loop_n_mode": vals[26],
        "total_heads": vals[27],
        "max_d_ff": vals[28],
        "max_sk": vals[29],
        "max_sv": vals[30],
        "flags": vals[31],
        "n_in_fields": vals[32],
        "out_tok_template": list(vals[34:58])[: vals[20]],
        "manifest_sha256": vals[58],
    }
    if hdr["file_size"] != len(data):
        raise ValueError(f"Header file_size {hdr['file_size']} != actual {len(data)}")
    if hdr["manifest_offset"] != pk.PAGE_SIZE:
        raise ValueError("manifest_offset must be 4096")
    for k in ("bindex_offset", "payload_offset", "payload_length"):
        if hdr[k] % pk.PAGE_SIZE != 0:
            raise ValueError(f"{k} not 4 KiB aligned")
    if hdr["manifest_offset"] + hdr["manifest_length"] > hdr["bindex_offset"]:
        raise ValueError("manifest overlaps bindex")
    if hdr["bindex_offset"] + hdr["bindex_length"] > hdr["payload_offset"]:
        raise ValueError("bindex overlaps payload")
    if hdr["payload_offset"] + hdr["payload_length"] != hdr["file_size"]:
        raise ValueError("payload_offset + payload_length != file_size")
    expected_bindex = (
        hdr["n_fields"] * 48 + 96 + hdr["n_layers"] * 416 + hdr["total_heads"] * 32
    )
    if hdr["bindex_length"] != expected_bindex:
        raise ValueError(f"bindex_length {hdr['bindex_length']} != expected {expected_bindex}")
    if hdr["loop_div"] < 1:
        raise ValueError("loop_div must be >= 1")
    return hdr


def decode_mat(
    data: bytes,
    off: int,
    payload_start: int,
    payload_end: int,
    sparse_only: bool = False,
) -> tuple[np.ndarray | None, dict[str, Any]]:
    ptr_off, idx_off, val_off, n_rows, n_cols, nnz, storage, reserved = struct.unpack_from(
        "<QQQIIIIQ", data, off
    )
    if reserved != 0:
        raise ValueError("Non-zero reserved field in wsp_mat_t")
    if storage == pk.STORAGE_DENSE:
        if ptr_off != 0 or idx_off != 0:
            raise ValueError("Dense vector must have ptr_off=0, idx_off=0")
        if n_cols == 0:
            return np.zeros(0, dtype=np.float64), {"nnz": 0, "storage": storage}
        if val_off < payload_start or val_off + n_cols * 8 > payload_end or val_off % 64 != 0:
            raise ValueError(f"Dense val_off out of bounds or unaligned: {val_off}")
        vec = np.frombuffer(data, dtype="<f8", count=n_cols, offset=val_off).copy()
        actual_nnz = int(np.count_nonzero(vec))
        if actual_nnz != nnz:
            raise ValueError(f"Dense nnz mismatch: header={nnz}, actual={actual_nnz}")
        return vec, {"nnz": nnz, "storage": storage}

    if storage not in (pk.STORAGE_CSR, pk.STORAGE_CSC):
        raise ValueError(f"Invalid storage mode {storage}")
    n_groups = n_rows if storage == pk.STORAGE_CSR else n_cols
    n_inner = n_cols if storage == pk.STORAGE_CSR else n_rows

    if n_groups == 0:
        if ptr_off != 0 or nnz != 0:
            raise ValueError("Zero-group sparse matrix must have ptr_off=0 and nnz=0")
        h = hashlib.sha256(struct.pack("<III", storage, n_rows, n_cols)).hexdigest()
        return (None if sparse_only else np.zeros((n_rows, n_cols), dtype=np.float64)), {
            "nnz": 0, "storage": storage, "sparse_sha256": h, "shape": (n_rows, n_cols)
        }

    ptr_bytes = (n_groups + 1) * 4
    if ptr_off < payload_start or ptr_off + ptr_bytes > payload_end or ptr_off % 64 != 0:
        raise ValueError(f"ptr_off out of bounds or unaligned: {ptr_off}")
    ptr = np.frombuffer(data, dtype="<u4", count=n_groups + 1, offset=ptr_off)
    if int(ptr[0]) != 0 or int(ptr[-1]) != nnz:
        raise ValueError(f"Bad ptr endpoints: ptr[0]={ptr[0]}, ptr[-1]={ptr[-1]}, nnz={nnz}")
    if np.any(ptr[1:] < ptr[:-1]):
        raise ValueError("Non-monotonic CSR/CSC ptr array")

    if nnz == 0:
        if idx_off != 0 or val_off != 0:
            raise ValueError("Empty sparse matrix must have idx_off=0, val_off=0")
        h = hashlib.sha256()
        h.update(struct.pack("<III", storage, n_rows, n_cols))
        h.update(ptr.tobytes())
        return (None if sparse_only else np.zeros((n_rows, n_cols), dtype=np.float64)), {
            "nnz": 0, "storage": storage, "sparse_sha256": h.hexdigest(), "shape": (n_rows, n_cols)
        }

    if idx_off < payload_start or idx_off + nnz * 4 > payload_end or idx_off % 64 != 0:
        raise ValueError(f"idx_off out of bounds or unaligned: {idx_off}")
    if val_off < payload_start or val_off + nnz * 8 > payload_end or val_off % 64 != 0:
        raise ValueError(f"val_off out of bounds or unaligned: {val_off}")

    idx = np.frombuffer(data, dtype="<u4", count=nnz, offset=idx_off)
    vals = np.frombuffer(data, dtype="<f8", count=nnz, offset=val_off)
    if int(idx.max()) >= n_inner:
        raise ValueError(f"Sparse index {int(idx.max())} >= inner dim {n_inner}")

    h = hashlib.sha256()
    h.update(struct.pack("<III", storage, n_rows, n_cols))
    h.update(ptr.tobytes())
    h.update(idx.tobytes())
    h.update(vals.tobytes())
    sparse_sha = h.hexdigest()

    out = None if sparse_only else np.zeros((n_rows, n_cols), dtype=np.float64)
    for g in range(n_groups):
        a, b = int(ptr[g]), int(ptr[g + 1])
        if a < b:
            sub_idx = idx[a:b]
            if b - a > 1 and np.any(sub_idx[1:] <= sub_idx[:-1]):
                raise ValueError(f"Non-strictly-ascending indices in group {g}")
            if out is not None:
                if storage == pk.STORAGE_CSR:
                    out[g, sub_idx] = vals[a:b]
                else:
                    out[sub_idx, g] = vals[a:b]
    return out, {"nnz": nnz, "storage": storage, "sparse_sha256": sparse_sha, "shape": (n_rows, n_cols)}


def verify_wsp(wsp_path: Path, source_path: Path | None = None) -> dict[str, Any]:
    data = wsp_path.read_bytes()
    hdr = parse_header(data)

    m_off = hdr["manifest_offset"]
    m_len = hdr["manifest_length"]
    manifest_bytes = data[m_off : m_off + m_len]
    if hashlib.sha256(manifest_bytes).digest() != hdr["manifest_sha256"]:
        raise ValueError("Manifest SHA-256 mismatch")
    manifest = json.loads(manifest_bytes.decode("utf-8"))

    p_start = hdr["payload_offset"]
    p_end = p_start + hdr["payload_length"]
    cur = hdr["bindex_offset"]

    hash_modes = {t["name"]: t.get("hash_mode", "dense") for t in manifest["tensors"]}
    decoded: dict[str, np.ndarray | None] = {}
    meta_map: dict[str, dict[str, Any]] = {}
    for i in range(hdr["n_fields"]):
        tname = f"emb.{i}"
        arr, m = decode_mat(data, cur, p_start, p_end, sparse_only=(hash_modes.get(tname) == "sparse"))
        width = m["shape"][1] if arr is None else arr.shape[1]
        if width != hdr["d_model"]:
            raise ValueError(f"{tname} width {width} != d_model {hdr['d_model']}")
        decoded[tname] = arr
        meta_map[tname] = m
        cur += 48

    decoded["out.W"], meta_map["out.W"] = decode_mat(
        data, cur, p_start, p_end, sparse_only=(hash_modes.get("out.W") == "sparse")
    )
    cur += 48
    decoded["out.b"], meta_map["out.b"] = decode_mat(data, cur, p_start, p_end)
    cur += 48

    heads_total_check = 0
    for l_idx in range(hdr["n_layers"]):
        n_heads, head_start, sk, sv, d_ff, res = struct.unpack_from("<IIIIII", data, cur)
        if res != 0 or head_start != heads_total_check:
            raise ValueError(f"Bad layer {l_idx} header")
        heads_total_check += n_heads
        cur += 24
        for key in ("Wq", "Wk", "Wv", "Wo", "W1", "b1", "W2", "b2"):
            tname = f"L{l_idx}.{key}"
            arr, m = decode_mat(
                data, cur, p_start, p_end, sparse_only=(hash_modes.get(tname) == "sparse")
            )
            decoded[tname] = arr
            meta_map[tname] = m
            cur += 48
        cur += 8  # pad

    if heads_total_check != hdr["total_heads"]:
        raise ValueError("total_heads mismatch")

    for h_idx in range(hdr["total_heads"]):
        dk, dv, q_off, v_off, is_causal, res, inv_sqrt = struct.unpack_from("<IIIIIId", data, cur)
        if res != 0 or dk == 0 or dv == 0 or is_causal not in (0, 1):
            raise ValueError(f"Bad head descriptor {h_idx}")
        if abs(inv_sqrt - 1.0 / math.sqrt(float(dk))) > 1e-15:
            raise ValueError(f"Bad inv_sqrt_dk on head {h_idx}")
        cur += 32

    assert cur == hdr["bindex_offset"] + hdr["bindex_length"]

    # Verify every tensor SHA-256 in manifest
    for t_entry in manifest["tensors"]:
        tname = t_entry["name"]
        if t_entry.get("hash_mode") == "sparse":
            actual_sha = meta_map[tname]["sparse_sha256"]
        else:
            arr = decoded[tname]
            assert arr is not None
            actual_sha = hashlib.sha256(arr.astype("<f8", copy=False).tobytes()).hexdigest()
        if actual_sha != t_entry["sha256"]:
            raise ValueError(f"Tensor SHA-256 mismatch on {tname}")

    # Optionally compare bit-for-bit against source npz
    if source_path is not None:
        src_model, _ = pk.load_source_model(source_path)
        for i, e in enumerate(src_model["embs"]):
            if not np.array_equal(decoded[f"emb.{i}"], e):
                raise ValueError(f"Source mismatch on emb.{i}")
        if not np.array_equal(decoded["out.W"], src_model["W_out"]):
            raise ValueError("Source mismatch on out.W")
        if not np.array_equal(decoded["out.b"], src_model["b_out"]):
            raise ValueError("Source mismatch on out.b")
        for l_idx, L in enumerate(src_model["layers"]):
            for key in ("Wq", "Wk", "Wv", "Wo", "W1", "b1", "W2", "b2"):
                if not np.array_equal(decoded[f"L{l_idx}.{key}"], L[key]):
                    raise ValueError(f"Source mismatch on L{l_idx}.{key}")

    return {
        "status": "ok",
        "path": str(wsp_path),
        "name": manifest["name"],
        "file_size": hdr["file_size"],
        "tensors_verified": len(manifest["tensors"]),
        "source_verified": source_path is not None,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Verify a SUBWSP1 v1 (.wsp) store")
    ap.add_argument("wsp", type=Path, help="Path to .wsp file")
    ap.add_argument("--source", type=Path, default=None, help="Optional source model to cross-check bit-for-bit")
    args = ap.parse_args()
    res = verify_wsp(args.wsp, args.source)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
