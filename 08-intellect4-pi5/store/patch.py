#!/usr/bin/env python3
"""SUBPATCH1 v1 (.subp) packer, verifier, inspector, and NumPy reference overlay.

Implements the binary contract in store/PATCH_FORMAT.md for applying FP32 low-rank
null-space weight edits (Delta W = alpha * U^T @ V in row-major factor storage, i.e.
y += alpha * sum_k <V[k], h> * U[k]) and learned-router bias nudges on top of an
immutable SUBI4ST v1 store.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import struct
import sys
from pathlib import Path
from typing import Any

import numpy as np

SUBP_MAGIC = b"SUBP1\x00\x00\x00"
SUBP_VERSION = 1
SUBP_ENDIAN_TAG = 0x01020304
SUBP_HDR_SIZE = 128
SUBP_REC_SIZE = 64
SUBP_ALIGN = 64
SUBP_FLAG_BIND_SHA256 = 1

SITE_SHARED_DOWN = 1
SITE_ROUTED_DOWN = 2
SITE_ROUTER_BIAS = 3

SITE_NAMES = {
    SITE_SHARED_DOWN: "SITE_SHARED_DOWN",
    SITE_ROUTED_DOWN: "SITE_ROUTED_DOWN",
    SITE_ROUTER_BIAS: "SITE_ROUTER_BIAS",
}


def _align64(n: int) -> int:
    return (n + (SUBP_ALIGN - 1)) & ~(SUBP_ALIGN - 1)


@dataclasses.dataclass
class PatchRecord:
    site_type: int
    layer: int
    expert: int
    v: np.ndarray  # shape [rank, d_in], float32
    u: np.ndarray | None = None  # shape [rank, d_out], float32 (None for SITE_ROUTER_BIAS)
    alpha: float = 1.0
    record_flags: int = 0

    def normalized(self) -> "PatchRecord":
        v_arr = np.asarray(self.v, dtype=np.float32)
        if v_arr.ndim == 1:
            v_arr = v_arr.reshape(1, -1)
        if v_arr.ndim != 2 or v_arr.shape[0] < 1 or v_arr.shape[1] < 1:
            raise ValueError(f"Invalid V shape {v_arr.shape}")
        if not np.all(np.isfinite(v_arr)):
            raise ValueError("Non-finite values in V")
        if not np.isfinite(self.alpha):
            raise ValueError("Non-finite alpha")

        if self.site_type == SITE_ROUTER_BIAS:
            if self.expert != -1:
                raise ValueError("SITE_ROUTER_BIAS requires expert == -1")
            if v_arr.shape[0] != 1:
                raise ValueError("SITE_ROUTER_BIAS requires rank == 1")
            u_arr = None
        elif self.site_type in (SITE_SHARED_DOWN, SITE_ROUTED_DOWN):
            if self.site_type == SITE_SHARED_DOWN and self.expert != -1:
                raise ValueError("SITE_SHARED_DOWN requires expert == -1")
            if self.site_type == SITE_ROUTED_DOWN and self.expert < 0:
                raise ValueError("SITE_ROUTED_DOWN requires expert >= 0")
            if self.u is None:
                raise ValueError("U matrix required for low-rank FFN patch")
            u_arr = np.asarray(self.u, dtype=np.float32)
            if u_arr.ndim == 1:
                u_arr = u_arr.reshape(1, -1)
            if u_arr.ndim != 2 or u_arr.shape[0] != v_arr.shape[0] or u_arr.shape[1] < 1:
                raise ValueError(f"Incompatible U shape {u_arr.shape} for V shape {v_arr.shape}")
            if not np.all(np.isfinite(u_arr)):
                raise ValueError("Non-finite values in U")
            u_arr = np.ascontiguousarray(u_arr, dtype="<f4")
        else:
            raise ValueError(f"Unknown site_type {self.site_type}")

        return PatchRecord(
            site_type=int(self.site_type),
            layer=int(self.layer),
            expert=int(self.expert),
            v=np.ascontiguousarray(v_arr, dtype="<f4"),
            u=u_arr,
            alpha=float(self.alpha),
            record_flags=int(self.record_flags),
        )

    @property
    def rank(self) -> int:
        return int(self.v.shape[0])

    @property
    def d_in(self) -> int:
        return int(self.v.shape[1])

    @property
    def d_out(self) -> int:
        return 0 if self.u is None else int(self.u.shape[1])


def read_store_binding(store_path: Path | str) -> dict[str, Any]:
    """Read the 4 KiB SUBI4ST Section 0 header without scanning the full store."""
    p = Path(store_path)
    with p.open("rb") as f:
        hdr = f.read(4096)
    if len(hdr) < 4096 or hdr[:8] != b"SUBI4ST\x00":
        raise ValueError(f"{p} is not a valid SUBI4ST v1 store")
    ver, endian = struct.unpack_from("<II", hdr, 0x08)
    if ver != 1 or endian != 0x01020304:
        raise ValueError(f"Unsupported SUBI4ST version/endian in {p}")
    n_layers, n_embd, vocab_size = struct.unpack_from("<III", hdr, 0x058)
    moe_inter, n_shared_exp, n_routed_exp, n_exp_used, n_hash_layers = struct.unpack_from(
        "<IIIII", hdr, 0x08C
    )
    manifest_sha256 = hdr[0x100:0x120]
    return {
        "n_layers": int(n_layers),
        "n_embd": int(n_embd),
        "vocab_size": int(vocab_size),
        "moe_inter": int(moe_inter),
        "n_shared_experts": int(n_shared_exp),
        "n_routed_experts": int(n_routed_exp),
        "n_expert_used": int(n_exp_used),
        "n_hash_layers": int(n_hash_layers),
        "manifest_sha256": manifest_sha256,
        "manifest_sha256_hex": manifest_sha256.hex(),
    }


def pack_subpatch(
    out_path: Path | str,
    records: list[PatchRecord],
    *,
    store_path: Path | str | None = None,
    hparams: dict[str, Any] | None = None,
    bind_sha256: bool = True,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Pack a list of PatchRecords into a 64-byte-aligned SUBPATCH1 (.subp) file."""
    norm_recs = [r.normalized() for r in records]
    if len(norm_recs) > 1024:
        raise ValueError(f"Too many records ({len(norm_recs)} > 1024)")

    binding: dict[str, Any] = {}
    if store_path is not None:
        binding = read_store_binding(store_path)
    elif hparams is not None:
        binding = dict(hparams)

    n_layers = int(binding.get("n_layers", 0))
    n_embd = int(binding.get("n_embd", 0))
    moe_inter = int(binding.get("moe_inter", 0))
    n_routed_exp = int(binding.get("n_routed_experts", 0))
    n_shared_exp = int(binding.get("n_shared_experts", 1))
    n_hash_layers = int(binding.get("n_hash_layers", 0))

    raw_sha = binding.get("manifest_sha256")
    if isinstance(raw_sha, str):
        raw_sha = bytes.fromhex(raw_sha)
    if bind_sha256 and raw_sha is not None:
        if len(raw_sha) != 32:
            raise ValueError("manifest_sha256 must be 32 bytes")
        flags = SUBP_FLAG_BIND_SHA256
        sha_bytes = bytes(raw_sha)
    else:
        flags = 0
        sha_bytes = b"\x00" * 32

    # Validate each record against architecture bounds if known
    for idx, r in enumerate(norm_recs):
        if r.layer < 0 or (n_layers and r.layer >= n_layers):
            raise ValueError(f"Record {idx}: layer {r.layer} out of range (n_layers={n_layers})")
        if r.site_type == SITE_SHARED_DOWN:
            exp_in = moe_inter * max(1, n_shared_exp)
            if moe_inter and r.d_in != exp_in:
                raise ValueError(f"Record {idx}: SITE_SHARED_DOWN d_in={r.d_in} != {exp_in}")
            if n_embd and r.d_out != n_embd:
                raise ValueError(f"Record {idx}: SITE_SHARED_DOWN d_out={r.d_out} != {n_embd}")
        elif r.site_type == SITE_ROUTED_DOWN:
            if n_routed_exp and r.expert >= n_routed_exp:
                raise ValueError(f"Record {idx}: expert {r.expert} >= {n_routed_exp}")
            if moe_inter and r.d_in != moe_inter:
                raise ValueError(f"Record {idx}: SITE_ROUTED_DOWN d_in={r.d_in} != {moe_inter}")
            if n_embd and r.d_out != n_embd:
                raise ValueError(f"Record {idx}: SITE_ROUTED_DOWN d_out={r.d_out} != {n_embd}")
        elif r.site_type == SITE_ROUTER_BIAS:
            if r.layer < n_hash_layers:
                raise ValueError(f"Record {idx}: SITE_ROUTER_BIAS invalid on hash layer {r.layer}")
            if n_routed_exp and r.d_in != n_routed_exp:
                raise ValueError(f"Record {idx}: SITE_ROUTER_BIAS d_in={r.d_in} != {n_routed_exp}")

    records_offset = SUBP_HDR_SIZE
    payload_offset = _align64(records_offset + len(norm_recs) * SUBP_REC_SIZE)

    cur_off = payload_offset
    rec_blobs: list[bytes] = []
    payload_chunks: list[bytes] = []

    for r in norm_recs:
        v_raw = r.v.tobytes(order="C")
        v_off = cur_off
        v_len = len(v_raw)
        v_pad = _align64(v_len) - v_len
        payload_chunks.append(v_raw + (b"\x00" * v_pad))
        cur_off += v_len + v_pad

        if r.u is not None:
            u_raw = r.u.tobytes(order="C")
            u_off = cur_off
            u_len = len(u_raw)
            u_pad = _align64(u_len) - u_len
            payload_chunks.append(u_raw + (b"\x00" * u_pad))
            cur_off += u_len + u_pad
        else:
            u_off = 0
            u_len = 0

        # Exact 64B descriptor: u32 site, u32 layer, i32 expert, u32 rank, u32 d_in, u32 d_out,
        # f32 alpha, u32 record_flags, u64 v_off, u64 v_bytes, u64 u_off, u64 u_bytes
        rec_buf = struct.pack(
            "<IIiIIIfIQQQQ",
            r.site_type,
            r.layer,
            r.expert,
            r.rank,
            r.d_in,
            r.d_out,
            r.alpha,
            r.record_flags,
            v_off,
            v_len,
            u_off,
            u_len,
        )
        assert len(rec_buf) == SUBP_REC_SIZE
        rec_blobs.append(rec_buf)

    meta_bytes = b""
    meta_off = 0
    meta_len = 0
    if metadata is not None:
        meta_bytes = json.dumps(metadata, indent=2, sort_keys=True).encode("utf-8")
        if len(meta_bytes) > 0:
            meta_off = cur_off
            meta_len = len(meta_bytes)
            meta_pad = _align64(meta_len) - meta_len
            payload_chunks.append(meta_bytes + (b"\x00" * meta_pad))
            cur_off += meta_len + meta_pad

    file_size = cur_off
    assert file_size % SUBP_ALIGN == 0

    hdr = bytearray(SUBP_HDR_SIZE)
    struct.pack_into(
        "<8sIIQIIIIII32sQQQQ",
        hdr,
        0,
        SUBP_MAGIC,
        SUBP_VERSION,
        SUBP_ENDIAN_TAG,
        file_size,
        len(norm_recs),
        flags,
        n_layers,
        n_embd,
        moe_inter,
        n_routed_exp,
        sha_bytes,
        records_offset,
        payload_offset,
        meta_off,
        meta_len,
    )

    pre_payload = bytes(hdr) + b"".join(rec_blobs)
    if len(pre_payload) < payload_offset:
        pre_payload += b"\x00" * (payload_offset - len(pre_payload))
    full_blob = pre_payload + b"".join(payload_chunks)
    assert len(full_blob) == file_size

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_bytes(full_blob)
    sha256_hex = hashlib.sha256(full_blob).hexdigest()
    return {
        "path": str(out_p),
        "file_size": file_size,
        "n_records": len(norm_recs),
        "sha256": sha256_hex,
        "bound_manifest_sha256": sha_bytes.hex() if (flags & SUBP_FLAG_BIND_SHA256) else None,
    }


def load_subpatch(
    patch_path: Path | str,
    *,
    store_path: Path | str | None = None,
) -> tuple[dict[str, Any], list[PatchRecord], dict[str, Any] | None]:
    """Validate and load a SUBPATCH1 (.subp) file."""
    p = Path(patch_path)
    blob = p.read_bytes()
    actual_size = len(blob)
    if actual_size < SUBP_HDR_SIZE or (actual_size % SUBP_ALIGN) != 0:
        raise ValueError(f"{p}: invalid size {actual_size}")

    (
        magic,
        ver,
        endian,
        file_size,
        n_records,
        flags,
        n_layers,
        n_embd,
        moe_inter,
        n_routed_exp,
        store_sha,
        records_off,
        payload_off,
        meta_off,
        meta_len,
    ) = struct.unpack_from("<8sIIQIIIIII32sQQQQ", blob, 0)

    if magic != SUBP_MAGIC:
        raise ValueError(f"{p}: bad magic {magic!r}")
    if ver != SUBP_VERSION or endian != SUBP_ENDIAN_TAG:
        raise ValueError(f"{p}: unsupported version/endian ({ver}, {endian:#x})")
    if file_size != actual_size:
        raise ValueError(f"{p}: header file_size {file_size} != actual {actual_size}")
    if n_records > 1024:
        raise ValueError(f"{p}: n_records {n_records} > 1024")
    if records_off != SUBP_HDR_SIZE or (payload_off % SUBP_ALIGN) != 0:
        raise ValueError(f"{p}: invalid section offsets")
    if records_off + n_records * SUBP_REC_SIZE > payload_off or payload_off > file_size:
        raise ValueError(f"{p}: record table overlaps payload or exceeds file")

    binding = read_store_binding(store_path) if store_path is not None else None
    if binding is not None:
        if (flags & SUBP_FLAG_BIND_SHA256) and store_sha != binding["manifest_sha256"]:
            raise ValueError(
                f"{p}: store manifest SHA-256 mismatch ({store_sha.hex()} != {binding['manifest_sha256_hex']})"
            )
        for key, hval in (
            ("n_layers", n_layers),
            ("n_embd", n_embd),
            ("moe_inter", moe_inter),
            ("n_routed_experts", n_routed_exp),
        ):
            if hval != 0 and hval != binding[key]:
                raise ValueError(f"{p}: {key}={hval} != store {binding[key]}")

    recs: list[PatchRecord] = []
    for i in range(n_records):
        off = records_off + i * SUBP_REC_SIZE
        (
            site,
            layer,
            expert,
            rank,
            d_in,
            d_out,
            alpha,
            rflags,
            v_off,
            v_bytes,
            u_off,
            u_bytes,
        ) = struct.unpack_from("<IIiIIIfIQQQQ", blob, off)

        if site not in SITE_NAMES:
            raise ValueError(f"Record {i}: invalid site_type {site}")
        if rank < 1 or d_in < 1:
            raise ValueError(f"Record {i}: invalid rank/d_in")
        if (v_off % SUBP_ALIGN) != 0 or v_off < payload_off or v_off + v_bytes > file_size:
            raise ValueError(f"Record {i}: invalid v_offset/v_bytes")
        if v_bytes != rank * d_in * 4:
            raise ValueError(f"Record {i}: v_bytes {v_bytes} != {rank * d_in * 4}")
        v_arr = np.frombuffer(blob, dtype="<f4", count=rank * d_in, offset=v_off).reshape(rank, d_in).copy()

        if site == SITE_ROUTER_BIAS:
            if expert != -1 or rank != 1 or d_out != 0 or u_off != 0 or u_bytes != 0:
                raise ValueError(f"Record {i}: malformed SITE_ROUTER_BIAS descriptor")
            u_arr = None
        else:
            if d_out < 1 or (u_off % SUBP_ALIGN) != 0 or u_off < payload_off or u_off + u_bytes > file_size:
                raise ValueError(f"Record {i}: invalid u_offset/u_bytes")
            if u_bytes != rank * d_out * 4:
                raise ValueError(f"Record {i}: u_bytes {u_bytes} != {rank * d_out * 4}")
            u_arr = np.frombuffer(blob, dtype="<f4", count=rank * d_out, offset=u_off).reshape(rank, d_out).copy()

        if binding is not None:
            if layer >= binding["n_layers"]:
                raise ValueError(f"Record {i}: layer {layer} >= {binding['n_layers']}")
            if site == SITE_SHARED_DOWN:
                sh_in = binding["moe_inter"] * max(1, binding["n_shared_experts"])
                if expert != -1 or d_in != sh_in or d_out != binding["n_embd"]:
                    raise ValueError(f"Record {i}: SITE_SHARED_DOWN shape mismatch")
            elif site == SITE_ROUTED_DOWN:
                if not (0 <= expert < binding["n_routed_experts"]):
                    raise ValueError(f"Record {i}: expert {expert} out of bounds")
                if d_in != binding["moe_inter"] or d_out != binding["n_embd"]:
                    raise ValueError(f"Record {i}: SITE_ROUTED_DOWN shape mismatch")
            elif site == SITE_ROUTER_BIAS:
                if layer < binding["n_hash_layers"] or d_in != binding["n_routed_experts"]:
                    raise ValueError(f"Record {i}: SITE_ROUTER_BIAS layer/dim mismatch")

        recs.append(
            PatchRecord(
                site_type=site,
                layer=layer,
                expert=expert,
                v=v_arr,
                u=u_arr,
                alpha=alpha,
                record_flags=rflags,
            ).normalized()
        )

    meta_obj = None
    if meta_len > 0:
        if (meta_off % SUBP_ALIGN) != 0 or meta_off < payload_off or meta_off + meta_len > file_size:
            raise ValueError(f"{p}: invalid meta_json range")
        meta_obj = json.loads(blob[meta_off : meta_off + meta_len].decode("utf-8"))

    hdr_info = {
        "file_size": file_size,
        "n_records": n_records,
        "flags": flags,
        "n_layers": n_layers,
        "n_embd": n_embd,
        "moe_inter": moe_inter,
        "n_routed_experts": n_routed_exp,
        "store_manifest_sha256": store_sha.hex() if (flags & SUBP_FLAG_BIND_SHA256) else None,
        "sha256": hashlib.sha256(blob).hexdigest(),
    }
    return hdr_info, recs, meta_obj


def apply_lowrank_f32_ref(y_base: np.ndarray, h_in: np.ndarray, v: np.ndarray, u: np.ndarray, alpha: float) -> np.ndarray:
    """Reference FP32 calculation matching ARM64 NEON patch_apply_lowrank_f32."""
    out = np.array(y_base, dtype=np.float32, copy=True)
    if alpha == 0.0:
        return out
    h = np.asarray(h_in, dtype=np.float32)
    a32 = np.float32(alpha)
    for k in range(v.shape[0]):
        dot = np.float32(np.dot(v[k].astype(np.float32), h))
        coeff = np.float32(a32 * dot)
        out = out + coeff * u[k].astype(np.float32)
    return out.astype(np.float32)


def _cli() -> int:
    ap = argparse.ArgumentParser(description="Inspect, verify, or merge SUBPATCH1 (.subp) files.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_ins = sub.add_parser("inspect", help="Print header, records, and metadata of a .subp file")
    p_ins.add_argument("patch", type=Path)
    p_ins.add_argument("--store", type=Path, default=None)

    p_ver = sub.add_parser("verify", help="Verify a .subp file (optionally against a SUBI4ST .store)")
    p_ver.add_argument("patch", type=Path)
    p_ver.add_argument("--store", type=Path, default=None)

    p_mrg = sub.add_parser("merge", help="Merge multiple .subp files into one composite .subp file")
    p_mrg.add_argument("-o", "--output", type=Path, required=True)
    p_mrg.add_argument("--store", type=Path, default=None)
    p_mrg.add_argument("patches", type=Path, nargs="+")

    args = ap.parse_args()
    if args.cmd in ("inspect", "verify"):
        hdr, recs, meta = load_subpatch(args.patch, store_path=args.store)
        summary = {
            "header": hdr,
            "records": [
                {
                    "index": idx,
                    "site": SITE_NAMES[r.site_type],
                    "layer": r.layer,
                    "expert": r.expert,
                    "rank": r.rank,
                    "d_in": r.d_in,
                    "d_out": r.d_out,
                    "alpha": r.alpha,
                    "v_norm": float(np.linalg.norm(r.v)),
                    "u_norm": float(np.linalg.norm(r.u)) if r.u is not None else 0.0,
                }
                for idx, r in enumerate(recs)
            ],
            "metadata": meta,
        }
        print(json.dumps(summary, indent=2))
        return 0

    if args.cmd == "merge":
        all_recs: list[PatchRecord] = []
        merged_sources: list[str] = []
        first_hdr = None
        for pp in args.patches:
            hdr, recs, _ = load_subpatch(pp, store_path=args.store)
            if first_hdr is None:
                first_hdr = hdr
            all_recs.extend(recs)
            merged_sources.append(f"{pp.name}:{hdr['sha256'][:16]}")
        assert first_hdr is not None
        hp = None
        bind = False
        if args.store is None and first_hdr["n_layers"]:
            hp = {
                "n_layers": first_hdr["n_layers"],
                "n_embd": first_hdr["n_embd"],
                "moe_inter": first_hdr["moe_inter"],
                "n_routed_experts": first_hdr["n_routed_experts"],
                "manifest_sha256": first_hdr["store_manifest_sha256"],
            }
            bind = first_hdr["store_manifest_sha256"] is not None
        res = pack_subpatch(
            args.output,
            all_recs,
            store_path=args.store,
            hparams=hp,
            bind_sha256=(args.store is not None) or bind,
            metadata={"merged_from": merged_sources, "total_records": len(all_recs)},
        )
        print(json.dumps(res, indent=2))
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(_cli())
