"""Gate 2 streaming verifier for SUBI4ST v1 expert stores against source GGUF files.

Checks:
1. Binary header magic, version, endianness, file size, 4 KiB section alignments, and manifest SHA-256.
2. Binary descriptor table (Section 2) exact agreement with the UTF-8 JSON manifest (Section 1).
3. 4096-byte alignment of every (layer, expert) extent.
4. Complete 1-to-1 coverage of all source GGUF tensors and slices.
5. Streaming SHA-256 equality (store bytes == manifest sha256 == source GGUF bytes) for every tensor.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
from pathlib import Path
from typing import Any, BinaryIO

from pack import (
    BLK_RE,
    ENDIAN_TAG,
    EXPERT_PROJ_NAMES,
    GGUFTensorEntry,
    GLOBAL_SLOTS,
    LAYER_SLOTS,
    PAGE_SIZE,
    STORE_MAGIC,
    STORE_VERSION,
    STREAM_CHUNK_BYTES,
    discover_gguf_shards,
    parse_gguf_header,
)


def sha256_slice(f: BinaryIO, offset: int, length: int) -> str:
    f.seek(offset)
    h = hashlib.sha256()
    remaining = length
    while remaining > 0:
        chunk = f.read(min(STREAM_CHUNK_BYTES, remaining))
        if not chunk:
            raise ValueError(f"Unexpected EOF hashing {length} bytes at offset {offset}")
        h.update(chunk)
        remaining -= len(chunk)
    return h.hexdigest()


def verify_store(store_path: Path, gguf_entry: Path) -> dict[str, Any]:
    if not store_path.is_file():
        raise FileNotFoundError(f"Store not found: {store_path}")
    actual_size = store_path.stat().st_size
    if actual_size < PAGE_SIZE or actual_size % PAGE_SIZE != 0:
        raise ValueError(f"Store size {actual_size} is invalid or not 4 KiB-aligned")

    shards = discover_gguf_shards(gguf_entry.resolve())
    gguf_tensors: dict[str, GGUFTensorEntry] = {}
    for idx, shard_path in enumerate(shards):
        _, entries = parse_gguf_header(shard_path, idx)
        for e in entries:
            if e.name in gguf_tensors:
                raise ValueError(f"Duplicate tensor {e.name} in source GGUF")
            gguf_tensors[e.name] = e

    shard_handles = [p.open("rb") for p in shards]
    try:
        with store_path.open("rb") as sf:
            hdr = sf.read(PAGE_SIZE)
            (
                magic,
                version,
                endian_tag,
                file_size,
                manifest_offset,
                manifest_length,
                bindex_offset,
                bindex_length,
                shared_offset,
                shared_length,
                experts_offset,
                experts_length,
            ) = struct.unpack_from("<8sIIQQQQQQQQQ", hdr, 0x000)

            if magic != STORE_MAGIC:
                raise ValueError(f"Bad store magic: {magic!r}")
            if version != STORE_VERSION:
                raise ValueError(f"Unsupported store version: {version}")
            if endian_tag != ENDIAN_TAG:
                raise ValueError(f"Bad endian tag: 0x{endian_tag:08x}")
            if file_size != actual_size:
                raise ValueError(f"Header file_size {file_size} != actual size {actual_size}")

            for label, val in (
                ("manifest_offset", manifest_offset),
                ("bindex_offset", bindex_offset),
                ("shared_offset", shared_offset),
                ("experts_offset", experts_offset),
                ("shared_length", shared_length),
                ("experts_length", experts_length),
            ):
                if val % PAGE_SIZE != 0:
                    raise ValueError(f"{label}={val} is not {PAGE_SIZE}-byte aligned")

            if manifest_offset != PAGE_SIZE:
                raise ValueError(f"Expected manifest_offset={PAGE_SIZE}, got {manifest_offset}")
            if not (
                manifest_offset + manifest_length <= bindex_offset
                and bindex_offset + bindex_length <= shared_offset
                and shared_offset + shared_length == experts_offset
                and experts_offset + experts_length == file_size
            ):
                raise ValueError("Section boundaries overlap or do not sum to file_size")

            scalars = struct.unpack_from("<24I10fII", hdr, 0x058)
            n_layers = scalars[0]
            n_routed_experts = scalars[15]
            n_shared_hdr = scalars[34]
            max_extent_hdr = scalars[35]
            manifest_sha_hdr = hdr[0x100:0x120]

            sf.seek(manifest_offset)
            manifest_bytes = sf.read(manifest_length)
            if len(manifest_bytes) != manifest_length:
                raise ValueError("Truncated JSON manifest")
            if hashlib.sha256(manifest_bytes).digest() != manifest_sha_hdr:
                raise ValueError("Manifest SHA-256 does not match header.manifest_sha256")

            manifest = json.loads(manifest_bytes.decode("utf-8"))
            if manifest.get("format") != "SUBI4ST" or manifest.get("version") != STORE_VERSION:
                raise ValueError("Invalid manifest format/version fields")

            expected_bindex_len = (8 + n_layers * 32 + n_layers * n_routed_experts) * 64
            if bindex_length != expected_bindex_len:
                raise ValueError(f"bindex_length {bindex_length} != expected {expected_bindex_len}")

            sf.seek(bindex_offset)
            bindex_blob = sf.read(bindex_length)

            # Verify every extent in manifest and binary descriptor table is 4 KiB-aligned.
            extents = manifest["expert_extents"]
            if len(extents) != n_layers * n_routed_experts:
                raise ValueError(
                    f"Expected {n_layers * n_routed_experts} expert extents, found {len(extents)}"
                )

            exp_table_off = (8 + n_layers * 32) * 64
            for idx, ext in enumerate(extents):
                exp_layer = idx // n_routed_experts
                exp_eid = idx % n_routed_experts
                if ext["layer"] != exp_layer or ext["expert"] != exp_eid:
                    raise ValueError(f"Out-of-order expert extent at index {idx}")
                ext_off = int(ext["extent_offset"])
                ext_len = int(ext["extent_aligned_length"])
                if ext_off % PAGE_SIZE != 0 or ext_len % PAGE_SIZE != 0:
                    raise ValueError(
                        f"Unaligned expert extent ({exp_layer}, {exp_eid}): off={ext_off}, len={ext_len}"
                    )
                if ext_len > max_extent_hdr:
                    raise ValueError(
                        f"Extent ({exp_layer}, {exp_eid}) length {ext_len} exceeds header max {max_extent_hdr}"
                    )
                if not (experts_offset <= ext_off and ext_off + ext_len <= experts_offset + experts_length):
                    raise ValueError(f"Extent ({exp_layer}, {exp_eid}) out of experts region bounds")

                b_vals = struct.unpack_from("<QIIIIIIIIII", bindex_blob, exp_table_off + idx * 64)
                expected_tuple = (
                    ext_off,
                    ext_len,
                    int(ext["w1_rel_offset"]),
                    int(ext["w1_length"]),
                    int(ext["w1_dtype_id"]),
                    int(ext["w3_rel_offset"]),
                    int(ext["w3_length"]),
                    int(ext["w3_dtype_id"]),
                    int(ext["w2_rel_offset"]),
                    int(ext["w2_length"]),
                    int(ext["w2_dtype_id"]),
                )
                if b_vals != expected_tuple:
                    raise ValueError(
                        f"Binary expert descriptor mismatch at ({exp_layer}, {exp_eid}): {b_vals} != {expected_tuple}"
                    )

            # Verify every tensor hash against both the store payload and the source GGUF payload.
            seen_shared_gguf: set[str] = set()
            seen_expert_slices: set[tuple[str, int]] = set()
            shared_count = 0
            expert_sub_count = 0

            for t in manifest["tensors"]:
                t_off = int(t["offset"])
                t_len = int(t["length"])
                t_dtype = int(t["dtype_id"])
                t_sha_manifest = str(t["sha256"])
                src_name = str(t["source_gguf_tensor"])
                if src_name not in gguf_tensors:
                    raise KeyError(f"Manifest references unknown source GGUF tensor {src_name}")
                g_entry = gguf_tensors[src_name]
                if g_entry.dtype_id != t_dtype:
                    raise ValueError(
                        f"Dtype mismatch on {t['name']}: store={t_dtype} vs gguf={g_entry.dtype_id}"
                    )

                if t["region"] == "shared":
                    shared_count += 1
                    if not (shared_offset <= t_off and t_off + t_len <= shared_offset + shared_length):
                        raise ValueError(f"Shared tensor {t['name']} out of shared region bounds")
                    if t_len != g_entry.nbytes:
                        raise ValueError(f"Length mismatch on {t['name']}: {t_len} != {g_entry.nbytes}")
                    src_off = g_entry.file_offset
                    seen_shared_gguf.add(src_name)

                    # Cross-check binary descriptor slot if mapped.
                    layer_i = int(t["layer"])
                    slot_i = int(t["slot"])
                    b_pos: int | None = None
                    if layer_i == -1 and 0 <= slot_i < 8:
                        b_pos = slot_i * 64
                    elif 0 <= layer_i < n_layers and 0 <= slot_i < 32:
                        b_pos = (8 + layer_i * 32 + slot_i) * 64
                    if b_pos is not None:
                        b_off, b_len, b_dt, b_nd = struct.unpack_from("<QQII", bindex_blob, b_pos)
                        if (b_off, b_len, b_dt, b_nd) != (t_off, t_len, t_dtype, len(t["shape"])):
                            raise ValueError(f"Binary shared descriptor mismatch on {t['name']}")
                elif t["region"] == "expert":
                    expert_sub_count += 1
                    eid = int(t["source_expert_index"])
                    slice_bytes = g_entry.nbytes // n_routed_experts
                    if t_len != slice_bytes:
                        raise ValueError(f"Expert slice length mismatch on {t['name']}: {t_len} != {slice_bytes}")
                    src_off = g_entry.file_offset + eid * slice_bytes
                    seen_expert_slices.add((src_name, eid))
                else:
                    raise ValueError(f"Unknown region {t['region']!r} on {t['name']}")

                store_sha = sha256_slice(sf, t_off, t_len)
                if store_sha != t_sha_manifest:
                    raise ValueError(
                        f"Store payload SHA-256 mismatch on {t['name']}: {store_sha} != manifest {t_sha_manifest}"
                    )
                gguf_sha = sha256_slice(shard_handles[g_entry.shard_index], src_off, t_len)
                if gguf_sha != store_sha:
                    raise ValueError(
                        f"Source GGUF SHA-256 mismatch on {t['name']}: gguf={gguf_sha} != store={store_sha}"
                    )

            if shared_count != n_shared_hdr:
                raise ValueError(f"Shared tensor count {shared_count} != header {n_shared_hdr}")

            # Ensure 100% of source GGUF tensors were verified.
            for g_name, g_entry in gguf_tensors.items():
                m = BLK_RE.match(g_name)
                if m and int(m.group(1)) < n_layers and m.group(2) in EXPERT_PROJ_NAMES:
                    for eid in range(n_routed_experts):
                        if (g_name, eid) not in seen_expert_slices:
                            raise ValueError(f"Missing expert slice ({g_name}, {eid}) in store")
                else:
                    if g_name not in seen_shared_gguf:
                        raise ValueError(f"Missing source GGUF shared tensor {g_name} in store")
    finally:
        for h in shard_handles:
            h.close()

    return {
        "status": "PASS",
        "store_path": str(store_path.resolve()),
        "file_size_bytes": actual_size,
        "verified_shared_tensors": shared_count,
        "verified_expert_subtensors": expert_sub_count,
        "verified_expert_extents": n_layers * n_routed_experts,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify a SUBI4ST v1 expert store against its source GGUF.")
    parser.add_argument("--store", type=Path, required=True, help="Path to .store file")
    parser.add_argument("--gguf", type=Path, required=True, help="Path to source GGUF (or shard 00001)")
    args = parser.parse_args()

    result = verify_store(args.store, args.gguf)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
