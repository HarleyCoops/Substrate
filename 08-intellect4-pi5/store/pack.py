"""Gate 2 streaming GGUF -> SUBI4ST v1 expert-store repacker.

Repacks tensors byte-for-byte from a single or multi-shard GGUF v3 oracle model into the
4 KiB-aligned SUBI4ST v1 expert store without re-quantizing and without loading the full
model into RAM (streaming in fixed 4 MiB chunks with incremental SHA-256 hashing).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import struct
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO

PAGE_SIZE = 4096
CACHELINE_SIZE = 64
STREAM_CHUNK_BYTES = 4 * 1024 * 1024
STORE_MAGIC = b"SUBI4ST\x00"
STORE_VERSION = 1
ENDIAN_TAG = 0x01020304

# GGML quantization type table: dtype_id -> (name, block_elements, block_bytes)
GGML_TYPES: dict[int, tuple[str, int, int]] = {
    0: ("F32", 1, 4),
    1: ("F16", 1, 2),
    2: ("Q4_0", 32, 18),
    3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22),
    7: ("Q5_1", 32, 24),
    8: ("Q8_0", 32, 34),
    9: ("Q8_1", 32, 36),
    10: ("Q2_K", 256, 84),
    11: ("Q3_K", 256, 110),
    12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176),
    14: ("Q6_K", 256, 210),
    15: ("Q8_K", 256, 292),
    16: ("IQ2_XXS", 256, 66),
    17: ("IQ2_XS", 256, 74),
    18: ("IQ3_XXS", 256, 98),
    19: ("IQ1_S", 256, 50),
    20: ("IQ4_NL", 32, 18),
    21: ("IQ3_S", 256, 110),
    22: ("IQ2_S", 256, 82),
    23: ("IQ4_XS", 256, 136),
    24: ("I8", 1, 1),
    25: ("I16", 1, 2),
    26: ("I32", 1, 4),
    27: ("I64", 1, 8),
    28: ("F64", 1, 8),
    29: ("IQ1_M", 256, 56),
    30: ("BF16", 1, 2),
    39: ("MXFP4", 32, 17),
}

GLOBAL_SLOTS: dict[str, int] = {
    "token_embd.weight": 0,
    "output_hc_fn.weight": 1,
    "output_hc_base.weight": 2,
    "output_hc_scale.weight": 3,
    "output_norm.weight": 4,
    "output.weight": 5,
}

LAYER_SLOTS: dict[str, int] = {
    "hc_attn_fn.weight": 0,
    "hc_attn_base.weight": 1,
    "hc_attn_scale.weight": 2,
    "attn_norm.weight": 3,
    "attn_q_a.weight": 4,
    "attn_q_a_norm.weight": 5,
    "attn_q_b.weight": 6,
    "attn_kv.weight": 7,
    "attn_kv_a_norm.weight": 8,
    "attn_sinks.weight": 9,
    "attn_output_a.weight": 10,
    "attn_output_b.weight": 11,
    "attn_compressor_kv.weight": 12,
    "attn_compressor_gate.weight": 13,
    "attn_compressor_ape.weight": 14,
    "attn_compressor_norm.weight": 15,
    "indexer.attn_q_b.weight": 16,
    "indexer.proj.weight": 17,
    "indexer_compressor_kv.weight": 18,
    "indexer_compressor_gate.weight": 19,
    "indexer_compressor_ape.weight": 20,
    "indexer_compressor_norm.weight": 21,
    "hc_ffn_fn.weight": 22,
    "hc_ffn_base.weight": 23,
    "hc_ffn_scale.weight": 24,
    "ffn_norm.weight": 25,
    "ffn_gate_inp.weight": 26,
    "ffn_gate_tid2eid.weight": 27,
    "exp_probs_b.bias": 28,
    "ffn_gate_shexp.weight": 29,
    "ffn_up_shexp.weight": 30,
    "ffn_down_shexp.weight": 31,
}

EXPERT_PROJ_NAMES: dict[str, int] = {
    "ffn_gate_exps.weight": 0,  # w1
    "ffn_up_exps.weight": 1,    # w3
    "ffn_down_exps.weight": 2,  # w2
}

SHARD_RE = re.compile(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$")
BLK_RE = re.compile(r"^blk\.(\d+)\.(.+)$")


def align_up(val: int, align: int) -> int:
    return (val + align - 1) // align * align


def ggml_nbytes(dtype_id: int, shape: tuple[int, ...]) -> int:
    if dtype_id not in GGML_TYPES:
        raise ValueError(f"Unsupported GGML dtype id: {dtype_id}")
    _, blk_elems, blk_bytes = GGML_TYPES[dtype_id]
    if not shape:
        return 0
    ne0 = shape[0]
    if ne0 % blk_elems != 0:
        raise ValueError(f"ne[0]={ne0} not divisible by block size {blk_elems} for dtype {dtype_id}")
    row_bytes = (ne0 // blk_elems) * blk_bytes
    n_rows = 1
    for d in shape[1:]:
        n_rows *= d
    return row_bytes * n_rows


@dataclass(frozen=True)
class GGUFTensorEntry:
    name: str
    shape: tuple[int, ...]
    dtype_id: int
    shard_index: int
    file_offset: int
    nbytes: int

    def matches_shape(self, *dims: int) -> bool:
        """llama-quantize may pad GGUF shapes with trailing ones up to GGML_MAX_DIMS."""
        rank = len(self.shape)
        return len(dims) <= rank <= 4 and self.shape == dims + (1,) * (rank - len(dims))


def discover_gguf_shards(entry_path: Path) -> list[Path]:
    m = SHARD_RE.match(entry_path.name)
    if not m:
        return [entry_path]
    prefix, _, total_s = m.groups()
    total = int(total_s)
    shards = [entry_path.parent / f"{prefix}-{i:05d}-of-{total:05d}.gguf" for i in range(1, total + 1)]
    missing = [str(p) for p in shards if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing split GGUF shards: {missing}")
    return shards


def parse_gguf_header(path: Path, shard_index: int) -> tuple[dict[str, Any], list[GGUFTensorEntry]]:
    """Parse GGUF v3 metadata and tensor directory without reading tensor payloads."""
    file_size = path.stat().st_size
    with path.open("rb") as f:
        def read_exact(n: int) -> bytes:
            buf = f.read(n)
            if len(buf) != n:
                raise ValueError(f"Unexpected EOF in GGUF header of {path}")
            return buf

        def u32() -> int:
            return struct.unpack("<I", read_exact(4))[0]

        def i32() -> int:
            return struct.unpack("<i", read_exact(4))[0]

        def u64() -> int:
            return struct.unpack("<Q", read_exact(8))[0]

        def i64() -> int:
            return struct.unpack("<q", read_exact(8))[0]

        def f32() -> float:
            return struct.unpack("<f", read_exact(4))[0]

        def f64() -> float:
            return struct.unpack("<d", read_exact(8))[0]

        def read_str() -> str:
            n = u64()
            if n > 64 * 1024 * 1024:
                raise ValueError(f"Unreasonable GGUF string length {n} in {path}")
            return read_exact(n).decode("utf-8", errors="replace")

        def read_val(vtype: int, keep_large_arrays: bool = False) -> Any:
            if vtype == 0:
                return read_exact(1)[0]
            if vtype == 1:
                return struct.unpack("<b", read_exact(1))[0]
            if vtype == 2:
                return struct.unpack("<H", read_exact(2))[0]
            if vtype == 3:
                return struct.unpack("<h", read_exact(2))[0]
            if vtype == 4:
                return u32()
            if vtype == 5:
                return i32()
            if vtype == 6:
                return f32()
            if vtype == 7:
                return bool(read_exact(1)[0])
            if vtype == 8:
                return read_str()
            if vtype == 9:
                sub = u32()
                cnt = u64()
                # Skip materializing 129k-entry tokenizer arrays in RAM; keep small hparam arrays.
                if not keep_large_arrays and cnt > 512:
                    fixed = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
                    if sub in fixed:
                        f.seek(fixed[sub] * cnt, os.SEEK_CUR)
                    elif sub == 8:
                        for _ in range(cnt):
                            slen = u64()
                            f.seek(slen, os.SEEK_CUR)
                    else:
                        for _ in range(cnt):
                            read_val(sub, False)
                    return {"_skipped_array_len": cnt, "_elem_type": sub}
                return [read_val(sub, keep_large_arrays) for _ in range(cnt)]
            if vtype == 10:
                return u64()
            if vtype == 11:
                return i64()
            if vtype == 12:
                return f64()
            raise ValueError(f"Unknown GGUF metadata value type {vtype} in {path}")

        magic = read_exact(4)
        if magic != b"GGUF":
            raise ValueError(f"Not a GGUF file: {path} (magic={magic!r})")
        version = u32()
        if version not in (2, 3):
            raise ValueError(f"Unsupported GGUF version {version} in {path}")
        n_tensors = u64()
        n_kv = u64()

        meta: dict[str, Any] = {}
        for _ in range(n_kv):
            key = read_str()
            vtype = u32()
            meta[key] = read_val(vtype, keep_large_arrays=False)

        alignment = int(meta.get("general.alignment", 32))
        raw_entries: list[tuple[str, tuple[int, ...], int, int]] = []
        for _ in range(n_tensors):
            name = read_str()
            ndims = u32()
            shape = tuple(u64() for _ in range(ndims))
            dtype_id = u32()
            rel_off = u64()
            raw_entries.append((name, shape, dtype_id, rel_off))

        data_start = align_up(f.tell(), alignment)

    tensors: list[GGUFTensorEntry] = []
    for name, shape, dtype_id, rel_off in raw_entries:
        nbytes = ggml_nbytes(dtype_id, shape)
        abs_off = data_start + rel_off
        if abs_off + nbytes > file_size:
            raise ValueError(
                f"GGUF tensor {name} [{abs_off}..{abs_off + nbytes}) exceeds file size {file_size} in {path}"
            )
        tensors.append(
            GGUFTensorEntry(
                name=name,
                shape=shape,
                dtype_id=dtype_id,
                shard_index=shard_index,
                file_offset=abs_off,
                nbytes=nbytes,
            )
        )
    return meta, tensors


def extract_hparams(meta: dict[str, Any], tensors_by_name: dict[str, GGUFTensorEntry]) -> dict[str, Any]:
    arch = meta.get("general.architecture", "deepseek4")
    if arch != "deepseek4":
        raise ValueError(f"Expected GGUF architecture 'deepseek4', got {arch!r}")

    def req(suffix: str, default: Any = None) -> Any:
        key = f"{arch}.{suffix}"
        if key in meta:
            return meta[key]
        if default is not None:
            return default
        raise KeyError(f"Missing required GGUF metadata key: {key}")

    n_layers_all = int(req("block_count"))
    nextn_layers = int(meta.get(f"{arch}.nextn_predict_layers", 0))
    n_layers = n_layers_all - nextn_layers
    # Mirrors deepseek4.cpp:13-19: if nextn probe tensor is absent, all blocks are trunk layers.
    if nextn_layers > 0 and f"blk.{n_layers}.nextn.eh_proj.weight" not in tensors_by_name:
        n_layers = n_layers_all

    tok_embd = tensors_by_name["token_embd.weight"]
    n_embd = int(req("embedding_length", tok_embd.shape[0]))
    vocab_size = int(tok_embd.shape[1])

    n_heads = int(req("attention.head_count"))
    head_dim = int(req("attention.key_length"))
    rope_dim = int(req("rope.dimension_count"))
    q_lora_rank = int(req("attention.q_lora_rank"))
    o_group_count = int(req("attention.output_group_count"))
    o_lora_rank = int(req("attention.output_lora_rank"))
    sliding_window = int(req("attention.sliding_window"))
    indexer_n_heads = int(req("attention.indexer.head_count"))
    indexer_head_dim = int(req("attention.indexer.key_length"))
    indexer_top_k = int(req("attention.indexer.top_k"))

    ff_exp_raw = req("expert_feed_forward_length")
    moe_inter_dim = int(ff_exp_raw[0] if isinstance(ff_exp_raw, list) else ff_exp_raw)
    n_shared_experts = int(req("expert_shared_count", 1))
    n_routed_experts = int(req("expert_count"))
    n_expert_used = int(req("expert_used_count"))
    n_hash_layers = int(req("hash_layer_count", 0))
    hc_mult = int(req("hyper_connection.count", 4))
    hc_sinkhorn_iters = int(req("hyper_connection.sinkhorn_iterations", 20))

    rms_norm_eps = float(req("attention.layer_norm_rms_epsilon", 1e-6))
    hc_eps = float(req("hyper_connection.epsilon", 1e-6))
    routed_scaling_factor = float(req("expert_weights_scale", 1.5))

    clamp_raw = req("swiglu_clamp_exp", 10.0)
    swiglu_limit = float(clamp_raw[0] if isinstance(clamp_raw, list) else clamp_raw)

    rope_freq_base = float(req("rope.freq_base", 10000.0))
    compress_rope_freq_base = float(req("attention.compress_rope_freq_base", 160000.0))

    scaling_type = str(meta.get(f"{arch}.rope.scaling.type", "yarn"))
    scaling_factor = float(meta.get(f"{arch}.rope.scaling.factor", 16.0))
    if scaling_type in ("none", "") or scaling_factor <= 1.0:
        rope_freq_scale = 1.0
        yarn_ext_factor = 0.0
    else:
        rope_freq_scale = 1.0 / scaling_factor
        yarn_ext_factor = 1.0

    n_ctx_orig = int(meta.get(f"{arch}.rope.scaling.original_context_length", req("context_length", 4096)))
    yarn_beta_fast = float(meta.get(f"{arch}.rope.scaling.yarn_beta_fast", 32.0))
    yarn_beta_slow = float(meta.get(f"{arch}.rope.scaling.yarn_beta_slow", 1.0))

    ratios_raw = list(req("attention.compress_ratios"))
    if len(ratios_raw) < n_layers:
        raise ValueError(f"compress_ratios length {len(ratios_raw)} < n_layers {n_layers}")
    compress_ratios = [int(x) for x in ratios_raw[:n_layers]]
    if n_layers > 128:
        raise ValueError(f"SUBI4ST v1 supports up to 128 layers, got {n_layers}")

    bos_id = int(meta.get("tokenizer.ggml.bos_token_id", 0))
    eos_id_0 = int(meta.get("tokenizer.ggml.eos_token_id", 1))
    eot_id = meta.get("tokenizer.ggml.eot_token_id")
    eos_id_1 = int(eot_id) if isinstance(eot_id, int) else (128016 if vocab_size > 128016 else eos_id_0)

    return {
        "architecture": arch,
        "n_layers": n_layers,
        "n_embd": n_embd,
        "vocab_size": vocab_size,
        "n_heads": n_heads,
        "head_dim": head_dim,
        "rope_dim": rope_dim,
        "q_lora_rank": q_lora_rank,
        "o_group_count": o_group_count,
        "o_lora_rank": o_lora_rank,
        "sliding_window": sliding_window,
        "indexer_n_heads": indexer_n_heads,
        "indexer_head_dim": indexer_head_dim,
        "indexer_top_k": indexer_top_k,
        "moe_inter_dim": moe_inter_dim,
        "n_shared_experts": n_shared_experts,
        "n_routed_experts": n_routed_experts,
        "n_expert_used": n_expert_used,
        "n_hash_layers": n_hash_layers,
        "hc_mult": hc_mult,
        "hc_sinkhorn_iters": hc_sinkhorn_iters,
        "n_ctx_orig": n_ctx_orig,
        "bos_token_id": bos_id,
        "eos_token_id_0": eos_id_0,
        "eos_token_id_1": eos_id_1,
        "rms_norm_eps": rms_norm_eps,
        "hc_eps": hc_eps,
        "routed_scaling_factor": routed_scaling_factor,
        "swiglu_limit": swiglu_limit,
        "rope_freq_base": rope_freq_base,
        "compress_rope_freq_base": compress_rope_freq_base,
        "rope_freq_scale": rope_freq_scale,
        "yarn_beta_fast": yarn_beta_fast,
        "yarn_beta_slow": yarn_beta_slow,
        "yarn_ext_factor": yarn_ext_factor,
        "compress_ratios": compress_ratios,
    }


def pack_bindex_tensor(offset: int, length: int, dtype_id: int, shape: tuple[int, ...]) -> bytes:
    if length == 0:
        return b"\x00" * 64
    ndims = len(shape)
    if ndims > 4:
        raise ValueError(f"Tensor ndims {ndims} > 4")
    ne = [1, 1, 1, 1]
    for i, d in enumerate(shape):
        ne[i] = int(d)
    return struct.pack("<QQIIQQQQQ", offset, length, dtype_id, ndims, ne[0], ne[1], ne[2], ne[3], 0)


def stream_copy_and_hash(src_f: BinaryIO, src_offset: int, length: int, dst_f: BinaryIO) -> str:
    src_f.seek(src_offset)
    h = hashlib.sha256()
    remaining = length
    while remaining > 0:
        chunk = src_f.read(min(STREAM_CHUNK_BYTES, remaining))
        if not chunk:
            raise IOError(f"Unexpected EOF while streaming {length} bytes at offset {src_offset}")
        h.update(chunk)
        dst_f.write(chunk)
        remaining -= len(chunk)
    return h.hexdigest()


def pack_header_bytes(
    *,
    file_size: int,
    manifest_offset: int,
    manifest_length: int,
    bindex_offset: int,
    bindex_length: int,
    shared_offset: int,
    shared_length: int,
    experts_offset: int,
    experts_length: int,
    hp: dict[str, Any],
    n_shared_tensors: int,
    max_expert_extent_bytes: int,
    manifest_sha256: bytes,
) -> bytes:
    buf = bytearray(PAGE_SIZE)
    struct.pack_into(
        "<8sIIQQQQQQQQQ",
        buf,
        0x000,
        STORE_MAGIC,
        STORE_VERSION,
        ENDIAN_TAG,
        file_size,
        manifest_offset,
        manifest_length,
        bindex_offset,
        bindex_length,
        shared_offset,
        shared_length,
        experts_offset,
        experts_length,
    )
    struct.pack_into(
        "<24I10fII",
        buf,
        0x058,
        hp["n_layers"],
        hp["n_embd"],
        hp["vocab_size"],
        hp["n_heads"],
        hp["head_dim"],
        hp["rope_dim"],
        hp["q_lora_rank"],
        hp["o_group_count"],
        hp["o_lora_rank"],
        hp["sliding_window"],
        hp["indexer_n_heads"],
        hp["indexer_head_dim"],
        hp["indexer_top_k"],
        hp["moe_inter_dim"],
        hp["n_shared_experts"],
        hp["n_routed_experts"],
        hp["n_expert_used"],
        hp["n_hash_layers"],
        hp["hc_mult"],
        hp["hc_sinkhorn_iters"],
        hp["n_ctx_orig"],
        hp["bos_token_id"],
        hp["eos_token_id_0"],
        hp["eos_token_id_1"],
        hp["rms_norm_eps"],
        hp["hc_eps"],
        hp["routed_scaling_factor"],
        hp["swiglu_limit"],
        hp["rope_freq_base"],
        hp["compress_rope_freq_base"],
        hp["rope_freq_scale"],
        hp["yarn_beta_fast"],
        hp["yarn_beta_slow"],
        hp["yarn_ext_factor"],
        n_shared_tensors,
        max_expert_extent_bytes,
    )
    buf[0x100:0x120] = manifest_sha256
    for idx, ratio in enumerate(hp["compress_ratios"]):
        struct.pack_into("<H", buf, 0x120 + idx * 2, ratio)
    return bytes(buf)


def pack_store(gguf_entry: Path, store_out: Path) -> dict[str, Any]:
    shards = discover_gguf_shards(gguf_entry.resolve())
    merged_meta: dict[str, Any] = {}
    tensors_by_name: dict[str, GGUFTensorEntry] = {}
    ordered_tensors: list[GGUFTensorEntry] = []

    for idx, shard_path in enumerate(shards):
        meta, entries = parse_gguf_header(shard_path, idx)
        if idx == 0:
            merged_meta.update(meta)
        else:
            for k, v in meta.items():
                merged_meta.setdefault(k, v)
        for e in entries:
            if e.name in tensors_by_name:
                raise ValueError(f"Duplicate tensor {e.name} across GGUF shards")
            tensors_by_name[e.name] = e
            ordered_tensors.append(e)

    hp = extract_hparams(merged_meta, tensors_by_name)
    n_layers = hp["n_layers"]
    n_experts = hp["n_routed_experts"]

    # Partition GGUF tensors into shared tensors vs 3D routed-expert tensors.
    shared_entries: list[tuple[GGUFTensorEntry, int, int]] = []
    expert_src: dict[tuple[int, int], GGUFTensorEntry] = {}

    for entry in ordered_tensors:
        m = BLK_RE.match(entry.name)
        if m:
            layer_idx = int(m.group(1))
            rest = m.group(2)
            if layer_idx < n_layers and rest in EXPERT_PROJ_NAMES:
                proj_slot = EXPERT_PROJ_NAMES[rest]
                dims = (hp["n_embd"], hp["moe_inter_dim"])
                if rest == "ffn_down_exps.weight":
                    dims = dims[::-1]
                if not entry.matches_shape(*dims, n_experts):
                    raise ValueError(f"Expected {(*dims, n_experts)} for {entry.name}, got {entry.shape}")
                expert_src[(layer_idx, proj_slot)] = entry
                continue
            slot = LAYER_SLOTS.get(rest, -1) if layer_idx < n_layers else -1
            shared_entries.append((entry, layer_idx, slot))
        else:
            slot = GLOBAL_SLOTS.get(entry.name, -1)
            shared_entries.append((entry, -1, slot))

    for layer_idx in range(n_layers):
        for proj_slot, proj_name in ((0, "ffn_gate_exps.weight"), (1, "ffn_up_exps.weight"), (2, "ffn_down_exps.weight")):
            if (layer_idx, proj_slot) not in expert_src:
                raise KeyError(f"Missing routed expert tensor blk.{layer_idx}.{proj_name}")

    # Validate required global and per-layer shared tensors.
    for req_global in GLOBAL_SLOTS:
        if req_global not in tensors_by_name:
            raise KeyError(f"Missing required global tensor {req_global}")

    # attention.S reads these positional embeddings as contiguous float rows.
    # Check the GGUF directory before copying any weights or opening the output.
    for layer_idx, ratio in enumerate(hp["compress_ratios"]):
        if ratio == 0:
            continue
        widths = {"attn": hp["head_dim"]}
        if ratio == 4:
            widths = {"attn": 2 * hp["head_dim"], "indexer": 2 * hp["indexer_head_dim"]}
        for prefix, width in widths.items():
            name = f"blk.{layer_idx}.{prefix}_compressor_ape.weight"
            entry = tensors_by_name.get(name)
            if entry is None:
                raise KeyError(f"Missing required tensor {name}")
            if entry.dtype_id != 0 or not entry.matches_shape(width, ratio):
                actual = GGML_TYPES[entry.dtype_id][0]
                raise ValueError(f"{name} requires F32 {(width, ratio)}, got {actual} {entry.shape}")

    # Pre-plan relative offsets within Shared-Tensor Region and Routed-Expert Region.
    shared_rel_plan: list[tuple[GGUFTensorEntry, int, int, int]] = []
    cur_shared_rel = 0
    for entry, layer_idx, slot in shared_entries:
        cur_shared_rel = align_up(cur_shared_rel, CACHELINE_SIZE)
        shared_rel_plan.append((entry, layer_idx, slot, cur_shared_rel))
        cur_shared_rel += entry.nbytes
    shared_length = align_up(cur_shared_rel, PAGE_SIZE)

    expert_rel_plan: list[dict[str, Any]] = []
    cur_exp_rel = 0
    max_expert_extent_bytes = 0
    for layer_idx in range(n_layers):
        e_w1 = expert_src[(layer_idx, 0)]
        e_w3 = expert_src[(layer_idx, 1)]
        e_w2 = expert_src[(layer_idx, 2)]
        w1_slice = e_w1.nbytes // n_experts
        w3_slice = e_w3.nbytes // n_experts
        w2_slice = e_w2.nbytes // n_experts

        w1_rel = 0
        w3_rel = align_up(w1_rel + w1_slice, CACHELINE_SIZE)
        w2_rel = align_up(w3_rel + w3_slice, CACHELINE_SIZE)
        extent_aligned = align_up(w2_rel + w2_slice, PAGE_SIZE)
        max_expert_extent_bytes = max(max_expert_extent_bytes, extent_aligned)

        for eid in range(n_experts):
            expert_rel_plan.append(
                {
                    "layer": layer_idx,
                    "expert": eid,
                    "extent_rel_offset": cur_exp_rel,
                    "extent_aligned_length": extent_aligned,
                    "w1": (e_w1, w1_rel, w1_slice),
                    "w3": (e_w3, w3_rel, w3_slice),
                    "w2": (e_w2, w2_rel, w2_slice),
                }
            )
            cur_exp_rel += extent_aligned
    experts_length = cur_exp_rel

    bindex_length = 8 * 64 + n_layers * 32 * 64 + n_layers * n_experts * 64
    bindex_padded = align_up(bindex_length, PAGE_SIZE)

    # Size the manifest capacity deterministically with 64-hex-char dummy SHA-256 values
    # plus 8 KiB headroom so absolute section offsets are fixed prior to single-pass streaming.
    dummy_sha = "0" * 64
    dummy_tensors: list[dict[str, Any]] = []
    for entry, layer_idx, slot, rel_off in shared_rel_plan:
        dummy_tensors.append(
            {
                "name": entry.name,
                "region": "shared",
                "layer": layer_idx,
                "expert": -1,
                "slot": slot,
                "offset": 1 << 40,
                "length": entry.nbytes,
                "dtype": GGML_TYPES[entry.dtype_id][0],
                "dtype_id": entry.dtype_id,
                "shape": list(entry.shape),
                "sha256": dummy_sha,
                "source_gguf_tensor": entry.name,
                "source_shard": shards[entry.shard_index].name,
                "source_file_offset": entry.file_offset,
                "source_expert_index": -1,
            }
        )
    for item in expert_rel_plan:
        layer_idx = item["layer"]
        eid = item["expert"]
        for proj_label, proj_slot, key in (("ffn_gate_exps", 0, "w1"), ("ffn_up_exps", 1, "w3"), ("ffn_down_exps", 2, "w2")):
            src_e, sub_rel, sub_len = item[key]
            dummy_tensors.append(
                {
                    "name": f"blk.{layer_idx}.{proj_label}.{eid}.weight",
                    "region": "expert",
                    "layer": layer_idx,
                    "expert": eid,
                    "slot": proj_slot,
                    "offset": 1 << 40,
                    "length": sub_len,
                    "dtype": GGML_TYPES[src_e.dtype_id][0],
                    "dtype_id": src_e.dtype_id,
                    "shape": [src_e.shape[0], src_e.shape[1]],
                    "sha256": dummy_sha,
                    "source_gguf_tensor": src_e.name,
                    "source_shard": shards[src_e.shard_index].name,
                    "source_file_offset": src_e.file_offset + eid * sub_len,
                    "source_expert_index": eid,
                }
            )
    dummy_extents = [
        {
            "layer": item["layer"],
            "expert": item["expert"],
            "extent_offset": 1 << 40,
            "extent_aligned_length": item["extent_aligned_length"],
            "w1_rel_offset": item["w1"][1],
            "w1_length": item["w1"][2],
            "w1_dtype_id": item["w1"][0].dtype_id,
            "w3_rel_offset": item["w3"][1],
            "w3_length": item["w3"][2],
            "w3_dtype_id": item["w3"][0].dtype_id,
            "w2_rel_offset": item["w2"][1],
            "w2_length": item["w2"][2],
            "w2_dtype_id": item["w2"][0].dtype_id,
        }
        for item in expert_rel_plan
    ]
    dummy_manifest_obj = {
        "format": "SUBI4ST",
        "version": STORE_VERSION,
        "source_gguf_files": [{"name": p.name, "size_bytes": p.stat().st_size} for p in shards],
        "hparams": hp,
        "tensors": dummy_tensors,
        "expert_extents": dummy_extents,
    }
    est_manifest_bytes = len(json.dumps(dummy_manifest_obj, indent=2).encode("utf-8"))
    manifest_offset = PAGE_SIZE
    manifest_capacity = align_up(est_manifest_bytes + 2 * PAGE_SIZE, PAGE_SIZE)
    bindex_offset = manifest_offset + manifest_capacity
    shared_offset = bindex_offset + bindex_padded
    experts_offset = shared_offset + shared_length
    file_size = experts_offset + experts_length

    store_out.parent.mkdir(parents=True, exist_ok=True)

    global_bindex = [pack_bindex_tensor(0, 0, 0, ())] * 8
    layer_bindex = [[pack_bindex_tensor(0, 0, 0, ())] * 32 for _ in range(n_layers)]
    expert_bindex_parts: list[bytes] = []

    manifest_tensors: list[dict[str, Any]] = []
    manifest_extents: list[dict[str, Any]] = []

    shard_handles = [p.open("rb") for p in shards]
    try:
        with store_out.open("wb") as out_f:
            # Reserve [0 .. shared_offset) on disk, then stream shared + expert regions sequentially.
            out_f.seek(shared_offset)

            # Stream Section 3: Shared-Tensor Region.
            for entry, layer_idx, slot, rel_off in shared_rel_plan:
                target_off = shared_offset + rel_off
                cur_pos = out_f.tell()
                if target_off > cur_pos:
                    out_f.write(b"\x00" * (target_off - cur_pos))
                sha_hex = stream_copy_and_hash(
                    shard_handles[entry.shard_index],
                    entry.file_offset,
                    entry.nbytes,
                    out_f,
                )
                desc = pack_bindex_tensor(target_off, entry.nbytes, entry.dtype_id, entry.shape)
                if layer_idx == -1 and 0 <= slot < 8:
                    global_bindex[slot] = desc
                elif 0 <= layer_idx < n_layers and 0 <= slot < 32:
                    layer_bindex[layer_idx][slot] = desc

                manifest_tensors.append(
                    {
                        "name": entry.name,
                        "region": "shared",
                        "layer": layer_idx,
                        "expert": -1,
                        "slot": slot,
                        "offset": target_off,
                        "length": entry.nbytes,
                        "dtype": GGML_TYPES[entry.dtype_id][0],
                        "dtype_id": entry.dtype_id,
                        "shape": list(entry.shape),
                        "sha256": sha_hex,
                        "source_gguf_tensor": entry.name,
                        "source_shard": shards[entry.shard_index].name,
                        "source_file_offset": entry.file_offset,
                        "source_expert_index": -1,
                    }
                )

            cur_pos = out_f.tell()
            if experts_offset > cur_pos:
                out_f.write(b"\x00" * (experts_offset - cur_pos))

            # Stream Section 4: 4 KiB-aligned Routed-Expert Extents.
            for item in expert_rel_plan:
                layer_idx = item["layer"]
                eid = item["expert"]
                ext_off = experts_offset + item["extent_rel_offset"]
                ext_len = item["extent_aligned_length"]
                if out_f.tell() != ext_off:
                    raise RuntimeError(f"Extent alignment drift at layer {layer_idx} expert {eid}")

                for proj_label, proj_slot, key in (
                    ("ffn_gate_exps", 0, "w1"),
                    ("ffn_up_exps", 1, "w3"),
                    ("ffn_down_exps", 2, "w2"),
                ):
                    src_e, sub_rel, sub_len = item[key]
                    sub_abs_off = ext_off + sub_rel
                    cur_pos = out_f.tell()
                    if sub_abs_off > cur_pos:
                        out_f.write(b"\x00" * (sub_abs_off - cur_pos))
                    src_slice_off = src_e.file_offset + eid * sub_len
                    sha_hex = stream_copy_and_hash(
                        shard_handles[src_e.shard_index],
                        src_slice_off,
                        sub_len,
                        out_f,
                    )
                    manifest_tensors.append(
                        {
                            "name": f"blk.{layer_idx}.{proj_label}.{eid}.weight",
                            "region": "expert",
                            "layer": layer_idx,
                            "expert": eid,
                            "slot": proj_slot,
                            "offset": sub_abs_off,
                            "length": sub_len,
                            "dtype": GGML_TYPES[src_e.dtype_id][0],
                            "dtype_id": src_e.dtype_id,
                            "shape": [src_e.shape[0], src_e.shape[1]],
                            "sha256": sha_hex,
                            "source_gguf_tensor": src_e.name,
                            "source_shard": shards[src_e.shard_index].name,
                            "source_file_offset": src_slice_off,
                            "source_expert_index": eid,
                        }
                    )

                ext_end = ext_off + ext_len
                cur_pos = out_f.tell()
                if ext_end > cur_pos:
                    out_f.write(b"\x00" * (ext_end - cur_pos))

                w1_e, w1_rel, w1_len = item["w1"]
                w3_e, w3_rel, w3_len = item["w3"]
                w2_e, w2_rel, w2_len = item["w2"]
                expert_bindex_parts.append(
                    struct.pack(
                        "<QIIIIIIIIII16s",
                        ext_off,
                        ext_len,
                        w1_rel,
                        w1_len,
                        w1_e.dtype_id,
                        w3_rel,
                        w3_len,
                        w3_e.dtype_id,
                        w2_rel,
                        w2_len,
                        w2_e.dtype_id,
                        b"\x00" * 16,
                    )
                )
                manifest_extents.append(
                    {
                        "layer": layer_idx,
                        "expert": eid,
                        "extent_offset": ext_off,
                        "extent_aligned_length": ext_len,
                        "w1_rel_offset": w1_rel,
                        "w1_length": w1_len,
                        "w1_dtype_id": w1_e.dtype_id,
                        "w3_rel_offset": w3_rel,
                        "w3_length": w3_len,
                        "w3_dtype_id": w3_e.dtype_id,
                        "w2_rel_offset": w2_rel,
                        "w2_length": w2_len,
                        "w2_dtype_id": w2_e.dtype_id,
                    }
                )

            if out_f.tell() != file_size:
                raise RuntimeError(f"Final file size mismatch: expected {file_size}, got {out_f.tell()}")

            # Write Section 1: UTF-8 JSON Manifest.
            manifest_obj = {
                "format": "SUBI4ST",
                "version": STORE_VERSION,
                "source_gguf_files": [{"name": p.name, "size_bytes": p.stat().st_size} for p in shards],
                "hparams": hp,
                "tensors": manifest_tensors,
                "expert_extents": manifest_extents,
            }
            manifest_bytes = json.dumps(manifest_obj, indent=2).encode("utf-8")
            if len(manifest_bytes) > manifest_capacity:
                raise RuntimeError(
                    f"Manifest size {len(manifest_bytes)} exceeded reserved capacity {manifest_capacity}"
                )
            manifest_sha = hashlib.sha256(manifest_bytes).digest()

            out_f.seek(manifest_offset)
            out_f.write(manifest_bytes)
            out_f.write(b"\x00" * (manifest_capacity - len(manifest_bytes)))

            # Write Section 2: Binary Descriptor Table.
            bindex_blob = (
                b"".join(global_bindex)
                + b"".join(desc for row in layer_bindex for desc in row)
                + b"".join(expert_bindex_parts)
            )
            if len(bindex_blob) != bindex_length:
                raise RuntimeError(f"bindex length mismatch: {len(bindex_blob)} != {bindex_length}")
            out_f.seek(bindex_offset)
            out_f.write(bindex_blob)
            out_f.write(b"\x00" * (bindex_padded - bindex_length))

            # Write Section 0: Header.
            hdr = pack_header_bytes(
                file_size=file_size,
                manifest_offset=manifest_offset,
                manifest_length=len(manifest_bytes),
                bindex_offset=bindex_offset,
                bindex_length=bindex_length,
                shared_offset=shared_offset,
                shared_length=shared_length,
                experts_offset=experts_offset,
                experts_length=experts_length,
                hp=hp,
                n_shared_tensors=len(shared_rel_plan),
                max_expert_extent_bytes=max_expert_extent_bytes,
                manifest_sha256=manifest_sha,
            )
            out_f.seek(0)
            out_f.write(hdr)
            out_f.flush()
    finally:
        for h in shard_handles:
            h.close()

    return {
        "store_path": str(store_out.resolve()),
        "file_size_bytes": file_size,
        "shared_tensors": len(shared_rel_plan),
        "expert_extents": len(expert_rel_plan),
        "shared_bytes": shared_length,
        "experts_bytes": experts_length,
        "max_expert_extent_bytes": max_expert_extent_bytes,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Streaming GGUF -> SUBI4ST v1 expert-store repacker.")
    parser.add_argument("--gguf", type=Path, required=True, help="Source GGUF (or shard 00001-of-NNNNN.gguf)")
    parser.add_argument("--output", type=Path, required=True, help="Output .store path")
    args = parser.parse_args()

    summary = pack_store(args.gguf, args.output)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
