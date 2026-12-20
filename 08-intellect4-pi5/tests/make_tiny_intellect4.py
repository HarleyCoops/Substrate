"""Deterministic synthetic tiny INTELLECT-4 (LLM_ARCH_DEEPSEEK4) model generator.

Emits a valid GGUF v3 file exercising all 3 DeepSeek-V4-Flash / INTELLECT-4 attention tiers
(SWA ratio=0, CSA+LID ratio=4, HCA ratio=128), both MoE routing modes (token-ID hash tid2eid
and learned sqrtsoftplus + bias), 4-stream mHC Sinkhorn hyper-connections, clamped SwiGLU,
and the target I4-IQ1S-Q8 quantization dtypes (IQ1_S w1/w3, IQ2_XXS w2, Q8_0 shared 2D,
F32 norms/HC/router, I32 tid2eid), then optionally repacks it into a SUBI4ST v1 .store.
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import sys
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
STORE_DIR = HERE.parent / "store"
if str(STORE_DIR) not in sys.path:
    sys.path.insert(0, str(STORE_DIR))

import pack as store_pack  # noqa: E402
import verify as store_verify  # noqa: E402

GGML_F32 = 0
GGML_Q8_0 = 8
GGML_IQ2_XXS = 16
GGML_IQ1_S = 19
GGML_I32 = 26

GGUF_ALIGNMENT = 32


def align_up(val: int, align: int) -> int:
    return (val + align - 1) // align * align


def encode_q8_0(rng: np.random.Generator, shape_ne: tuple[int, ...], scale_std: float = 0.04) -> bytes:
    """Encode a random matrix with GGML dimensions shape_ne=(ne0, ne1, ...) into Q8_0 blocks."""
    ne0 = shape_ne[0]
    assert ne0 % 32 == 0
    n_rows = 1
    for d in shape_ne[1:]:
        n_rows *= d
    n_blocks = n_rows * (ne0 // 32)
    vals = rng.normal(0.0, scale_std, size=(n_blocks, 32)).astype(np.float32)
    amax = np.max(np.abs(vals), axis=1)
    d_f16 = np.where(amax > 0.0, amax / 127.0, 1e-4).astype(np.float16)
    d_f32 = d_f16.astype(np.float32)[:, None]
    qs = np.clip(np.round(vals / d_f32), -127, 127).astype(np.int8)

    dt = np.dtype([("d", "<f2"), ("qs", "i1", (32,))])
    blocks = np.empty(n_blocks, dtype=dt)
    blocks["d"] = d_f16
    blocks["qs"] = qs
    return blocks.tobytes()


def encode_iq1_s(rng: np.random.Generator, shape_ne: tuple[int, ...], d_max: float = 0.012) -> bytes:
    """Encode valid block_iq1_s (50 B / 256 elements) for GGML dimensions shape_ne."""
    ne0 = shape_ne[0]
    assert ne0 % 256 == 0
    n_rows = 1
    for d in shape_ne[1:]:
        n_rows *= d
    n_blocks = n_rows * (ne0 // 256)

    d_f16 = rng.uniform(0.003, d_max, size=n_blocks).astype(np.float16)
    qs = rng.integers(0, 256, size=(n_blocks, 32), dtype=np.uint8)
    # 11-bit grid indices 0..2047 are all valid in iq1s_grid[2048]; bits 12..14 scale, bit 15 delta sign.
    qh = rng.integers(0, 65536, size=(n_blocks, 8), dtype=np.uint16)

    dt = np.dtype([("d", "<f2"), ("qs", "u1", (32,)), ("qh", "<u2", (8,))])
    blocks = np.empty(n_blocks, dtype=dt)
    blocks["d"] = d_f16
    blocks["qs"] = qs
    blocks["qh"] = qh
    return blocks.tobytes()


def encode_iq2_xxs(rng: np.random.Generator, shape_ne: tuple[int, ...], d_max: float = 0.018) -> bytes:
    """Encode valid block_iq2_xxs (66 B / 256 elements) for GGML dimensions shape_ne."""
    ne0 = shape_ne[0]
    assert ne0 % 256 == 0
    n_rows = 1
    for d in shape_ne[1:]:
        n_rows *= d
    n_blocks = n_rows * (ne0 // 256)

    d_f16 = rng.uniform(0.004, d_max, size=n_blocks).astype(np.float16)
    # qs is 32 x uint16 == 8 x (aux32_0, aux32_1); every uint32 pair is a valid grid+sign+scale encoding.
    qs = rng.integers(0, 65536, size=(n_blocks, 32), dtype=np.uint16)

    dt = np.dtype([("d", "<f2"), ("qs", "<u2", (32,))])
    blocks = np.empty(n_blocks, dtype=dt)
    blocks["d"] = d_f16
    blocks["qs"] = qs
    return blocks.tobytes()


def encode_f32(arr: np.ndarray, shape_ne: tuple[int, ...]) -> bytes:
    """Serialize float32 array whose memory layout has ne0 contiguous (C-order reversed shape)."""
    c_shape = tuple(reversed(shape_ne))
    data = np.asarray(arr, dtype=np.float32).reshape(c_shape)
    return np.ascontiguousarray(data, dtype="<f4").tobytes()


def encode_i32(arr: np.ndarray, shape_ne: tuple[int, ...]) -> bytes:
    c_shape = tuple(reversed(shape_ne))
    data = np.asarray(arr, dtype=np.int32).reshape(c_shape)
    return np.ascontiguousarray(data, dtype="<i4").tobytes()


class GGUFv3Writer:
    """Minimal pure-Python GGUF v3 writer."""

    def __init__(self) -> None:
        self.kv: list[tuple[str, bytes]] = []
        self.tensors: list[tuple[str, tuple[int, ...], int, bytes]] = []

    @staticmethod
    def _pack_str(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    def add_str(self, key: str, val: str) -> None:
        self.kv.append((key, struct.pack("<I", 8) + self._pack_str(val)))

    def add_u32(self, key: str, val: int) -> None:
        self.kv.append((key, struct.pack("<II", 4, int(val))))

    def add_i32(self, key: str, val: int) -> None:
        self.kv.append((key, struct.pack("<Ii", 5, int(val))))

    def add_f32(self, key: str, val: float) -> None:
        self.kv.append((key, struct.pack("<If", 6, float(val))))

    def add_bool(self, key: str, val: bool) -> None:
        self.kv.append((key, struct.pack("<IB", 7, 1 if val else 0)))

    def add_arr_u32(self, key: str, vals: list[int]) -> None:
        body = struct.pack("<IIQ", 9, 4, len(vals)) + struct.pack(f"<{len(vals)}I", *vals)
        self.kv.append((key, body))

    def add_arr_i32(self, key: str, vals: list[int]) -> None:
        body = struct.pack("<IIQ", 9, 5, len(vals)) + struct.pack(f"<{len(vals)}i", *vals)
        self.kv.append((key, body))

    def add_arr_f32(self, key: str, vals: list[float]) -> None:
        body = struct.pack("<IIQ", 9, 6, len(vals)) + struct.pack(f"<{len(vals)}f", *vals)
        self.kv.append((key, body))

    def add_arr_str(self, key: str, vals: list[str]) -> None:
        parts = [struct.pack("<IIQ", 9, 8, len(vals))]
        for s in vals:
            parts.append(self._pack_str(s))
        self.kv.append((key, b"".join(parts)))

    def add_tensor(self, name: str, shape_ne: tuple[int, ...], dtype_id: int, raw: bytes) -> None:
        expected = store_pack.ggml_nbytes(dtype_id, shape_ne)
        if len(raw) != expected:
            raise ValueError(f"Tensor {name} raw bytes {len(raw)} != expected {expected}")
        self.tensors.append((name, shape_ne, dtype_id, raw))

    def write(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as f:
            f.write(b"GGUF")
            f.write(struct.pack("<IQQ", 3, len(self.tensors), len(self.kv)))
            for key, encoded in self.kv:
                f.write(self._pack_str(key))
                f.write(encoded)

            rel_offsets: list[int] = []
            cur_rel = 0
            for name, shape_ne, dtype_id, raw in self.tensors:
                cur_rel = align_up(cur_rel, GGUF_ALIGNMENT)
                rel_offsets.append(cur_rel)
                f.write(self._pack_str(name))
                f.write(struct.pack("<I", len(shape_ne)))
                for d in shape_ne:
                    f.write(struct.pack("<Q", int(d)))
                f.write(struct.pack("<IQ", dtype_id, cur_rel))
                cur_rel += len(raw)

            data_start = align_up(f.tell(), GGUF_ALIGNMENT)
            if data_start > f.tell():
                f.write(b"\x00" * (data_start - f.tell()))

            for (_, _, _, raw), rel in zip(self.tensors, rel_offsets):
                target = data_start + rel
                if target > f.tell():
                    f.write(b"\x00" * (target - f.tell()))
                f.write(raw)


def generate_tiny_model(
    gguf_path: Path,
    store_path: Path | None = None,
    seed: int = 20260417,
    vocab_size: int = 512,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)

    # Tiny architecture exercising SWA, CSA+LID, HCA, hash tid2eid, and learned routing.
    n_layers = 4
    compress_ratios = [0, 4, 4, 128]
    n_hash_layers = 2

    n_embd = 256
    n_heads = 4
    head_dim = 128
    rope_dim = 16
    q_lora_rank = 64
    o_groups = 2
    o_lora_rank = 64
    sliding_window = 8
    idx_heads = 4
    idx_dim = 64
    idx_topk = 3

    moe_inter = 256
    n_shared_experts = 1
    n_routed_experts = 16
    n_expert_used = 4

    hc_mult = 4
    hc_dim = hc_mult * n_embd
    hc_mix_dim = (2 + hc_mult) * hc_mult  # 24
    hc_sinkhorn_iters = 20
    hc_eps = 1e-6
    rms_eps = 1e-6
    routed_scale = 1.5
    swiglu_limit = 10.0

    w = GGUFv3Writer()
    arch = "deepseek4"
    w.add_str("general.architecture", arch)
    w.add_str("general.name", "tiny-intellect-4-synthetic")
    w.add_u32("general.alignment", GGUF_ALIGNMENT)
    w.add_u32("general.file_type", 32)  # MOSTLY_IQ1_S

    w.add_u32(f"{arch}.context_length", 65536)
    w.add_u32(f"{arch}.embedding_length", n_embd)
    w.add_u32(f"{arch}.embedding_length_out", hc_dim)
    w.add_u32(f"{arch}.block_count", n_layers)
    w.add_u32(f"{arch}.feed_forward_length", moe_inter)
    w.add_u32(f"{arch}.attention.head_count", n_heads)
    w.add_u32(f"{arch}.attention.head_count_kv", 1)
    w.add_u32(f"{arch}.attention.key_length", head_dim)
    w.add_u32(f"{arch}.attention.value_length", head_dim)
    w.add_f32(f"{arch}.attention.layer_norm_rms_epsilon", rms_eps)
    w.add_u32(f"{arch}.attention.q_lora_rank", q_lora_rank)
    w.add_u32(f"{arch}.attention.sliding_window", sliding_window)
    w.add_u32(f"{arch}.attention.output_group_count", o_groups)
    w.add_u32(f"{arch}.attention.output_lora_rank", o_lora_rank)
    w.add_arr_u32(f"{arch}.attention.compress_ratios", compress_ratios)
    w.add_f32(f"{arch}.attention.compress_rope_freq_base", 160000.0)

    w.add_u32(f"{arch}.attention.indexer.head_count", idx_heads)
    w.add_u32(f"{arch}.attention.indexer.key_length", idx_dim)
    w.add_u32(f"{arch}.attention.indexer.top_k", idx_topk)

    w.add_u32(f"{arch}.rope.dimension_count", rope_dim)
    w.add_f32(f"{arch}.rope.freq_base", 10000.0)
    w.add_str(f"{arch}.rope.scaling.type", "yarn")
    w.add_f32(f"{arch}.rope.scaling.factor", 16.0)
    w.add_u32(f"{arch}.rope.scaling.original_context_length", 4096)
    w.add_f32(f"{arch}.rope.scaling.yarn_beta_fast", 32.0)
    w.add_f32(f"{arch}.rope.scaling.yarn_beta_slow", 1.0)

    w.add_u32(f"{arch}.expert_count", n_routed_experts)
    w.add_u32(f"{arch}.expert_used_count", n_expert_used)
    w.add_u32(f"{arch}.expert_shared_count", n_shared_experts)
    w.add_u32(f"{arch}.expert_feed_forward_length", moe_inter)
    w.add_f32(f"{arch}.expert_weights_scale", routed_scale)
    w.add_bool(f"{arch}.expert_weights_norm", True)
    w.add_u32(f"{arch}.expert_gating_func", 4)  # LLAMA_EXPERT_GATING_FUNC_TYPE_SQRT_SOFTPLUS
    w.add_arr_f32(f"{arch}.swiglu_clamp_exp", [swiglu_limit] * n_layers)
    w.add_arr_f32(f"{arch}.swiglu_clamp_shexp", [swiglu_limit] * n_layers)

    w.add_u32(f"{arch}.hyper_connection.count", hc_mult)
    w.add_u32(f"{arch}.hyper_connection.sinkhorn_iterations", hc_sinkhorn_iters)
    w.add_f32(f"{arch}.hyper_connection.epsilon", hc_eps)
    w.add_u32(f"{arch}.hash_layer_count", n_hash_layers)

    # Minimal valid GPT-2 BPE vocabulary so llama.cpp loads vocab metadata cleanly.
    tokens = ["<bos>", "<eos>", "<|im_end|>"] + [f"tok{i:03d}" for i in range(3, vocab_size)]
    token_types = [3, 3, 3] + [1] * (vocab_size - 3)
    w.add_str("tokenizer.ggml.model", "gpt2")
    w.add_str("tokenizer.ggml.pre", "default")
    w.add_arr_str("tokenizer.ggml.tokens", tokens)
    w.add_arr_i32("tokenizer.ggml.token_type", token_types)
    w.add_arr_str("tokenizer.ggml.merges", [])
    w.add_u32("tokenizer.ggml.bos_token_id", 0)
    w.add_u32("tokenizer.ggml.eos_token_id", 1)
    w.add_u32("tokenizer.ggml.eot_token_id", 2)
    w.add_bool("tokenizer.ggml.add_bos_token", True)

    # Global trunk tensors.
    w.add_tensor("token_embd.weight", (n_embd, vocab_size), GGML_Q8_0, encode_q8_0(rng, (n_embd, vocab_size), 0.08))
    w.add_tensor(
        "output_hc_fn.weight",
        (hc_dim, hc_mult),
        GGML_F32,
        encode_f32(rng.normal(0.0, 0.04, size=(hc_mult, hc_dim)), (hc_dim, hc_mult)),
    )
    w.add_tensor(
        "output_hc_base.weight",
        (hc_mult,),
        GGML_F32,
        encode_f32(rng.normal(0.0, 0.1, size=(hc_mult,)), (hc_mult,)),
    )
    w.add_tensor(
        "output_hc_scale.weight",
        (1,),
        GGML_F32,
        encode_f32(np.array([0.2], dtype=np.float32), (1,)),
    )
    w.add_tensor(
        "output_norm.weight",
        (n_embd,),
        GGML_F32,
        encode_f32(1.0 + rng.normal(0.0, 0.05, size=(n_embd,)), (n_embd,)),
    )
    w.add_tensor("output.weight", (n_embd, vocab_size), GGML_Q8_0, encode_q8_0(rng, (n_embd, vocab_size), 0.06))

    # Per-layer trunk tensors.
    o_group_in = (n_heads // o_groups) * head_dim  # 256
    o_total_lora = o_groups * o_lora_rank          # 128

    for il in range(n_layers):
        ratio = compress_ratios[il]
        w.add_tensor(
            f"blk.{il}.hc_attn_fn.weight",
            (hc_dim, hc_mix_dim),
            GGML_F32,
            encode_f32(rng.normal(0.0, 0.04, size=(hc_mix_dim, hc_dim)), (hc_dim, hc_mix_dim)),
        )
        w.add_tensor(
            f"blk.{il}.hc_attn_base.weight",
            (hc_mix_dim,),
            GGML_F32,
            encode_f32(rng.normal(0.0, 0.15, size=(hc_mix_dim,)), (hc_mix_dim,)),
        )
        w.add_tensor(
            f"blk.{il}.hc_attn_scale.weight",
            (3,),
            GGML_F32,
            encode_f32(rng.uniform(0.08, 0.25, size=(3,)), (3,)),
        )

        w.add_tensor(
            f"blk.{il}.attn_norm.weight",
            (n_embd,),
            GGML_F32,
            encode_f32(1.0 + rng.normal(0.0, 0.05, size=(n_embd,)), (n_embd,)),
        )
        w.add_tensor(
            f"blk.{il}.attn_sinks.weight",
            (n_heads,),
            GGML_F32,
            encode_f32(rng.normal(-0.5, 0.4, size=(n_heads,)), (n_heads,)),
        )
        w.add_tensor(f"blk.{il}.attn_q_a.weight", (n_embd, q_lora_rank), GGML_Q8_0, encode_q8_0(rng, (n_embd, q_lora_rank)))
        w.add_tensor(
            f"blk.{il}.attn_q_a_norm.weight",
            (q_lora_rank,),
            GGML_F32,
            encode_f32(1.0 + rng.normal(0.0, 0.05, size=(q_lora_rank,)), (q_lora_rank,)),
        )
        w.add_tensor(
            f"blk.{il}.attn_q_b.weight",
            (q_lora_rank, n_heads * head_dim),
            GGML_Q8_0,
            encode_q8_0(rng, (q_lora_rank, n_heads * head_dim)),
        )
        w.add_tensor(f"blk.{il}.attn_kv.weight", (n_embd, head_dim), GGML_Q8_0, encode_q8_0(rng, (n_embd, head_dim)))
        w.add_tensor(
            f"blk.{il}.attn_kv_a_norm.weight",
            (head_dim,),
            GGML_F32,
            encode_f32(1.0 + rng.normal(0.0, 0.05, size=(head_dim,)), (head_dim,)),
        )
        w.add_tensor(
            f"blk.{il}.attn_output_a.weight",
            (o_group_in, o_total_lora),
            GGML_Q8_0,
            encode_q8_0(rng, (o_group_in, o_total_lora)),
        )
        w.add_tensor(
            f"blk.{il}.attn_output_b.weight",
            (o_total_lora, n_embd),
            GGML_Q8_0,
            encode_q8_0(rng, (o_total_lora, n_embd)),
        )

        if ratio != 0:
            coff = 2 if ratio == 4 else 1
            comp_w = coff * head_dim
            w.add_tensor(
                f"blk.{il}.attn_compressor_kv.weight",
                (n_embd, comp_w),
                GGML_Q8_0,
                encode_q8_0(rng, (n_embd, comp_w)),
            )
            w.add_tensor(
                f"blk.{il}.attn_compressor_gate.weight",
                (n_embd, comp_w),
                GGML_Q8_0,
                encode_q8_0(rng, (n_embd, comp_w)),
            )
            w.add_tensor(
                f"blk.{il}.attn_compressor_ape.weight",
                (comp_w, ratio),
                GGML_F32,
                encode_f32(rng.normal(0.0, 0.08, size=(ratio, comp_w)), (comp_w, ratio)),
            )
            w.add_tensor(
                f"blk.{il}.attn_compressor_norm.weight",
                (head_dim,),
                GGML_F32,
                encode_f32(1.0 + rng.normal(0.0, 0.05, size=(head_dim,)), (head_dim,)),
            )
            if ratio == 4:
                w.add_tensor(
                    f"blk.{il}.indexer.attn_q_b.weight",
                    (q_lora_rank, idx_heads * idx_dim),
                    GGML_Q8_0,
                    encode_q8_0(rng, (q_lora_rank, idx_heads * idx_dim)),
                )
                w.add_tensor(
                    f"blk.{il}.indexer.proj.weight",
                    (n_embd, idx_heads),
                    GGML_Q8_0,
                    encode_q8_0(rng, (n_embd, idx_heads)),
                )
                w.add_tensor(
                    f"blk.{il}.indexer_compressor_kv.weight",
                    (n_embd, 2 * idx_dim),
                    GGML_Q8_0,
                    encode_q8_0(rng, (n_embd, 2 * idx_dim)),
                )
                w.add_tensor(
                    f"blk.{il}.indexer_compressor_gate.weight",
                    (n_embd, 2 * idx_dim),
                    GGML_Q8_0,
                    encode_q8_0(rng, (n_embd, 2 * idx_dim)),
                )
                w.add_tensor(
                    f"blk.{il}.indexer_compressor_ape.weight",
                    (2 * idx_dim, 4),
                    GGML_F32,
                    encode_f32(rng.normal(0.0, 0.08, size=(4, 2 * idx_dim)), (2 * idx_dim, 4)),
                )
                w.add_tensor(
                    f"blk.{il}.indexer_compressor_norm.weight",
                    (idx_dim,),
                    GGML_F32,
                    encode_f32(1.0 + rng.normal(0.0, 0.05, size=(idx_dim,)), (idx_dim,)),
                )

        w.add_tensor(
            f"blk.{il}.hc_ffn_fn.weight",
            (hc_dim, hc_mix_dim),
            GGML_F32,
            encode_f32(rng.normal(0.0, 0.04, size=(hc_mix_dim, hc_dim)), (hc_dim, hc_mix_dim)),
        )
        w.add_tensor(
            f"blk.{il}.hc_ffn_base.weight",
            (hc_mix_dim,),
            GGML_F32,
            encode_f32(rng.normal(0.0, 0.15, size=(hc_mix_dim,)), (hc_mix_dim,)),
        )
        w.add_tensor(
            f"blk.{il}.hc_ffn_scale.weight",
            (3,),
            GGML_F32,
            encode_f32(rng.uniform(0.08, 0.25, size=(3,)), (3,)),
        )
        w.add_tensor(
            f"blk.{il}.ffn_norm.weight",
            (n_embd,),
            GGML_F32,
            encode_f32(1.0 + rng.normal(0.0, 0.05, size=(n_embd,)), (n_embd,)),
        )
        # Separate router rows clearly so top-k ordering has no near-ties under FP32 rounding.
        router_w = rng.normal(0.0, 0.35, size=(n_routed_experts, n_embd)).astype(np.float32)
        w.add_tensor(
            f"blk.{il}.ffn_gate_inp.weight",
            (n_embd, n_routed_experts),
            GGML_F32,
            encode_f32(router_w, (n_embd, n_routed_experts)),
        )
        if il < n_hash_layers:
            tid2eid = np.empty((vocab_size, n_expert_used), dtype=np.int32)
            for tid in range(vocab_size):
                tid2eid[tid] = rng.choice(n_routed_experts, size=n_expert_used, replace=False)
            w.add_tensor(
                f"blk.{il}.ffn_gate_tid2eid.weight",
                (n_expert_used, vocab_size),
                GGML_I32,
                encode_i32(tid2eid, (n_expert_used, vocab_size)),
            )
        else:
            # Spread bias slightly across experts so argsort_top_k has unambiguous margins.
            bias = (np.linspace(-0.25, 0.25, n_routed_experts) + rng.normal(0.0, 0.03, size=n_routed_experts)).astype(
                np.float32
            )
            w.add_tensor(
                f"blk.{il}.exp_probs_b.bias",
                (n_routed_experts,),
                GGML_F32,
                encode_f32(bias, (n_routed_experts,)),
            )

        # Shared expert (Q8_0) and routed experts (IQ1_S w1/w3 + IQ2_XXS w2).
        w.add_tensor(f"blk.{il}.ffn_gate_shexp.weight", (n_embd, moe_inter), GGML_Q8_0, encode_q8_0(rng, (n_embd, moe_inter)))
        w.add_tensor(f"blk.{il}.ffn_up_shexp.weight", (n_embd, moe_inter), GGML_Q8_0, encode_q8_0(rng, (n_embd, moe_inter)))
        w.add_tensor(f"blk.{il}.ffn_down_shexp.weight", (moe_inter, n_embd), GGML_Q8_0, encode_q8_0(rng, (moe_inter, n_embd)))

        w.add_tensor(
            f"blk.{il}.ffn_gate_exps.weight",
            (n_embd, moe_inter, n_routed_experts),
            GGML_IQ1_S,
            encode_iq1_s(rng, (n_embd, moe_inter, n_routed_experts)),
        )
        w.add_tensor(
            f"blk.{il}.ffn_up_exps.weight",
            (n_embd, moe_inter, n_routed_experts),
            GGML_IQ1_S,
            encode_iq1_s(rng, (n_embd, moe_inter, n_routed_experts)),
        )
        w.add_tensor(
            f"blk.{il}.ffn_down_exps.weight",
            (moe_inter, n_embd, n_routed_experts),
            GGML_IQ2_XXS,
            encode_iq2_xxs(rng, (moe_inter, n_embd, n_routed_experts)),
        )

    w.write(gguf_path)
    out: dict[str, Any] = {
        "gguf_path": str(gguf_path.resolve()),
        "gguf_size_bytes": gguf_path.stat().st_size,
        "gguf_tensors": len(w.tensors),
    }
    if store_path is not None:
        pack_summary = store_pack.pack_store(gguf_path, store_path)
        verify_summary = store_verify.verify_store(store_path, gguf_path)
        out["pack"] = pack_summary
        out["verify"] = verify_summary
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate deterministic tiny synthetic INTELLECT-4 GGUF and .store.")
    parser.add_argument("--gguf", type=Path, required=True, help="Output synthetic GGUF path")
    parser.add_argument("--store", type=Path, default=None, help="Optional output SUBI4ST .store path")
    parser.add_argument("--seed", type=int, default=20260417, help="RNG seed")
    args = parser.parse_args()

    res = generate_tiny_model(args.gguf, args.store, seed=args.seed)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
