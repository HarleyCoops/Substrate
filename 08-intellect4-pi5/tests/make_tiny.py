#!/usr/bin/env python3
"""Make a tiny random model with the INTELLECT-4 structure, as a quantized GGUF.

    python3 make_tiny.py OUT.gguf

The output is deterministic: the same bytes on each machine. The random
numbers come from an integer generator, and the float steps use only IEEE
basic operations. The tests compare the SHA-256 of the file with a constant.

The model has no meaning. Its purpose is to give the packer, the reference
engine and the assembly engine the same tensor names, types and code paths as
the real model:
  5 layers: 2 sliding-window, 1 compressed (ratio 4, with indexer),
            1 heavily compressed (ratio 128), 1 compressed (ratio 4)
  layers 0 to 2 are hash-routed, layers 3 and 4 have a learned router
  routed experts IQ1_S, other matrices Q8_0, router BF16, small tensors F32
"""
import hashlib
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'store'))
sys.path.insert(0, os.path.join(HERE, '..', 'ref'))

import gguf      # noqa: E402
import quants    # noqa: E402

F32 = np.float32

DIMS = dict(
    n_layer=5, n_embd=256, n_head=4, head_dim=128, n_rot=16, q_rank=64, o_groups=2, o_rank=32,
    n_ff=256, n_expert=8, n_used=2, n_vocab=1024, window=8, idx_heads=4, idx_dim=64, idx_topk=8,
    n_hash=3, ratios=[0, 0, 4, 128, 4],
)
SEED = 4


class Rng:
    """splitmix64 on a counter. Integer arithmetic only, so each platform gives the same stream."""

    def __init__(self, seed):
        self.state = np.uint64(seed)
        self.count = np.uint64(0)

    def u64(self, n):
        with np.errstate(over='ignore'):
            z = (np.arange(1, n + 1, dtype=np.uint64) + self.count)*np.uint64(0x9E3779B97F4A7C15) + self.state
            self.count += np.uint64(n)
            z = (z ^ (z >> np.uint64(30)))*np.uint64(0xBF58476D1CE4E5B9)
            z = (z ^ (z >> np.uint64(27)))*np.uint64(0x94D049BB133111EB)
            return z ^ (z >> np.uint64(31))

    def normal(self, *shape):
        """Approximate N(0, 1): sum of four 16-bit uniform integers, centered and scaled. Exact in float32."""
        n = int(np.prod(shape))
        z = self.u64(n)
        total = sum(((z >> np.uint64(16*i)) & np.uint64(0xFFFF)).astype(np.int64) for i in range(4))
        # one 16-bit uniform has variance (2^32 - 1)/12; four have std 37837.2
        return ((total - 131070).astype(F32)*F32(1.0/37837.0)).astype(F32).reshape(shape)

    def integers(self, n, bound):
        return (self.u64(n) % np.uint64(bound)).astype(np.int64)


def make_tensors(dims=DIMS, seed=SEED):
    """Return a list of (name, ggml dims, type name, bytes)."""
    d = dict(dims)
    rng = Rng(seed)
    H, NH, HD, QR, OG, OR = d['n_embd'], d['n_head'], d['head_dim'], d['q_rank'], d['o_groups'], d['o_rank']
    FF, NE, K, V, IH, ID = d['n_ff'], d['n_expert'], d['n_used'], d['n_vocab'], d['idx_heads'], d['idx_dim']
    out = []

    def f32(name, values):
        values = np.asarray(values, dtype=F32)
        out.append((name, (values.size,), 'F32', values.tobytes()))

    def q8(name, n_in, n_out, gain=1.0):
        """Matrix with rows of length n_in (ggml dims [n_in, n_out])."""
        w = rng.normal(n_out, n_in)*F32(gain/np.sqrt(n_in))
        out.append((name, (n_in, n_out), 'Q8_0', quants.q8_0_encode(w)))

    def norm(name, n):
        f32(name, F32(1.0) + F32(0.1)*rng.normal(n))

    def iq1s(name, n_in, n_out):
        """Stacked experts [n_in, n_out, NE]: random codebook indices, scales and signs."""
        blocks = n_in*n_out*NE//256
        raw = np.zeros(blocks, dtype=quants.IQ1S_DTYPE)
        jitter = (rng.integers(blocks, 1024).astype(F32)/F32(1024) + F32(0.5))
        raw['d'] = (jitter*F32(0.14/np.sqrt(n_in))).astype(np.float16)
        raw['qs'] = rng.integers(blocks*32, 256).reshape(blocks, 32)
        raw['qh'] = rng.integers(blocks*8, 65536).reshape(blocks, 8)
        out.append((name, (n_in, n_out, NE), 'IQ1_S', raw.tobytes()))

    def hc(prefix, n_mix):
        q8(prefix + '_fn.weight', 4*H, n_mix, gain=2.0)
        base = rng.normal(n_mix)
        if n_mix == 24:
            # the 16 combination values start near a permutation, as a trained model has
            base[8:] += (F32(3.0)*np.eye(4, dtype=F32)).reshape(-1)
        f32(prefix + '_base.weight', base)
        f32(prefix + '_scale.weight', F32(1.0) + F32(0.25)*rng.normal(3 if n_mix == 24 else 1))

    q8('token_embd.weight', H, V, gain=float(np.sqrt(H)))
    q8('output.weight', H, V, gain=4.0)
    norm('output_norm.weight', H)
    hc('output_hc', 4)

    for layer in range(d['n_layer']):
        p = f'blk.{layer}.'
        ratio = d['ratios'][layer]
        norm(p + 'attn_norm.weight', H)
        f32(p + 'attn_sinks.weight', rng.normal(NH))
        q8(p + 'attn_q_a.weight', H, QR)
        norm(p + 'attn_q_a_norm.weight', QR)
        q8(p + 'attn_q_b.weight', QR, NH*HD, gain=3.0)
        q8(p + 'attn_kv.weight', H, HD)
        norm(p + 'attn_kv_a_norm.weight', HD)
        q8(p + 'attn_output_a.weight', NH*HD//OG, OR*OG)
        q8(p + 'attn_output_b.weight', OG*OR, H)
        hc(p + 'hc_attn', 24)
        hc(p + 'hc_ffn', 24)
        norm(p + 'ffn_norm.weight', H)
        gate = rng.normal(NE, H)*F32(2.0/np.sqrt(H))
        out.append((p + 'ffn_gate_inp.weight', (H, NE), 'BF16', quants.bf16_encode(gate).tobytes()))
        if layer < d['n_hash']:
            first = rng.integers(V, NE)
            step = rng.integers(V, NE - 1) + 1
            table = np.stack([(first + k*step) % NE for k in range(K)], axis=1).astype('<i4')
            out.append((p + 'ffn_gate_tid2eid.weight', (K, V), 'I32', table.tobytes()))
        else:
            f32(p + 'exp_probs_b.bias', F32(0.5)*rng.normal(NE))
        q8(p + 'ffn_gate_shexp.weight', H, FF)
        q8(p + 'ffn_down_shexp.weight', FF, H)
        q8(p + 'ffn_up_shexp.weight', H, FF)
        iq1s(p + 'ffn_gate_exps.weight', H, FF)
        iq1s(p + 'ffn_down_exps.weight', FF, H)
        iq1s(p + 'ffn_up_exps.weight', H, FF)
        if ratio:
            coff = 2 if ratio == 4 else 1
            q8(p + 'attn_compressor_kv.weight', H, coff*HD)
            q8(p + 'attn_compressor_gate.weight', H, coff*HD, gain=2.0)
            q8(p + 'attn_compressor_ape.weight', coff*HD, ratio, gain=float(np.sqrt(coff*HD)))
            norm(p + 'attn_compressor_norm.weight', HD)
        if ratio == 4:
            q8(p + 'indexer_compressor_kv.weight', H, 2*ID)
            q8(p + 'indexer_compressor_gate.weight', H, 2*ID, gain=2.0)
            q8(p + 'indexer_compressor_ape.weight', 2*ID, ratio, gain=float(np.sqrt(2*ID)))
            norm(p + 'indexer_compressor_norm.weight', ID)
            q8(p + 'indexer.proj.weight', H, IH)
            q8(p + 'indexer.attn_q_b.weight', QR, IH*ID, gain=3.0)
    return out


def make_meta(dims=DIMS):
    d = dict(dims)
    L, V = d['n_layer'], d['n_vocab']
    a = 'deepseek4.'
    tokens = ['<bos>', '<eos>', '<pad>'] + [f't{i}' for i in range(3, V)]
    return {
        'general.architecture': 'deepseek4',
        'general.type': 'model',
        'general.name': 'I4 tiny random test model',
        a + 'block_count': L,
        a + 'context_length': 4096,
        a + 'embedding_length': d['n_embd'],
        a + 'attention.head_count': d['n_head'],
        a + 'attention.head_count_kv': 1,
        a + 'rope.freq_base': 10000.0,
        a + 'attention.layer_norm_rms_epsilon': 1e-6,
        a + 'expert_count': d['n_expert'],
        a + 'expert_used_count': d['n_used'],
        a + 'expert_gating_func': 4,
        a + 'attention.key_length': d['head_dim'],
        a + 'attention.value_length': d['head_dim'],
        a + 'rope.dimension_count': d['n_rot'],
        a + 'attention.q_lora_rank': d['q_rank'],
        a + 'attention.sliding_window': d['window'],
        a + 'expert_feed_forward_length': d['n_ff'],
        a + 'expert_shared_count': 1,
        a + 'expert_weights_scale': 1.5,
        a + 'expert_weights_norm': True,
        a + 'swiglu_clamp_exp': [10.0]*L,
        a + 'swiglu_clamp_shexp': [10.0]*L,
        a + 'attention.indexer.head_count': d['idx_heads'],
        a + 'attention.indexer.key_length': d['idx_dim'],
        a + 'attention.indexer.top_k': d['idx_topk'],
        a + 'attention.output_group_count': d['o_groups'],
        a + 'attention.output_lora_rank': d['o_rank'],
        a + 'attention.compress_ratios': list(d['ratios']),
        a + 'attention.compress_rope_freq_base': 160000.0,
        a + 'hyper_connection.count': 4,
        a + 'hyper_connection.sinkhorn_iterations': 20,
        a + 'hyper_connection.epsilon': 1e-6,
        a + 'hash_layer_count': d['n_hash'],
        a + 'embedding_length_out': 4*d['n_embd'],
        a + 'rope.scaling.type': 'yarn',
        a + 'rope.scaling.factor': 16.0,
        a + 'rope.scaling.original_context_length': 65536,
        a + 'rope.scaling.yarn_beta_fast': 32.0,
        a + 'rope.scaling.yarn_beta_slow': 1.0,
        'tokenizer.ggml.model': 'gpt2',
        'tokenizer.ggml.pre': 'joyai-llm',
        'tokenizer.ggml.tokens': tokens,
        'tokenizer.ggml.token_type': [3, 3, 3] + [1]*(V - 3),
        'tokenizer.ggml.merges': ['t 3', 't 4'],
        'tokenizer.ggml.bos_token_id': 0,
        'tokenizer.ggml.eos_token_id': 1,
        'tokenizer.ggml.padding_token_id': 2,
        'tokenizer.ggml.add_bos_token': False,
        'tokenizer.ggml.add_eos_token': False,
        'general.quantization_version': 2,
        'general.file_type': 7,
    }


def write_tiny(path, dims=DIMS, seed=SEED):
    gguf.write(path, make_meta(dims), make_tensors(dims, seed))
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


if __name__ == '__main__':
    if len(sys.argv) != 2:
        sys.exit('usage: make_tiny.py OUT.gguf')
    print(f'{write_tiny(sys.argv[1])}  {sys.argv[1]}')
