"""Model constants for the store header: GGUF metadata and derived RoPE values.

The derived values follow the float32 arithmetic of the reference
(ggml `ggml_compute_forward_rope_flt`, `ggml_rope_yarn_corr_dims`,
`rope_yarn`). Each operation is done in double precision and rounded to
float32, which gives the float32 result for one operation at a time.
"""
import math
import struct

import format as fmt

ARCH = 'deepseek4'


def f32(x):
    return struct.unpack('<f', struct.pack('<f', x))[0]


def f32_bits(x):
    return struct.unpack('<I', struct.pack('<f', x))[0]


class StoreError(ValueError):
    pass


def _key(meta, name, default=None):
    value = meta.get(f'{ARCH}.{name}', default)
    if value is None:
        raise StoreError(f'GGUF metadata key {ARCH}.{name} is missing')
    return value


def _one(value, what):
    """Per-layer arrays must hold one value. The engine has one constant per model."""
    if isinstance(value, list):
        if len(set(value)) != 1:
            raise StoreError(f'{what}: the layers have different values, the engine supports one value')
        return value[0]
    return value


def theta_scale(base, n_rot):
    return f32(math.pow(f32(base), f32(-2.0/n_rot)))


def yarn_ramp(n_rot, n_ctx_orig, base, beta_fast, beta_slow, ext_factor=1.0):
    """Mix factor per rotation pair: 1 keeps the original angle, 0 uses the scaled angle."""
    def corr_dim(beta):
        inner = f32(n_ctx_orig/f32(f32(f32(beta)*2.0)*f32(math.pi)))
        num = f32(n_rot*f32(math.log(inner)))
        den = f32(2.0*f32(math.log(f32(base))))
        return f32(num/den)

    low = max(0.0, math.floor(corr_dim(beta_fast)))
    high = min(float(n_rot - 1), math.ceil(corr_dim(beta_slow)))
    span = max(f32(0.001), f32(high - low))
    out = []
    for pair in range(n_rot//2):
        y = f32(f32(pair - low)/span)
        out.append(f32(f32(1.0 - min(1.0, max(0.0, y)))*f32(ext_factor)))
    return out


def yarn_mscale(freq_scale):
    """attn_factor times the magnitude scale of rope_yarn. The product is 1 or 1 ulp from it."""
    term = f32(1.0 + f32(f32(0.1)*f32(math.log(f32(1.0/freq_scale)))))
    return f32(f32(1.0/term)*term)


def model_constants(meta):
    """Return (header dict, ramp list) from GGUF metadata."""
    if meta.get('general.architecture') != ARCH:
        raise StoreError(f'general.architecture is {meta.get("general.architecture")!r}, expected {ARCH!r}')
    n_layer = _key(meta, 'block_count')
    ratios = list(_key(meta, 'attention.compress_ratios'))[:n_layer]
    if len(ratios) != n_layer or any(r not in (0, 4, 128) for r in ratios):
        raise StoreError(f'compress_ratios {ratios} are not supported')
    n_rot = _key(meta, 'rope.dimension_count')
    if n_rot % 2 or n_rot//2 > fmt.MAX_ROT_PAIRS:
        raise StoreError(f'rope.dimension_count {n_rot} is not supported')
    if _key(meta, 'hyper_connection.count') != 4:
        raise StoreError('hyper_connection.count must be 4')
    if _key(meta, 'expert_gating_func') != 4 or not _key(meta, 'expert_weights_norm'):
        raise StoreError('the engine supports sqrt-softplus gating with weight normalization only')
    if _key(meta, 'expert_shared_count') != 1:
        raise StoreError('expert_shared_count must be 1')
    tokens = meta.get('tokenizer.ggml.tokens')
    if tokens is None:
        raise StoreError('tokenizer.ggml.tokens is missing')

    base = _key(meta, 'rope.freq_base')
    base_comp = _key(meta, 'attention.compress_rope_freq_base')
    scaling = meta.get(f'{ARCH}.rope.scaling.type', 'none')
    head = {
        'n_layer': n_layer,
        'n_embd': _key(meta, 'embedding_length'),
        'n_head': _key(meta, 'attention.head_count'),
        'head_dim': _key(meta, 'attention.key_length'),
        'n_rot': n_rot,
        'q_rank': _key(meta, 'attention.q_lora_rank'),
        'o_groups': _key(meta, 'attention.output_group_count'),
        'o_rank': _key(meta, 'attention.output_lora_rank'),
        'n_ff': _one(_key(meta, 'expert_feed_forward_length'), 'expert_feed_forward_length'),
        'n_expert': _key(meta, 'expert_count'),
        'n_expert_used': _key(meta, 'expert_used_count'),
        'n_vocab': len(tokens),
        'window': _key(meta, 'attention.sliding_window'),
        'idx_heads': _key(meta, 'attention.indexer.head_count'),
        'idx_dim': _key(meta, 'attention.indexer.key_length'),
        'idx_topk': _key(meta, 'attention.indexer.top_k'),
        'hc_mult': 4,
        'sinkhorn_iters': _key(meta, 'hyper_connection.sinkhorn_iterations'),
        'n_hash': _key(meta, 'hash_layer_count'),
        'bos': meta.get('tokenizer.ggml.bos_token_id', 0),
        'eos': meta.get('tokenizer.ggml.eos_token_id', 1),
        'ctx_train': _key(meta, 'context_length'),
        'norm_eps': _key(meta, 'attention.layer_norm_rms_epsilon'),
        'hc_eps': _key(meta, 'hyper_connection.epsilon'),
        'clamp_exp': _one(_key(meta, 'swiglu_clamp_exp'), 'swiglu_clamp_exp'),
        'clamp_shexp': _one(_key(meta, 'swiglu_clamp_shexp', _key(meta, 'swiglu_clamp_exp')), 'swiglu_clamp_shexp'),
        'weights_scale': _key(meta, 'expert_weights_scale'),
        'rope_base': base,
        'rope_base_comp': base_comp,
        'theta_scale': theta_scale(base, n_rot),
        'theta_scale_comp': theta_scale(base_comp, n_rot),
    }
    if scaling == 'yarn':
        factor = _key(meta, 'rope.scaling.factor')
        freq_scale = f32(1.0/factor)
        head['yarn'] = 1
        head['freq_scale_comp'] = freq_scale
        head['mscale_comp'] = yarn_mscale(freq_scale)
        ramp = yarn_ramp(n_rot, _key(meta, 'rope.scaling.original_context_length'), base_comp,
                         meta.get(f'{ARCH}.rope.scaling.yarn_beta_fast', 32.0),
                         meta.get(f'{ARCH}.rope.scaling.yarn_beta_slow', 1.0))
    elif scaling == 'none':
        head['yarn'] = 0
        head['freq_scale_comp'] = 1.0
        head['mscale_comp'] = 1.0
        ramp = [0.0]*(n_rot//2)
    else:
        raise StoreError(f'rope scaling type {scaling!r} is not supported')
    return head, ramp, ratios
