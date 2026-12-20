"""Expert store format, version 1. Constants and binary layout.

FORMAT.md is the specification. This module is the one place where the Python
tools get offsets and codes. `python3 format.py --inc` prints the same
constants as GAS `.equ` lines for the assembly engine (engine/store.inc).
"""
import struct
import sys

MAGIC = b'I4STORE\0'
VERSION = 1
PAGE = 4096
HEADER_BYTES = PAGE

# dtype codes are the ggml type ids
F32, Q8_0, IQ1_S, I32, BF16 = 0, 8, 19, 26, 30
DTYPE_NAME = {F32: 'F32', Q8_0: 'Q8_0', IQ1_S: 'IQ1_S', I32: 'I32', BF16: 'BF16'}

# ---- header ---------------------------------------------------------------
# name, struct code. Order is the file order. Offsets are computed below.
HEADER_FIELDS = [
    ('magic', '8s'), ('version', 'I'), ('header_bytes', 'I'),
    ('file_bytes', 'Q'),
    ('index_off', 'Q'), ('index_bytes', 'Q'),
    ('manifest_off', 'Q'), ('manifest_bytes', 'Q'),
    ('shared_off', 'Q'), ('shared_bytes', 'Q'),
    ('expert_off', 'Q'), ('expert_bytes', 'Q'),
    ('manifest_sha256', '32s'), ('index_sha256', '32s'), ('source_dir_sha256', '32s'),
    ('source_bytes', 'Q'),
    # model dimensions
    ('n_layer', 'I'), ('n_embd', 'I'), ('n_head', 'I'), ('head_dim', 'I'),
    ('n_rot', 'I'), ('q_rank', 'I'), ('o_groups', 'I'), ('o_rank', 'I'),
    ('n_ff', 'I'), ('n_expert', 'I'), ('n_expert_used', 'I'), ('n_vocab', 'I'),
    ('window', 'I'), ('idx_heads', 'I'), ('idx_dim', 'I'), ('idx_topk', 'I'),
    ('hc_mult', 'I'), ('sinkhorn_iters', 'I'), ('n_hash', 'I'),
    ('bos', 'I'), ('eos', 'I'), ('ctx_train', 'I'),
    ('n_roles', 'I'), ('n_globals', 'I'), ('expert_dtype', 'I'), ('yarn', 'I'),
    # float constants from the GGUF metadata
    ('norm_eps', 'f'), ('hc_eps', 'f'), ('clamp_exp', 'f'), ('clamp_shexp', 'f'),
    ('weights_scale', 'f'), ('rope_base', 'f'), ('rope_base_comp', 'f'),
    # derived RoPE constants (see FORMAT.md, "Derived values")
    ('theta_scale', 'f'), ('theta_scale_comp', 'f'), ('freq_scale_comp', 'f'),
    ('mscale_comp', 'f'), ('reserved0', 'f'),
]
MAX_ROT_PAIRS = 64
RAMP_OFF = 512                      # f32[MAX_ROT_PAIRS]: YaRN mix per rotation pair

HEADER_STRUCT = struct.Struct('<' + ''.join(code for _, code in HEADER_FIELDS))
assert HEADER_STRUCT.size <= RAMP_OFF, HEADER_STRUCT.size
assert RAMP_OFF + 4*MAX_ROT_PAIRS <= HEADER_BYTES


def header_offsets():
    """Field name -> byte offset in the header."""
    out, pos = {}, 0
    for name, code in HEADER_FIELDS:
        out[name] = pos
        pos += struct.calcsize('<' + code)
    return out


# ---- index ----------------------------------------------------------------
# Tensor record: 32 bytes. offset 0 means "this layer does not have the tensor".
REC = struct.Struct('<QQIIII')     # offset, length, dtype, ne0, ne1, flags
REC_BYTES = REC.size
FLAG_DERIVED = 1

# Expert record: one per layer, 128 bytes.
#   base, extent_bytes, part_off[3], part_bytes[3], ratio, flags, dtype, n_expert, pad
EXP = struct.Struct('<QQ3Q3QIIII48x')
EXP_BYTES = EXP.size
EXP_FLAG_HASH = 1
PARTS = ('gate', 'up', 'down')      # order inside one expert extent

assert REC_BYTES == 32 and EXP_BYTES == 128

# Global slots (index order)
GLOBALS = [
    'token_embd.weight', 'output.weight', 'output_norm.weight',
    'output_hc_fn.weight', 'output_hc_base.weight', 'output_hc_scale.weight',
    None, None,
]
N_GLOBALS = len(GLOBALS)

# Per-layer slots. The name is the GGUF name after "blk.N.".
ROLES = [
    'attn_norm.weight', 'attn_sinks.weight', 'attn_q_a.weight', 'attn_q_a_norm.weight',
    'attn_q_b.weight', 'attn_kv.weight', 'attn_kv_a_norm.weight', 'attn_output_a.weight',
    'attn_output_b.weight', 'hc_attn_fn.weight', 'hc_attn_base.weight', 'hc_attn_scale.weight',
    'hc_ffn_fn.weight', 'hc_ffn_base.weight', 'hc_ffn_scale.weight', 'ffn_norm.weight',
    'ffn_gate_inp.weight', 'exp_probs_b.bias', 'ffn_gate_tid2eid.weight', 'ffn_gate_shexp.weight',
    'ffn_down_shexp.weight', 'ffn_up_shexp.weight', 'attn_compressor_kv.weight', 'attn_compressor_gate.weight',
    'attn_compressor_ape.weight', 'attn_compressor_norm.weight', 'indexer_compressor_kv.weight', 'indexer_compressor_gate.weight',
    'indexer_compressor_ape.weight', 'indexer_compressor_norm.weight', 'indexer.proj.weight', 'indexer.attn_q_b.weight',
]
N_ROLES = len(ROLES)
assert N_ROLES == 32

EXPERT_TENSORS = {'gate': 'ffn_gate_exps.weight', 'up': 'ffn_up_exps.weight', 'down': 'ffn_down_exps.weight'}

# dtype that the engine accepts for each slot
MATRIX_ROLES = {
    'attn_q_a.weight', 'attn_q_b.weight', 'attn_kv.weight', 'attn_output_a.weight', 'attn_output_b.weight',
    'hc_attn_fn.weight', 'hc_ffn_fn.weight', 'ffn_gate_shexp.weight', 'ffn_down_shexp.weight', 'ffn_up_shexp.weight',
    'attn_compressor_kv.weight', 'attn_compressor_gate.weight', 'attn_compressor_ape.weight',
    'indexer_compressor_kv.weight', 'indexer_compressor_gate.weight', 'indexer_compressor_ape.weight',
    'indexer.proj.weight', 'indexer.attn_q_b.weight',
    'token_embd.weight', 'output.weight', 'output_hc_fn.weight',
}


def expected_dtype(name):
    if name in MATRIX_ROLES:
        return Q8_0
    if name == 'ffn_gate_inp.weight':
        return BF16
    if name == 'ffn_gate_tid2eid.weight':
        return I32
    return F32


def index_bytes(n_layer):
    return (N_GLOBALS + n_layer*N_ROLES)*REC_BYTES + n_layer*EXP_BYTES


def layer_rec_off(layer, role):
    """Offset of a layer tensor record, relative to the start of the index."""
    return (N_GLOBALS + layer*N_ROLES + role)*REC_BYTES


def expert_rec_off(n_layer, layer):
    return (N_GLOBALS + n_layer*N_ROLES)*REC_BYTES + layer*EXP_BYTES


def pad(n, to=PAGE):
    return (n + to - 1)//to*to


def split_name(name):
    """GGUF tensor name -> (layer or None, slot name)."""
    if name.startswith('blk.'):
        _, layer, rest = name.split('.', 2)
        return int(layer), rest
    return None, name


def emit_inc():
    """Constants for the assembly engine."""
    lines = ['/* Generated by store/format.py --inc. Do not edit. */']
    for name, off in header_offsets().items():
        lines.append(f'.equ ST_{name.upper()}, {off}')
    lines.append(f'.equ ST_RAMP, {RAMP_OFF}')
    lines.append(f'.equ ST_HEADER_BYTES, {HEADER_BYTES}')
    lines.append(f'.equ ST_VERSION, {VERSION}')
    lines.append(f'.equ ST_MAX_ROT_PAIRS, {MAX_ROT_PAIRS}')
    lines += ['', '/* tensor record */', '.equ REC_OFF, 0', '.equ REC_LEN, 8', '.equ REC_DTYPE, 16',
              '.equ REC_NE0, 20', '.equ REC_NE1, 24', '.equ REC_FLAGS, 28', f'.equ REC_BYTES, {REC_BYTES}',
              '.equ REC_SHIFT, 5']
    lines += ['', '/* expert record, one per layer */', '.equ EXP_BASE, 0', '.equ EXP_EXTENT, 8',
              '.equ EXP_PART_OFF, 16', '.equ EXP_PART_LEN, 40', '.equ EXP_RATIO, 64', '.equ EXP_FLAGS, 68',
              '.equ EXP_DTYPE, 72', '.equ EXP_COUNT, 76', f'.equ EXP_BYTES, {EXP_BYTES}', '.equ EXP_SHIFT, 7',
              f'.equ EXP_FLAG_HASH, {EXP_FLAG_HASH}']
    lines += ['', '/* dtype codes (ggml type ids) */']
    lines += [f'.equ DT_{name}, {code}' for code, name in DTYPE_NAME.items()]
    lines += ['', '/* global slots */']
    for i, name in enumerate(GLOBALS):
        if name:
            lines.append(f'.equ G_{_ident(name)}, {i}')
    lines.append(f'.equ N_GLOBALS, {N_GLOBALS}')
    lines += ['', '/* layer slots */']
    lines += [f'.equ R_{_ident(name)}, {i}' for i, name in enumerate(ROLES)]
    lines.append(f'.equ N_ROLES, {N_ROLES}')
    return '\n'.join(lines) + '\n'


def _ident(name):
    for suffix in ('.weight', '.bias'):
        if name.endswith(suffix):
            name = name[:-len(suffix)]
    return name.replace('.', '_').upper()


if __name__ == '__main__':
    if sys.argv[1:] == ['--inc']:
        sys.stdout.write(emit_inc())
    else:
        sys.exit('usage: format.py --inc')
