"""ggml tensor encodings in NumPy: Q8_0, IQ1_S, BF16, and the activation
quantizers Q8_0 and Q8_K. Test tool only.

Each function follows the scalar reference code of ggml (ggml-quants.c).
"""
import os
import re

import numpy as np

F32 = np.float32
HERE = os.path.dirname(os.path.abspath(__file__))
GRID_FILE = os.path.join(HERE, '..', 'engine', 'iq1s_grid.S')
IQ1S_DELTA = F32(0.125)

_grid = None


def iq1s_grid():
    """The IQ1_S codebook as int8 [2048, 8], read from the engine data file."""
    global _grid
    if _grid is None:
        text = open(GRID_FILE).read()
        values = [int(v, 16) for v in re.findall(r'0x[0-9a-f]{16}', text)]
        assert len(values) == 2048
        _grid = np.array(values, dtype='<u8').view(np.int8).reshape(2048, 8)
    return _grid


def round_half_away(x):
    """C roundf for float32 arrays."""
    return np.trunc(x + np.copysign(F32(0.5), x)).astype(F32)


# ---- Q8_0: blocks of 32 values, f16 scale + 32 int8 -------------------------

def q8_0_encode(x):
    """Quantize float32 rows. x: [..., n] with n a multiple of 32. Returns bytes."""
    x = np.asarray(x, dtype=F32).reshape(-1, 32)
    amax = np.abs(x).max(axis=1)
    d = (amax/F32(127)).astype(F32)
    inv = np.where(d != 0, F32(1)/np.where(d != 0, d, F32(1)), F32(0)).astype(F32)
    q = round_half_away(x*inv[:, None]).astype(np.int8)
    out = np.zeros(len(x), dtype=[('d', '<f2'), ('q', 'i1', 32)])
    out['d'] = d.astype(np.float16)
    out['q'] = q
    return out.tobytes()


def q8_0_parts(raw):
    """Bytes -> (scale float32 [blocks], values int8 [blocks, 32])."""
    blocks = np.frombuffer(raw, dtype=[('d', '<f2'), ('q', 'i1', 32)])
    return blocks['d'].astype(F32), blocks['q']


def q8_0_decode(raw):
    d, q = q8_0_parts(raw)
    return (d[:, None]*q.astype(F32)).reshape(-1)


def q8_0_quantize_act(x):
    """Activation quantizer of the matrix product (round half to even, as NEON vcvtnq).
    Returns (scale float32 [blocks] after the f16 round trip, int8 [blocks, 32])."""
    x = np.asarray(x, dtype=F32).reshape(-1, 32)
    amax = np.abs(x).max(axis=1)
    d = (amax/F32(127)).astype(F32)
    inv = np.where(d != 0, F32(1)/np.where(d != 0, d, F32(1)), F32(0)).astype(F32)
    q = np.rint(x*inv[:, None]).astype(np.int32)
    return d.astype(np.float16).astype(F32), q


# ---- Q8_K: blocks of 256 values, f32 scale + 256 int8 (activations only) ----

def q8_k_quantize_act(x):
    """Returns (scale float32 [blocks], int8 values as int32 [blocks, 256])."""
    x = np.asarray(x, dtype=F32).reshape(-1, 256)
    idx = np.abs(x).argmax(axis=1)
    mx = x[np.arange(len(x)), idx]
    live = mx != 0
    iscale = np.where(live, F32(-127)/np.where(live, mx, F32(1)), F32(0)).astype(F32)
    q = np.minimum(127, np.rint(iscale[:, None]*x)).astype(np.int32)
    d = np.where(live, F32(1)/np.where(live, iscale, F32(1)), F32(0)).astype(F32)
    return d, q


# ---- IQ1_S: blocks of 256 values, f16 scale + 32 bytes + 8 u16 --------------

IQ1S_DTYPE = np.dtype([('d', '<f2'), ('qs', 'u1', 32), ('qh', '<u2', 8)])


def iq1s_parts(raw):
    """Bytes -> (d float32 [blocks], grid int8 [blocks, 256], scale int [blocks, 8], sign int [blocks, 8]).
    value = d * (2*scale + 1) * (grid + sign*0.125), with scale and sign per group of 32."""
    blocks = np.frombuffer(raw, dtype=IQ1S_DTYPE)
    qs = blocks['qs'].astype(np.int64).reshape(-1, 8, 4)
    qh = blocks['qh'].astype(np.int64)
    high = np.stack([(qh >> (3*l)) & 7 for l in range(4)], axis=2)
    grid = iq1s_grid()[qs | (high << 8)].reshape(len(blocks), 256)
    scale = (qh >> 12) & 7
    sign = np.where(qh & 0x8000, -1, 1)
    return blocks['d'].astype(F32), grid, scale, sign


def iq1s_decode(raw):
    d, grid, scale, sign = iq1s_parts(raw)
    dl = (d[:, None]*(2*scale + 1).astype(F32)).astype(F32)
    delta = sign.astype(F32)*IQ1S_DELTA
    values = dl[:, :, None]*(grid.reshape(-1, 8, 32).astype(F32) + delta[:, :, None])
    return values.astype(F32).reshape(-1)


# ---- BF16 -------------------------------------------------------------------

def bf16_encode(x):
    """float32 -> uint16 bits, round to nearest even (ggml_compute_fp32_to_bf16)."""
    u = np.asarray(x, dtype=F32).view(np.uint32).astype(np.uint64)
    return ((u + 0x7fff + ((u >> 16) & 1)) >> 16).astype('<u2')


def bf16_decode(bits):
    return (np.asarray(bits, dtype='<u2').astype(np.uint32) << 16).view(F32)


def bf16_round(x):
    return bf16_decode(bf16_encode(x))
