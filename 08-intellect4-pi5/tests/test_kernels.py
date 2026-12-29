"""Unit tests for handwritten ARMv8.2-A + dotprod assembly kernels against NumPy references.

Spawns build/test_kernels (natively on aarch64 or under QEMU when QEMU is set), sends binary
command frames over stdin/stdout, verifies AAPCS64 callee-saved register canary status on
every call (x19-x28, d8-d15), and checks numerical parity against NumPy implementations of
each INTELLECT-4 / GGML operator.
"""

from __future__ import annotations

import math
import os
import shlex
import struct
import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import iq_tables_ref as iqt  # noqa: E402
import make_tiny_intellect4 as tiny  # noqa: E402


def round_half_away(x: np.ndarray) -> np.ndarray:
    return np.trunc(x + np.copysign(np.float32(0.5), x))


def rmsnorm_ref(x: np.ndarray, w: np.ndarray | None, eps: float) -> np.ndarray:
    x32 = x.astype(np.float32)
    mean_sq = np.mean(x32 * x32, dtype=np.float32)
    inv = np.float32(1.0) / np.sqrt(mean_sq + np.float32(eps))
    out = x32 * inv
    if w is not None:
        out = out * w.astype(np.float32)
    return out.astype(np.float32)


def quantize_q8_0_ref(x: np.ndarray) -> tuple[bytes, np.ndarray, np.ndarray]:
    assert x.ndim == 1 and x.size % 32 == 0
    nb = x.size // 32
    blks = x.astype(np.float32).reshape(nb, 32)
    dt = np.dtype([("d", "<f2"), ("qs", "i1", (32,))])
    out = np.zeros(nb, dtype=dt)
    for b in range(nb):
        row = blks[b]
        amax = np.float32(np.max(np.abs(row)))
        d16 = np.float16(amax / np.float32(127.0))
        out["d"][b] = d16
        if amax > 0.0:
            inv_d = np.float32(127.0) / amax
            q = np.clip(round_half_away(row * inv_d), -128, 127).astype(np.int8)
            out["qs"][b] = q
    return out.tobytes(), out["d"].astype(np.float32), out["qs"].astype(np.int32)


def quantize_q8_K_ref(x: np.ndarray) -> tuple[bytes, np.ndarray, np.ndarray, np.ndarray]:
    assert x.ndim == 1 and x.size % 256 == 0
    nb = x.size // 256
    blks = x.astype(np.float32).reshape(nb, 256)
    dt = np.dtype([("d", "<f4"), ("qs", "i1", (256,)), ("bsums", "<i2", (16,))])
    out = np.zeros(nb, dtype=dt)
    for b in range(nb):
        row = blks[b]
        amax = np.float32(0.0)
        max_signed = np.float32(0.0)
        for j in range(256):
            v = row[j]
            av = np.abs(v)
            if av > amax:
                amax = av
                max_signed = v
        if amax == 0.0:
            continue
        iscale = np.float32(-127.0) / max_signed
        d = np.float32(1.0) / iscale
        q = np.clip(round_half_away(row * iscale), -128, 127).astype(np.int8)
        bs = q.reshape(16, 16).astype(np.int32).sum(axis=1).astype(np.int16)
        out["d"][b] = d
        out["qs"][b] = q
        out["bsums"][b] = bs
    return (
        out.tobytes(),
        out["d"].astype(np.float32),
        out["qs"].astype(np.int32),
        out["bsums"].astype(np.int32),
    )


def encode_q4_0(rng: np.random.Generator, n_in: int, n_out: int) -> tuple[bytes, np.ndarray, np.ndarray]:
    nb = (n_in // 32) * n_out
    d16 = rng.uniform(0.005, 0.04, size=nb).astype(np.float16)
    nib_lo = rng.integers(0, 16, size=(nb, 16), dtype=np.uint8)
    nib_hi = rng.integers(0, 16, size=(nb, 16), dtype=np.uint8)
    packed = (nib_lo | (nib_hi << 4)).astype(np.uint8)
    dt = np.dtype([("d", "<f2"), ("qs", "u1", (16,))])
    arr = np.empty(nb, dtype=dt)
    arr["d"] = d16
    arr["qs"] = packed
    q_signed = np.concatenate([nib_lo.astype(np.int32) - 8, nib_hi.astype(np.int32) - 8], axis=1)
    return arr.tobytes(), d16.astype(np.float32), q_signed


def gemv_iq1_s_q8_K_ref(w_bytes: bytes, x_d: np.ndarray, x_qs: np.ndarray, x_bsums: np.ndarray, n_in: int, n_out: int) -> np.ndarray:
    nb_per_row = n_in // 256
    dt = np.dtype([("d", "<f2"), ("qs", "u1", (32,)), ("qh", "<u2", (8,))])
    w_blks = np.frombuffer(w_bytes, dtype=dt).reshape(n_out, nb_per_row)
    grid_bytes = iqt.IQ1S_GRID_U64.view(np.int8).reshape(2048, 8).astype(np.int32)

    out = np.zeros(n_out, dtype=np.float32)
    for r in range(n_out):
        sumf = np.float32(0.0)
        for sb in range(nb_per_row):
            wb = w_blks[r, sb]
            d_prod = np.float32(wb["d"]) * np.float32(x_d[sb])
            q8 = x_qs[sb].reshape(8, 32)
            bs = x_bsums[sb]
            sumi = 0
            sumi1 = 0
            for ib in range(8):
                hw = int(wb["qh"][ib])
                g0 = int(wb["qs"][4 * ib + 0]) | (((hw >> 0) & 7) << 8)
                g1 = int(wb["qs"][4 * ib + 1]) | (((hw >> 3) & 7) << 8)
                g2 = int(wb["qs"][4 * ib + 2]) | (((hw >> 6) & 7) << 8)
                g3 = int(wb["qs"][4 * ib + 3]) | (((hw >> 9) & 7) << 8)
                gvec = np.concatenate([grid_bytes[g0], grid_bytes[g1], grid_bytes[g2], grid_bytes[g3]])
                lsum = int(np.dot(gvec, q8[ib]))
                ls = 2 * ((hw >> 12) & 7) + 1
                delta = -1 if (hw & 0x8000) else 1
                sumi += ls * lsum
                sumi1 += ls * delta * int(bs[2 * ib] + bs[2 * ib + 1])
            sumf = np.float32(sumf + d_prod * np.float32(np.float32(sumi) + np.float32(0.125) * np.float32(sumi1)))
        out[r] = sumf
    return out


def gemv_iq2_xxs_q8_K_ref(w_bytes: bytes, x_d: np.ndarray, x_qs: np.ndarray, n_in: int, n_out: int) -> np.ndarray:
    nb_per_row = n_in // 256
    dt = np.dtype([("d", "<f2"), ("qs", "<u2", (32,))])
    w_blks = np.frombuffer(w_bytes, dtype=dt).reshape(n_out, nb_per_row)
    grid_bytes = iqt.IQ2XXS_GRID_U64.view(np.uint8).reshape(256, 8).astype(np.int32)
    ksigns = iqt.KSIGNS_IQ2XS_U8

    out = np.zeros(n_out, dtype=np.float32)
    for r in range(n_out):
        sumf = np.float32(0.0)
        for sb in range(nb_per_row):
            wb = w_blks[r, sb]
            d_prod = np.float32(wb["d"]) * np.float32(x_d[sb])
            aux32 = wb["qs"].view("<u4")
            q8 = x_qs[sb].reshape(8, 4, 8)
            bsum = 0
            for ib32 in range(8):
                a0 = int(aux32[2 * ib32 + 0])
                a1 = int(aux32[2 * ib32 + 1])
                ls = 2 * (a1 >> 28) + 1
                sumi = 0
                for l in range(4):
                    gidx = (a0 >> (8 * l)) & 0xFF
                    sbyte = int(ksigns[(a1 >> (7 * l)) & 0x7F])
                    signs = np.array([-1 if (sbyte & (1 << b)) else 1 for b in range(8)], dtype=np.int32)
                    gvec = grid_bytes[gidx] * signs
                    sumi += int(np.dot(gvec, q8[ib32, l]))
                bsum += sumi * ls
            sumf = np.float32(sumf + d_prod * np.float32(bsum))
        out[r] = np.float32(np.float32(0.125) * sumf)
    return out


def hadamard_ref(v: np.ndarray) -> np.ndarray:
    a = v.astype(np.float32).copy()
    n = a.size
    s = 1
    while s < n:
        a = a.reshape(-1, 2, s)
        u = a[:, 0, :].copy()
        w = a[:, 1, :].copy()
        a[:, 0, :] = u + w
        a[:, 1, :] = u - w
        a = a.reshape(n)
        s <<= 1
    return (a / np.sqrt(np.float32(n))).astype(np.float32)


def yarn_inv_freq_ref(
    rope_dim: int,
    n_ctx_orig: int,
    freq_base: float,
    freq_scale: float,
    beta_fast: float,
    beta_slow: float,
    ext_factor: float,
) -> np.ndarray:
    theta_scale = np.float32(freq_base ** (-2.0 / rope_dim))
    corr0 = np.float32(0.0)
    corr1 = np.float32(0.0)
    if ext_factor != 0.0:
        two_pi = np.float32(2.0 * math.pi)
        denom = np.float32(2.0 * math.log(freq_base))
        c0 = np.float32(rope_dim) * np.float32(math.log(float(n_ctx_orig) / float(np.float32(beta_fast) * two_pi))) / denom
        c1 = np.float32(rope_dim) * np.float32(math.log(float(n_ctx_orig) / float(np.float32(beta_slow) * two_pi))) / denom
        corr0 = np.float32(max(0.0, math.floor(float(c0))))
        corr1 = np.float32(min(float(rope_dim - 1), math.ceil(float(c1))))

    n_pairs = rope_dim // 2
    out = np.zeros(n_pairs, dtype=np.float32)
    cur = np.float32(1.0)
    for m in range(n_pairs):
        t_interp = np.float32(freq_scale) * cur
        if ext_factor != 0.0:
            y = (np.float32(m) - corr0) / np.float32(max(0.001, float(corr1 - corr0)))
            y = np.float32(min(1.0, max(0.0, float(y))))
            ramp = (np.float32(1.0) - y) * np.float32(ext_factor)
            val = t_interp * (np.float32(1.0) - ramp) + cur * ramp
        else:
            val = t_interp
        out[m] = val
        cur = np.float32(cur * theta_scale)
    return out


def apply_rope_norm_ref(
    data: np.ndarray,
    n_heads: int,
    head_dim: int,
    rope_dim: int,
    pos: int,
    inv_freq: np.ndarray,
    sin_sign: float,
) -> np.ndarray:
    arr = data.astype(np.float32).reshape(n_heads, head_dim).copy()
    off = head_dim - rope_dim
    for m in range(rope_dim // 2):
        ang = float(np.float32(pos) * inv_freq[m])
        s = np.float32(math.sin(ang)) * np.float32(sin_sign)
        c = np.float32(math.cos(ang))
        x0 = arr[:, off + 2 * m].copy()
        x1 = arr[:, off + 2 * m + 1].copy()
        arr[:, off + 2 * m] = x0 * c - x1 * s
        arr[:, off + 2 * m + 1] = x0 * s + x1 * c
    return arr.reshape(-1).astype(np.float32)


def sinkhorn_4x4_ref(comb_in: np.ndarray, iters: int, hc_eps: float) -> np.ndarray:
    # comb layout: comb[src, dst] where dst is contiguous (index = dst + 4 * src)
    m = comb_in.astype(np.float32).reshape(4, 4).copy()
    row_max = np.max(m, axis=1, keepdims=True)
    e = np.exp(m - row_max)
    m = e / np.sum(e, axis=1, keepdims=True) + np.float32(hc_eps)
    m = m / (np.sum(m, axis=0, keepdims=True) + np.float32(hc_eps))
    for _ in range(max(0, iters - 1)):
        m = m / (np.sum(m, axis=1, keepdims=True) + np.float32(hc_eps))
        m = m / (np.sum(m, axis=0, keepdims=True) + np.float32(hc_eps))
    return m.reshape(-1).astype(np.float32)


class KernelHarnessClient:
    def __init__(self, bin_path: Path) -> None:
        qemu = os.environ.get("QEMU", "").strip()
        cmd = (shlex.split(qemu) if qemu else []) + [str(bin_path)]
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )

    def call(self, op_id: int, payload: bytes) -> bytes:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write(struct.pack("<II", op_id, len(payload)))
        if payload:
            self.proc.stdin.write(payload)
        self.proc.stdin.flush()
        hdr = self.proc.stdout.read(8)
        if len(hdr) != 8:
            err = self.proc.stderr.read().decode("utf-8", errors="replace") if self.proc.stderr else ""
            raise RuntimeError(f"test_kernels EOF on op {op_id}: {err}")
        status, out_len = struct.unpack("<iI", hdr)
        if status == -999:
            raise AssertionError(f"AAPCS64 callee-saved register canary clobbered during op {op_id}")
        if status != 0:
            raise AssertionError(f"op {op_id} returned error status {status}")
        out = self.proc.stdout.read(out_len) if out_len > 0 else b""
        if len(out) != out_len:
            raise RuntimeError(f"short output on op {op_id}: {len(out)} != {out_len}")
        return out

    def close(self) -> None:
        if self.proc.poll() is None and self.proc.stdin is not None:
            try:
                self.proc.stdin.write(struct.pack("<II", 0, 0))
                self.proc.stdin.flush()
            except BrokenPipeError:
                pass
            self.proc.wait(timeout=5)
        for pipe in (self.proc.stdin, self.proc.stdout, self.proc.stderr):
            if pipe is not None:
                pipe.close()


class TestArm64Kernels(unittest.TestCase):
    client: KernelHarnessClient

    @classmethod
    def setUpClass(cls) -> None:
        bin_path = ROOT / "build" / "test_kernels"
        if not bin_path.exists():
            raise FileNotFoundError(f"Missing {bin_path}; build with 'make build/test_kernels' first")
        cls.client = KernelHarnessClient(bin_path)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.client.close()

    def test_01_rmsnorm_weighted_and_parameterless(self) -> None:
        rng = np.random.default_rng(101)
        for n in (64, 128, 256, 263):
            x = rng.normal(0.0, 1.5, size=n).astype(np.float32)
            w = rng.uniform(0.5, 1.5, size=n).astype(np.float32)
            eps = 1e-6

            pay_w = struct.pack("<IIf", n, 1, eps) + x.tobytes() + w.tobytes()
            got_w = np.frombuffer(self.client.call(1, pay_w), dtype=np.float32)
            ref_w = rmsnorm_ref(x, w, eps)
            np.testing.assert_allclose(got_w, ref_w, rtol=1e-5, atol=1e-6)

            pay_nw = struct.pack("<IIf", n, 0, eps) + x.tobytes()
            got_nw = np.frombuffer(self.client.call(1, pay_nw), dtype=np.float32)
            ref_nw = rmsnorm_ref(x, None, eps)
            np.testing.assert_allclose(got_nw, ref_nw, rtol=1e-5, atol=1e-6)

    def test_02_q8_0_and_q4_0_dotprod_gemv(self) -> None:
        rng = np.random.default_rng(202)
        n_in, n_out = 256, 19
        # Avoid exact half-integer quantization ties by adding small jitter away from 0.5
        x = rng.normal(0.0, 1.2, size=n_in).astype(np.float32)
        w_q8_bytes = tiny.encode_q8_0(rng, (n_in, n_out))

        payload = struct.pack("<II", n_in, n_out) + x.tobytes() + w_q8_bytes
        raw = self.client.call(2, payload)
        q8_bytes_len = (n_in // 32) * 34
        got_xq8 = raw[:q8_bytes_len]
        got_y = np.frombuffer(raw[q8_bytes_len:], dtype=np.float32)

        ref_xq8, xd, xqs = quantize_q8_0_ref(x)
        self.assertEqual(got_xq8, ref_xq8)

        dt_q8 = np.dtype([("d", "<f2"), ("qs", "i1", (32,))])
        wb = np.frombuffer(w_q8_bytes, dtype=dt_q8).reshape(n_out, n_in // 32)
        ref_y = np.zeros(n_out, dtype=np.float32)
        for r in range(n_out):
            acc = np.float32(0.0)
            for b in range(n_in // 32):
                d_prod = np.float32(wb["d"][r, b]) * xd[b]
                dots = int(np.dot(wb["qs"][r, b].astype(np.int32), xqs[b]))
                acc = np.float32(acc + d_prod * np.float32(dots))
            ref_y[r] = acc
        np.testing.assert_allclose(got_y, ref_y, rtol=1e-5, atol=1e-5)

        # Q4_0 x Q8_0 GEMV
        w_q4_bytes, w4_d, w4_q = encode_q4_0(rng, n_in, n_out)
        w4_d = w4_d.reshape(n_out, n_in // 32)
        w4_q = w4_q.reshape(n_out, n_in // 32, 32)
        got_y4 = np.frombuffer(
            self.client.call(3, struct.pack("<II", n_in, n_out) + x.tobytes() + w_q4_bytes),
            dtype=np.float32,
        )
        ref_y4 = np.zeros(n_out, dtype=np.float32)
        for r in range(n_out):
            acc = np.float32(0.0)
            for b in range(n_in // 32):
                acc = np.float32(acc + (w4_d[r, b] * xd[b]) * np.float32(int(np.dot(w4_q[r, b], xqs[b]))))
            ref_y4[r] = acc
        np.testing.assert_allclose(got_y4, ref_y4, rtol=1e-5, atol=1e-5)

    def test_03_iq1_s_and_iq2_xxs_q8_K_dotprod_gemv(self) -> None:
        rng = np.random.default_rng(303)
        n_in, n_out = 512, 13
        x = rng.normal(0.0, 0.9, size=n_in).astype(np.float32)
        w_iq1 = tiny.encode_iq1_s(rng, (n_in, n_out))
        w_iq2 = tiny.encode_iq2_xxs(rng, (n_in, n_out))

        q8k_len = (n_in // 256) * 292
        raw1 = self.client.call(4, struct.pack("<II", n_in, n_out) + x.tobytes() + w_iq1)
        got_q8k = raw1[:q8k_len]
        got_y1 = np.frombuffer(raw1[q8k_len:], dtype=np.float32)

        ref_q8k, xd, xqs, xbs = quantize_q8_K_ref(x)
        self.assertEqual(got_q8k, ref_q8k)

        ref_y1 = gemv_iq1_s_q8_K_ref(w_iq1, xd, xqs, xbs, n_in, n_out)
        np.testing.assert_allclose(got_y1, ref_y1, rtol=1e-5, atol=1e-5)

        got_y2 = np.frombuffer(
            self.client.call(5, struct.pack("<II", n_in, n_out) + x.tobytes() + w_iq2),
            dtype=np.float32,
        )
        ref_y2 = gemv_iq2_xxs_q8_K_ref(w_iq2, xd, xqs, n_in, n_out)
        np.testing.assert_allclose(got_y2, ref_y2, rtol=1e-5, atol=1e-5)

    def test_04_swiglu_clamp(self) -> None:
        rng = np.random.default_rng(404)
        n = 257
        limit = 10.0
        gate = rng.uniform(-18.0, 18.0, size=n).astype(np.float32)
        up = rng.uniform(-18.0, 18.0, size=n).astype(np.float32)
        got = np.frombuffer(
            self.client.call(6, struct.pack("<If", n, limit) + gate.tobytes() + up.tobytes()),
            dtype=np.float32,
        )
        g = np.minimum(gate, np.float32(limit))
        u = np.clip(up, np.float32(-limit), np.float32(limit))
        ref = (g / (np.float32(1.0) + np.exp(-g))) * u
        np.testing.assert_allclose(got, ref, rtol=1e-5, atol=1e-5)

    def test_05_sinkhorn_and_hyper_connections(self) -> None:
        rng = np.random.default_rng(505)
        comb_in = rng.normal(0.0, 1.4, size=16).astype(np.float32)
        got_sh = np.frombuffer(
            self.client.call(7, struct.pack("<If", 20, 1e-6) + comb_in.tobytes()),
            dtype=np.float32,
        )
        ref_sh = sinkhorn_4x4_ref(comb_in, 20, 1e-6)
        np.testing.assert_allclose(got_sh, ref_sh, rtol=1e-5, atol=1e-6)
        # Verify doubly-stochastic rows & columns sum to ~1
        m = got_sh.reshape(4, 4)
        np.testing.assert_allclose(m.sum(axis=0), np.ones(4), atol=1e-4)
        np.testing.assert_allclose(m.sum(axis=1), np.ones(4), atol=1e-4)

        # Full hc_pre_4 + hc_post_4 + hc_head_4 suite
        n_embd = 64
        iters = 20
        rms_eps = 1e-6
        hc_eps = 1e-6
        streams = rng.normal(0.0, 0.8, size=(4, n_embd)).astype(np.float32)
        fn_w = rng.normal(0.0, 0.1, size=(24, 4 * n_embd)).astype(np.float32)
        base = rng.normal(0.0, 0.2, size=24).astype(np.float32)
        scale = rng.uniform(0.05, 0.25, size=3).astype(np.float32)
        sub_out = rng.normal(0.0, 0.7, size=n_embd).astype(np.float32)
        head_fn = rng.normal(0.0, 0.1, size=(4, 4 * n_embd)).astype(np.float32)
        head_base = rng.normal(0.0, 0.2, size=4).astype(np.float32)
        head_scale = rng.uniform(0.05, 0.25, size=1).astype(np.float32)

        pay = (
            struct.pack("<IIff", n_embd, iters, rms_eps, hc_eps)
            + streams.reshape(-1).tobytes()
            + fn_w.reshape(-1).tobytes()
            + base.tobytes()
            + scale.tobytes()
            + sub_out.tobytes()
            + head_fn.reshape(-1).tobytes()
            + head_base.tobytes()
            + head_scale.tobytes()
        )
        out = np.frombuffer(self.client.call(8, pay), dtype=np.float32)
        got_cur = out[:n_embd]
        got_post = out[n_embd : n_embd + 4]
        got_comb = out[n_embd + 4 : n_embd + 20]
        got_streams = out[n_embd + 20 : 5 * n_embd + 20].reshape(4, n_embd)
        got_head = out[5 * n_embd + 20 :]

        norm_s = rmsnorm_ref(streams.reshape(-1), None, rms_eps)
        mixes = fn_w @ norm_s
        ref_pre = 1.0 / (1.0 + np.exp(-(scale[0] * mixes[:4] + base[:4]))) + hc_eps
        ref_post = 2.0 / (1.0 + np.exp(-(scale[1] * mixes[4:8] + base[4:8])))
        ref_comb = sinkhorn_4x4_ref(scale[2] * mixes[8:24] + base[8:24], iters, hc_eps)
        ref_cur = (ref_pre[:, None] * streams).sum(axis=0)
        # new_stream[dst] = post[dst]*sub_out + sum_src comb[src, dst] * streams[src]
        ref_streams = ref_post[:, None] * sub_out[None, :] + ref_comb.reshape(4, 4).T @ streams
        norm_h = rmsnorm_ref(ref_streams.reshape(-1), None, rms_eps)
        hmix = head_fn @ norm_h
        hpre = 1.0 / (1.0 + np.exp(-(head_scale[0] * hmix + head_base))) + hc_eps
        ref_head = (hpre[:, None] * ref_streams).sum(axis=0)

        np.testing.assert_allclose(got_cur, ref_cur, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(got_post, ref_post, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(got_comb, ref_comb, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(got_streams, ref_streams, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(got_head, ref_head, rtol=1e-5, atol=1e-5)

    def test_06_hadamard_and_yarn_rope_derope(self) -> None:
        rng = np.random.default_rng(606)
        for n in (64, 128):
            v = rng.normal(0.0, 1.0, size=n).astype(np.float32)
            got = np.frombuffer(self.client.call(9, struct.pack("<I", n) + v.tobytes()), dtype=np.float32)
            ref = hadamard_ref(v)
            np.testing.assert_allclose(got, ref, rtol=1e-5, atol=1e-6)
            # Involution: H(H(v)) == v
            got2 = np.frombuffer(self.client.call(9, struct.pack("<I", n) + got.tobytes()), dtype=np.float32)
            np.testing.assert_allclose(got2, v, rtol=1e-5, atol=1e-5)

        n_heads, head_dim, rope_dim, n_ctx_orig, pos = 4, 128, 32, 4096, 37
        data = rng.normal(0.0, 1.0, size=n_heads * head_dim).astype(np.float32)
        for freq_base, freq_scale, bf, bs, ext in [
            (10000.0, 1.0, 0.0, 0.0, 0.0),
            (500000.0, 0.025, 32.0, 1.0, 1.0),
        ]:
            pay = (
                struct.pack(
                    "<IIIIiffffff",
                    n_heads,
                    head_dim,
                    rope_dim,
                    n_ctx_orig,
                    pos,
                    1.0,
                    freq_base,
                    freq_scale,
                    bf,
                    bs,
                    ext,
                )
                + data.tobytes()
            )
            out = np.frombuffer(self.client.call(10, pay), dtype=np.float32)
            n_pairs = rope_dim // 2
            got_inv = out[:n_pairs]
            got_rot = out[n_pairs:]
            ref_inv = yarn_inv_freq_ref(rope_dim, n_ctx_orig, freq_base, freq_scale, bf, bs, ext)
            ref_rot = apply_rope_norm_ref(data, n_heads, head_dim, rope_dim, pos, ref_inv, 1.0)
            np.testing.assert_allclose(got_inv, ref_inv, rtol=1e-5, atol=1e-6)
            np.testing.assert_allclose(got_rot, ref_rot, rtol=1e-5, atol=1e-5)

            # Inverse de-RoPE recovers original vector
            pay_back = (
                struct.pack(
                    "<IIIIiffffff",
                    n_heads,
                    head_dim,
                    rope_dim,
                    n_ctx_orig,
                    pos,
                    -1.0,
                    freq_base,
                    freq_scale,
                    bf,
                    bs,
                    ext,
                )
                + got_rot.tobytes()
            )
            out_back = np.frombuffer(self.client.call(10, pay_back), dtype=np.float32)[n_pairs:]
            np.testing.assert_allclose(out_back, data, rtol=1e-5, atol=1e-5)

    def test_07_hybrid_router_hash_and_learned(self) -> None:
        rng = np.random.default_rng(707)
        n_embd, n_experts, top_k, token_id = 64, 16, 4, 5
        routed_scale = 1.5
        ffn_norm = rng.normal(0.0, 1.0, size=n_embd).astype(np.float32)
        gate_inp = rng.normal(0.0, 0.4, size=(n_experts, n_embd)).astype(np.float32)
        tid2eid = np.zeros((token_id + 1, top_k), dtype=np.int32)
        tid2eid[token_id] = np.array([11, 2, 14, 7], dtype=np.int32)
        exp_bias = rng.normal(0.0, 0.3, size=n_experts).astype(np.float32)

        logits = gate_inp @ ffn_norm
        probs = np.sqrt(np.log1p(np.exp(logits.astype(np.float64)))).astype(np.float32)

        # Hash-routed mode
        pay_hash = (
            struct.pack("<IIIIIIf", n_embd, n_experts, top_k, token_id, 1, 0, routed_scale)
            + ffn_norm.tobytes()
            + gate_inp.reshape(-1).tobytes()
            + tid2eid.reshape(-1).tobytes()
            + exp_bias.tobytes()
        )
        raw_h = self.client.call(11, pay_hash)
        got_sel_h = np.frombuffer(raw_h[: 4 * top_k], dtype=np.int32)
        got_w_h = np.frombuffer(raw_h[4 * top_k :], dtype=np.float32)
        ref_sel_h = tid2eid[token_id]
        ref_w_h = probs[ref_sel_h] / np.sum(probs[ref_sel_h]) * routed_scale
        np.testing.assert_array_equal(got_sel_h, ref_sel_h)
        np.testing.assert_allclose(got_w_h, ref_w_h, rtol=1e-5, atol=1e-6)

        # Learned sqrtsoftplus + exp_probs_b mode
        pay_lrn = (
            struct.pack("<IIIIIIf", n_embd, n_experts, top_k, token_id, 0, 1, routed_scale)
            + ffn_norm.tobytes()
            + gate_inp.reshape(-1).tobytes()
            + tid2eid.reshape(-1).tobytes()
            + exp_bias.tobytes()
        )
        raw_l = self.client.call(11, pay_lrn)
        got_sel_l = np.frombuffer(raw_l[: 4 * top_k], dtype=np.int32)
        got_w_l = np.frombuffer(raw_l[4 * top_k :], dtype=np.float32)
        scores = probs + exp_bias
        ref_sel_l = np.argsort(-scores, kind="stable")[:top_k].astype(np.int32)
        # Note: weighing uses unbiased probs[sel], not biased scores
        ref_w_l = probs[ref_sel_l] / np.sum(probs[ref_sel_l]) * routed_scale
        np.testing.assert_array_equal(got_sel_l, ref_sel_l)
        np.testing.assert_allclose(got_w_l, ref_w_l, rtol=1e-5, atol=1e-6)

    def test_08_attention_sink_compressors_and_lid(self) -> None:
        rng = np.random.default_rng(808)
        n_heads, head_dim, n_keys = 4, 64, 11
        q = rng.normal(0.0, 0.8, size=(n_heads, head_dim)).astype(np.float32)
        keys = rng.normal(0.0, 0.8, size=(n_keys, head_dim)).astype(np.float32)
        sinks = rng.normal(0.0, 1.0, size=n_heads).astype(np.float32)

        got_mha = np.frombuffer(
            self.client.call(
                12,
                struct.pack("<III", n_heads, head_dim, n_keys)
                + q.reshape(-1).tobytes()
                + keys.reshape(-1).tobytes()
                + sinks.tobytes(),
            ),
            dtype=np.float32,
        ).reshape(n_heads, head_dim)

        scale = np.float32(1.0 / math.sqrt(head_dim))
        ref_mha = np.zeros((n_heads, head_dim), dtype=np.float32)
        for h in range(n_heads):
            sc = (keys @ q[h]) * scale
            m = max(float(sinks[h]), float(np.max(sc)))
            es = np.exp(sc - m)
            denom = float(math.exp(float(sinks[h]) - m)) + float(np.sum(es))
            ref_mha[h] = ((es / denom)[:, None] * keys).sum(axis=0)
        np.testing.assert_allclose(got_mha, ref_mha, rtol=1e-5, atol=1e-5)

        # Overlap-8 CSA/LID compressor (test block_idx=0 with 4 active slots and block_idx=3 with 8 slots + Hadamard)
        dim, rope_dim, rms_eps = 64, 16, 1e-6
        st_kv = rng.normal(0.0, 1.0, size=(8, 2 * dim)).astype(np.float32)
        st_sc = rng.normal(0.0, 1.0, size=(8, 2 * dim)).astype(np.float32)
        norm_w = rng.uniform(0.6, 1.4, size=dim).astype(np.float32)
        inv_freq = yarn_inv_freq_ref(rope_dim, 4096, 10000.0, 1.0, 0.0, 0.0, 0.0)

        for block_idx, do_had in [(0, 0), (3, 1)]:
            pay_c = (
                struct.pack("<IIIIf", block_idx, dim, rope_dim, do_had, rms_eps)
                + st_kv.reshape(-1).tobytes()
                + st_sc.reshape(-1).tobytes()
                + norm_w.tobytes()
                + inv_freq.tobytes()
            )
            got_c = np.frombuffer(self.client.call(13, pay_c), dtype=np.float32)

            cur_slots = [(4 * block_idx + j) % 8 for j in range(4)]
            if block_idx == 0:
                kv_act = st_kv[cur_slots, dim:]
                sc_act = st_sc[cur_slots, dim:]
            else:
                prev_slots = [(4 * block_idx - 4 + j) % 8 for j in range(4)]
                kv_act = np.concatenate([st_kv[prev_slots, :dim], st_kv[cur_slots, dim:]], axis=0)
                sc_act = np.concatenate([st_sc[prev_slots, :dim], st_sc[cur_slots, dim:]], axis=0)
            smax = np.max(sc_act, axis=0, keepdims=True)
            ew = np.exp(sc_act - smax)
            pooled = np.sum((ew / np.sum(ew, axis=0, keepdims=True)) * kv_act, axis=0)
            ref_c = rmsnorm_ref(pooled, norm_w, rms_eps)
            ref_c = apply_rope_norm_ref(ref_c, 1, dim, rope_dim, block_idx * 4, inv_freq, 1.0)
            if do_had:
                ref_c = hadamard_ref(ref_c)
            np.testing.assert_allclose(got_c, ref_c, rtol=1e-5, atol=1e-5)

        # HCA 128-token non-overlap compressor
        hca_kv = rng.normal(0.0, 1.0, size=(128, dim)).astype(np.float32)
        hca_sc = rng.normal(0.0, 1.0, size=(128, dim)).astype(np.float32)
        pay_hca = (
            struct.pack("<IIIf", 1, dim, rope_dim, rms_eps)
            + hca_kv.reshape(-1).tobytes()
            + hca_sc.reshape(-1).tobytes()
            + norm_w.tobytes()
            + inv_freq.tobytes()
        )
        got_hca = np.frombuffer(self.client.call(14, pay_hca), dtype=np.float32)
        hmax = np.max(hca_sc, axis=0, keepdims=True)
        hew = np.exp(hca_sc - hmax)
        hpool = np.sum((hew / np.sum(hew, axis=0, keepdims=True)) * hca_kv, axis=0)
        ref_hca = apply_rope_norm_ref(rmsnorm_ref(hpool, norm_w, rms_eps), 1, dim, rope_dim, 128, inv_freq, 1.0)
        np.testing.assert_allclose(got_hca, ref_hca, rtol=1e-5, atol=1e-5)

        # LID top-k selector (FP16 cache)
        n_vis, idx_heads, idx_dim, top_k = 9, 4, 64, 3
        lid_q = rng.normal(0.0, 1.0, size=(idx_heads, idx_dim)).astype(np.float32)
        lid_w = rng.uniform(0.02, 0.25, size=idx_heads).astype(np.float32)
        lid_cache_f16 = rng.normal(0.0, 1.0, size=(n_vis, idx_dim)).astype(np.float16)
        pay_lid = (
            struct.pack("<IIIII", n_vis, idx_heads, idx_dim, top_k, 1)
            + lid_q.reshape(-1).tobytes()
            + lid_w.tobytes()
            + lid_cache_f16.tobytes()
        )
        raw_lid = self.client.call(15, pay_lid)
        k_sel = struct.unpack("<I", raw_lid[:4])[0]
        got_top = np.frombuffer(raw_lid[4:], dtype=np.int32)
        self.assertEqual(k_sel, top_k)
        cache_f32 = lid_cache_f16.astype(np.float32)
        dots = np.maximum(0.0, cache_f32 @ lid_q.T)
        ref_scores = dots @ lid_w
        ref_top = np.argsort(-ref_scores, kind="stable")[:top_k].astype(np.int32)
        np.testing.assert_array_equal(got_top, ref_top)

    def test_09_argmax_nan_safety_and_store_header_validation(self) -> None:
        logits = np.array([float("nan"), -5.0, float("-inf"), 3.25, 3.25, float("nan"), 1.0], dtype=np.float32)
        raw_idx = self.client.call(16, struct.pack("<I", logits.size) + logits.tobytes())
        best_idx = struct.unpack("<I", raw_idx)[0]
        self.assertEqual(best_idx, 3)

        # Build a valid 4096-byte SUBI4ST header and test corruption / overflow rejection
        hdr = bytearray(4096)
        file_size = 16 * 4096
        bindex_len = (8 + 4 * 32 + 4 * 16) * 64  # 12800 bytes
        struct.pack_into("<8sIIQ", hdr, 0, b"SUBI4ST\x00", 1, 0x01020304, file_size)
        struct.pack_into(
            "<QQQQQQQQ",
            hdr,
            0x018,
            4096,
            1000,
            2 * 4096,
            bindex_len,
            6 * 4096,
            4 * 4096,
            10 * 4096,
            6 * 4096,
        )
        struct.pack_into("<I", hdr, 0x058, 4)     # n_layers
        struct.pack_into("<I", hdr, 0x094, 16)    # n_routed_exp
        struct.pack_into("<I", hdr, 0x098, 4)     # n_exp_used
        struct.pack_into("<I", hdr, 0x0A0, 4)     # hc_mult
        struct.pack_into("<I", hdr, 0x0E4, 4096)  # max_exp_bytes (4 KiB aligned)

        rc_ok = struct.unpack("<q", self.client.call(17, struct.pack("<Q", file_size) + bytes(hdr)))[0]
        self.assertEqual(rc_ok, 0)

        # Bad magic -> negative error
        bad_magic = bytearray(hdr)
        bad_magic[0:4] = b"NOPE"
        rc_bad1 = struct.unpack("<q", self.client.call(17, struct.pack("<Q", file_size) + bytes(bad_magic)))[0]
        self.assertLess(rc_bad1, 0)

        # Unaligned experts_offset -> negative error
        bad_align = bytearray(hdr)
        struct.pack_into("<Q", bad_align, 0x048, 10 * 4096 + 128)
        rc_bad2 = struct.unpack("<q", self.client.call(17, struct.pack("<Q", file_size) + bytes(bad_align)))[0]
        self.assertLess(rc_bad2, 0)

        # 64-bit unsigned wraparound in manifest_len -> negative error
        bad_ovf = bytearray(hdr)
        struct.pack_into("<Q", bad_ovf, 0x020, (1 << 64) - 2048)
        rc_bad3 = struct.unpack("<q", self.client.call(17, struct.pack("<Q", file_size) + bytes(bad_ovf)))[0]
        self.assertLess(rc_bad3, 0)

    def test_10_subpatch_lowrank_neon_and_header_validation(self) -> None:
        rng = np.random.default_rng(1890)
        for rank, d_in, d_out, alpha in [(1, 64, 128, 1.0), (4, 37, 53, -0.75), (2, 19, 33, 0.0)]:
            y0 = rng.normal(0.0, 1.0, size=d_out).astype(np.float32)
            h = rng.normal(0.0, 1.0, size=d_in).astype(np.float32)
            v = rng.normal(0.0, 0.5, size=(rank, d_in)).astype(np.float32)
            u = rng.normal(0.0, 0.5, size=(rank, d_out)).astype(np.float32)
            pay = (
                struct.pack("<IIIf", rank, d_in, d_out, alpha)
                + y0.tobytes()
                + h.tobytes()
                + v.tobytes()
                + u.tobytes()
            )
            raw = self.client.call(18, pay)
            got = np.frombuffer(raw, dtype=np.float32)
            if alpha == 0.0:
                np.testing.assert_array_equal(got, y0)
            else:
                ref = y0.copy()
                for k in range(rank):
                    ref = ref + np.float32(alpha) * np.float32(np.dot(v[k], h)) * u[k]
                np.testing.assert_allclose(got, ref, rtol=1e-5, atol=1e-5)

        # Valid 128-byte SUBPATCH1 header (0 records, file_size=128)
        phdr = bytearray(128)
        struct.pack_into(
            "<8sIIQIIIIII32sQQQQ",
            phdr,
            0,
            b"SUBP1\x00\x00\x00",
            1,
            0x01020304,
            128,
            0,
            0,
            43,
            4096,
            2048,
            256,
            b"\x00" * 32,
            128,
            128,
            0,
            0,
        )
        rc_ok = struct.unpack("<q", self.client.call(19, struct.pack("<Q", 128) + bytes(phdr)))[0]
        self.assertEqual(rc_ok, 0)

        bad_m = bytearray(phdr)
        bad_m[0:4] = b"BAD!"
        self.assertLess(struct.unpack("<q", self.client.call(19, struct.pack("<Q", 128) + bytes(bad_m)))[0], 0)

        bad_al = bytearray(phdr)
        struct.pack_into("<Q", bad_al, 0x58, 96)  # payload_off not 64B-aligned / < 128
        self.assertLess(struct.unpack("<q", self.client.call(19, struct.pack("<Q", 128) + bytes(bad_al)))[0], 0)


if __name__ == "__main__":
    unittest.main()
