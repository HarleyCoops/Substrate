#!/usr/bin/env python3
"""AAPCS64 canary-checked unit tests for all ARMv8.2-A FP64 assembly kernels."""

from __future__ import annotations

import math
import os
import shlex
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
STORE_DIR = ROOT / "store"
for d in (STORE_DIR, HERE):
    if str(d) not in sys.path:
        sys.path.insert(0, str(d))

import pack as pk  # noqa: E402
import test_store as ts  # noqa: E402


def softmax_ref(s: np.ndarray) -> np.ndarray:
    m = np.max(s, axis=-1, keepdims=True)
    e = np.exp(s - m)
    return e / np.sum(e, axis=-1, keepdims=True)


class KernelClient:
    def __init__(self, binary: Path, qemu_prefix: list[str]) -> None:
        self.proc = subprocess.Popen(
            [*qemu_prefix, str(binary)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
        )

    def call(self, op_id: int, payload: bytes) -> bytes:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write(struct.pack("<II", op_id, len(payload)))
        if payload:
            self.proc.stdin.write(payload)
        self.proc.stdin.flush()
        hdr = self.proc.stdout.read(8)
        if len(hdr) != 8:
            raise RuntimeError("Kernel test harness exited prematurely")
        status, out_len = struct.unpack("<iI", hdr)
        if status == -999:
            raise AssertionError(f"AAPCS64 callee-saved register canary clobbered on op {op_id}")
        if status != 0:
            raise AssertionError(f"Kernel op {op_id} returned status {status}")
        out = self.proc.stdout.read(out_len) if out_len else b""
        if len(out) != out_len:
            raise RuntimeError("Short read from kernel test harness")
        return out

    def close(self) -> None:
        if self.proc.stdin:
            try:
                self.proc.stdin.write(struct.pack("<II", 0, 0))
                self.proc.stdin.flush()
            except BrokenPipeError:
                pass
            self.proc.stdin.close()
        self.proc.wait(timeout=10)


class TestWspArm64Kernels(unittest.TestCase):
    client: KernelClient

    @classmethod
    def setUpClass(cls) -> None:
        binary = ROOT / "build" / "test_kernels"
        if not binary.exists():
            raise FileNotFoundError(f"Missing {binary}; run 'make build/test_kernels'")
        qemu = os.environ.get("QEMU", "").strip()
        cls.client = KernelClient(binary, shlex.split(qemu) if qemu else [])

    @classmethod
    def tearDownClass(cls) -> None:
        if hasattr(cls, "client"):
            cls.client.close()

    def test_01_exp_f64(self) -> None:
        xs = np.array(
            [
                -np.inf,
                -1e13,
                -745.2,
                -709.0,
                -708.3,
                -400.0,
                -100.0,
                -37.5,
                -1.0,
                -0.34657,
                -1e-12,
                0.0,
                1e-12,
                0.34657,
                1.0,
                10.5,
                100.0,
                700.0,
            ],
            dtype=np.float64,
        )
        payload = struct.pack("<II", len(xs), 0) + xs.astype("<f8").tobytes()
        got = np.frombuffer(self.client.call(1, payload), dtype="<f8")
        ref = np.exp(xs)
        for x, g, r in zip(xs, got, ref):
            if r == 0.0 or x <= -708.3964185322641:
                self.assertEqual(g, 0.0, f"exp({x}) expected 0.0, got {g}")
            else:
                rel = abs(g - r) / abs(r)
                self.assertLess(rel, 1e-15, f"exp({x}): got={g}, ref={r}, rel={rel}")

    def test_02_softmax_f64_extreme_scores(self) -> None:
        cases = [
            np.array([1e13, 1e13 - 100.0, -1e13, -np.inf], dtype=np.float64),
            np.array([0.0, 0.0, 0.0, -400.0, -100.0], dtype=np.float64),
            np.array([-500.0, -500.0, -501.0], dtype=np.float64),
            np.linspace(-20.0, 20.0, 37, dtype=np.float64),
            np.array([42.0], dtype=np.float64),
        ]
        for s in cases:
            payload = struct.pack("<II", len(s), 0) + s.astype("<f8").tobytes()
            got = np.frombuffer(self.client.call(2, payload), dtype="<f8")
            ref = softmax_ref(s)
            np.testing.assert_allclose(got, ref, rtol=1e-14, atol=1e-15)

    def test_03_argmax_f64(self) -> None:
        cases = [
            (np.array([1.0, 3.0, 3.0, 2.0]), 1),  # tie -> lowest index
            (np.array([-10.0, -5.0, -20.0]), 1),
            (np.array([0.0, np.nan, 0.0, 1.0, np.nan]), 3),
            (np.array([7.0]), 0),
        ]
        for arr, expect in cases:
            payload = struct.pack("<II", len(arr), 0) + arr.astype("<f8").tobytes()
            (got,) = struct.unpack("<Q", self.client.call(3, payload))
            self.assertEqual(got, expect)

    def test_04_memeq_u64(self) -> None:
        a = np.arange(19, dtype="<u8").tobytes()
        for idx in (None, 0, 7, 18):
            b = bytearray(a)
            if idx is not None:
                b[idx * 8] ^= 0x80
            payload = struct.pack("<II", len(a), 0) + a + bytes(b)
            (eq,) = struct.unpack("<Q", self.client.call(4, payload))
            self.assertEqual(eq, 1 if idx is None else 0)

    def test_05_spmm_csc_f64(self) -> None:
        rng = np.random.default_rng(123)
        for n_tok in (1, 4, 7):
            K, M = 17, 13
            X = rng.standard_normal((n_tok, K))
            W = rng.standard_normal((K, M)) * (rng.random((K, M)) < 0.25)
            W[:, 3] = 0.0  # empty column
            W[:, 12] = 0.0
            for mode in (0, 1):
                Y_init = rng.standard_normal((n_tok, M))
                pb = pk.PayloadBuilder()
                rec = pb.add_sparse_csc("W", W)
                # Layout inside payload buffer:
                # [32B hdr][X (64B)][Y_init (64B)][mat_desc (64B)][base=pb.buf]
                buf = bytearray(32)

                def put(data: bytes) -> int:
                    pad = (-len(buf)) % 64
                    buf.extend(b"\x00" * pad)
                    off = len(buf)
                    buf.extend(data)
                    return off

                x_off = put(X.astype("<f8").tobytes())
                y_off = put(Y_init.astype("<f8").tobytes())
                mat_off = put(b"\x00" * 48)
                base_off = put(bytes(pb.buf))
                # Fill wsp_mat_t with offsets relative to base_off (which is 0 in pb.buf)
                mat_bytes = pk.pack_mat_desc(rec, 0)
                buf[mat_off : mat_off + 48] = mat_bytes
                struct.pack_into("<IIIIIIII", buf, 0, n_tok, K, M, mode, x_off, y_off, mat_off, base_off)
                got = np.frombuffer(self.client.call(5, bytes(buf)), dtype="<f8").reshape(n_tok, M)
                ref = (Y_init + X @ W) if mode == 1 else (X @ W)
                np.testing.assert_allclose(got, ref, rtol=1e-13, atol=1e-13)

    def test_06_mlp_fused_f64(self) -> None:
        rng = np.random.default_rng(456)
        for d_ff, has_b2 in ((0, False), (19, False), (23, True)):
            n_tok, d = 5, 15
            X = rng.standard_normal((n_tok, d))
            W1 = rng.standard_normal((d, d_ff)) * (rng.random((d, d_ff)) < 0.35)
            b1 = rng.standard_normal(d_ff) - 0.5
            W2 = rng.standard_normal((d_ff, d)) * (rng.random((d_ff, d)) < 0.35)
            b2 = rng.standard_normal(d) if has_b2 else np.zeros(d)

            pb = pk.PayloadBuilder()
            r_empty = pb.add_sparse_csc("empty", np.zeros((d, 0)))
            r_w1 = pb.add_sparse_csc("W1", W1)
            r_b1 = pb.add_dense_vec("b1", b1)
            r_w2 = pb.add_sparse_csr("W2", W2)
            r_b2 = pb.add_dense_vec("b2", b2)

            layer_desc = bytearray(struct.pack("<IIIIII", 0, 0, 0, 0, d_ff, 0))
            for r in (r_empty, r_empty, r_empty, r_empty, r_w1, r_b1, r_w2, r_b2):
                layer_desc.extend(pk.pack_mat_desc(r, 0))
            layer_desc.extend(b"\x00" * 8)
            assert len(layer_desc) == 416

            buf = bytearray(24)

            def put(data: bytes) -> int:
                pad = (-len(buf)) % 64
                buf.extend(b"\x00" * pad)
                off = len(buf)
                buf.extend(data)
                return off

            x_off = put(X.astype("<f8").tobytes())
            layer_off = put(bytes(layer_desc))
            base_off = put(bytes(pb.buf))
            struct.pack_into("<IIIIII", buf, 0, n_tok, d, x_off, layer_off, base_off, 0)
            got = np.frombuffer(self.client.call(6, bytes(buf)), dtype="<f8").reshape(n_tok, d)
            if d_ff > 0:
                ref = X + np.maximum(X @ W1 + b1, 0.0) @ W2 + b2
            else:
                ref = X + b2
            np.testing.assert_allclose(got, ref, rtol=1e-13, atol=1e-13)

    def test_07_attn_head_f64(self) -> None:
        rng = np.random.default_rng(789)
        configs = [
            (7, 7, 1, 5, 0),
            (7, 7, 1, 5, 1),
            (5, 12, 7, 9, 1),
            (6, 10, 8, 8, 0),
            (1, 15, 2, 11, 1),
        ]
        for n_q, n_k, dk, dv, causal in configs:
            Q = rng.standard_normal((n_q, dk))
            K = rng.standard_normal((n_k, dk))
            V = rng.standard_normal((n_k, dv))
            inv_s = 1.0 / math.sqrt(float(dk))
            buf = bytearray(80)

            def put(data: bytes) -> int:
                pad = (-len(buf)) % 64
                buf.extend(b"\x00" * pad)
                off = len(buf)
                buf.extend(data)
                return off

            q_off = put(Q.astype("<f8").tobytes())
            k_off = put(K.astype("<f8").tobytes())
            v_off = put(V.astype("<f8").tobytes())
            struct.pack_into("<QQQQQQQdIIII", buf, 0, n_q, n_k, dk, dv, dk, dv, causal, inv_s, q_off, k_off, v_off, 0)
            got = np.frombuffer(self.client.call(7, bytes(buf)), dtype="<f8").reshape(n_q, dv)

            ref = np.zeros((n_q, dv), dtype=np.float64)
            for i in range(n_q):
                end = (n_k - n_q + i + 1) if causal else n_k
                s = (Q[i] @ K[:end].T) * inv_s
                ref[i] = softmax_ref(s) @ V[:end]
            np.testing.assert_allclose(got, ref, rtol=1e-13, atol=1e-13)

    def test_08_attn_grid5x5_f64(self) -> None:
        rng = np.random.default_rng(321)
        side = 7
        n = side * side
        dk, dv = 8, 8
        Q = rng.standard_normal((n, dk))
        K = rng.standard_normal((n, dk))
        V = rng.standard_normal((n, dv))
        inv_s = 1.0 / math.sqrt(float(dk))
        buf = bytearray(80)

        def put(data: bytes) -> int:
            pad = (-len(buf)) % 64
            buf.extend(b"\x00" * pad)
            off = len(buf)
            buf.extend(data)
            return off

        q_off = put(Q.astype("<f8").tobytes())
        k_off = put(K.astype("<f8").tobytes())
        v_off = put(V.astype("<f8").tobytes())
        struct.pack_into("<QQQQQQQdIIII", buf, 0, n, n, dk, dv, dk, dv, 0, inv_s, q_off, k_off, v_off, side)
        got = np.frombuffer(self.client.call(8, bytes(buf)), dtype="<f8").reshape(n, dv)

        ref = np.zeros((n, dv), dtype=np.float64)
        for r in range(side):
            for c in range(side):
                idx = r * side + c
                nbs = [
                    (r + dr) * side + (c + dc)
                    for dr in range(-2, 3)
                    for dc in range(-2, 3)
                    if 0 <= r + dr < side and 0 <= c + dc < side
                ]
                s = (Q[idx] @ K[nbs].T) * inv_s
                ref[idx] = softmax_ref(s) @ V[nbs]
        np.testing.assert_allclose(got, ref, rtol=1e-13, atol=1e-13)

    def test_09_store_check_asm(self) -> None:
        tmp = Path(tempfile.mkdtemp(prefix="wsp_kchk_"))
        try:
            wsp = tmp / "syn.wsp"
            pk.pack_model_to_wsp(ts.make_synthetic_model(), wsp)
            raw = wsp.read_bytes()
            (rc,) = struct.unpack("<q", self.client.call(9, raw))
            self.assertEqual(rc, 0)

            bad = bytearray(raw)
            bad[0] = ord("Z")
            (rc_bad,) = struct.unpack("<q", self.client.call(9, bytes(bad)))
            self.assertLess(rc_bad, 0)

            bad_sz = raw[:-16]
            (rc_sz,) = struct.unpack("<q", self.client.call(9, bad_sz))
            self.assertLess(rc_sz, 0)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
