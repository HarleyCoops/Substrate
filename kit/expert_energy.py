"""Probe the Pi's clamped SwiGLU, then optionally follow a known input through L42/E140."""

import argparse
import hashlib
import struct
import sys
from pathlib import Path

import numpy as np

ENGINE = Path(__file__).resolve().parents[1] / "08-intellect4-pi5"
sys.path.insert(0, str(ENGINE / "tests"))
import test_kernels as k

# SUBI4ST v1 offsets and SHA-256 values from the released INTELLECT-4 store.
TENSORS = (
    (
        67281649664,
        1638400,
        "7646f165fd2aa865c58c13894a4719340f9082eb1e81c46901ea4337431ba459",
    ),
    (
        67283288064,
        1638400,
        "e7b0ecf8ce97baaa2b6ebf908daa9d7552b14bb5f060569dec23ac702212923a",
    ),
    (
        67284926464,
        2162688,
        "a28e043e459d9f3a40b31ac6fa93f55c7988a159c8c71574d0f81f25ed9dfaa4",
    ),
)


def load(store):
    with store.open("rb") as f:
        for offset, length, expected in TENSORS:
            f.seek(offset)
            data = f.read(length)
            if hashlib.sha256(data).hexdigest() != expected:
                raise ValueError(f"unexpected expert weights at offset {offset}")
            yield data


def swiglu(client, g, u):
    gate, up = np.asarray(g, dtype="<f4"), np.asarray(u, dtype="<f4")
    raw = client.call(
        6, struct.pack("<If", len(gate), 10.0) + gate.tobytes() + up.tobytes()
    )
    got = np.frombuffer(raw, dtype="<f4")
    clipped = gate.clip(max=10)
    np.testing.assert_allclose(
        got, clipped / (1 + np.exp(-clipped)) * up.clip(-10, 10), rtol=1e-5, atol=1e-6
    )
    return got


def gemv(client, op, matrix, x, n):
    raw = client.call(op, struct.pack("<II", len(x), n) + x.tobytes() + matrix)
    if op == 4:
        q, _, _, _ = k.quantize_q8_K_ref(x)
        if raw[: -4 * n] != q:
            raise ValueError("unexpected input quantization")
        raw = raw[-4 * n :]
    return np.frombuffer(raw, dtype="<f4", count=n)


def weights(row):
    """Decode the 16 IQ1_S blocks of one gate row, including shifts and scales."""
    grid = k.iqt.IQ1S_GRID_U64.view(np.int8).reshape(2048, 8)
    parts = []
    for scale, codes, *high in struct.iter_unpack("<e32s8H", row):
        for j, h in enumerate(high):
            multiplier = scale * (2 * ((h >> 12) & 7) + 1)
            shift = -0.125 if h & 0x8000 else 0.125
            for m in range(4):
                index = codes[j * 4 + m] | (((h >> (3 * m)) & 7) << 8)
                parts.append(multiplier * (grid[index] + shift))
    return np.concatenate(parts)


def describe(name, v):
    sq = np.square(v, dtype=np.float64)
    share = np.sort(sq)[-10:].sum() / sq.sum() if sq.sum() else 0.0
    print(
        f"{name:20s}  E {sq.sum():.9g}   peak index {sq.argmax():4d}   top 10 share {share:.3%}"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("store", nargs="?", type=Path)
    args = parser.parse_args()
    client = k.KernelHarnessClient(ENGINE / "build/test_kernels")
    try:
        h = swiglu(client, [-2, 0, 2], [2, 2, 2])
        sq = np.square(h, dtype=np.float64)
        print("Three channels", h, "squared", sq, "positive share", sq[2] / sq.sum())
        a, b = [
            np.square(swiglu(client, [-2, 2], u), dtype=np.float64).sum()
            for u in ([2, 0], [0, 2])
        ]
        print("A", a, "B", b, "ratio", b / a)
        if args.store is None:
            return
        gate, up, down = load(args.store)
        w = weights(gate[:800])
        print(
            "Gate row 0 min/median/max",
            np.quantile(w, [0, 0.5, 1]),
            "negative",
            int((w < 0).sum()),
            "positive",
            int((w > 0).sum()),
        )
        for start in (0, 32):
            print("First nonzero input index", start)
            x = np.zeros(4096, dtype="<f4")
            x[start : start + 32] = np.arange(1, 33)
            g = gemv(client, 4, gate, x, 2048)
            u = gemv(client, 4, up, x, 2048)
            h = swiglu(client, g, u)
            y = gemv(client, 5, down, h, 4096)
            _, d, q, _ = k.quantize_q8_K_ref(x)
            products = w * (d[:, None] * q).ravel()
            np.testing.assert_allclose(products.sum(), g[0], rtol=1e-5, atol=1e-6)
            print(
                "Gate row 0",
                g[0],
                "largest absolute product at",
                np.abs(products).argmax(),
            )
            for name, v in (
                ("E0 input", x),
                ("E1 gate", g),
                ("E2 up", u),
                ("E3 SwiGLU", h),
                ("E4 down", y),
                ("E5 example w=0.25", y * 0.25),
            ):
                describe(name, v)
    finally:
        client.close()


if __name__ == "__main__":
    main()
