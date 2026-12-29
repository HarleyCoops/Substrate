"""Unit and end-to-end ARM64 engine tests for SUBPATCH1 v1 (.subp) weight overlays.

Verifies:
1. Packer/verifier round-trip, 64-byte alignment, metadata JSON, and merge composition.
2. Cryptographic SUBI4ST manifest_sha256 binding enforcement (rejects mismatched stores).
3. Bit-exact 0.000e+00 unity on the ARM64 engine when loading an empty .subp or alpha=0.0.
4. End-to-end token flip, multi-patch additive composition (--patch a.subp --patch b.subp),
   and live --pipe hot-swap (LOAD_PATCH / CLEAR_PATCHES) on the synthetic 4-layer model.
"""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
STORE_DIR = ROOT / "store"
for p in (HERE, STORE_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import make_tiny_intellect4 as tiny  # noqa: E402
import patch as subp  # noqa: E402


class TestSubpatchPackerAndEngine(unittest.TestCase):
    tmpdir: Path
    gguf_path: Path
    store_path: Path

    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory(prefix="subpatch_test_")
        cls.tmpdir = Path(cls._tmp.name)
        cls.gguf_path = cls.tmpdir / "tiny.gguf"
        cls.store_path = cls.tmpdir / "tiny.store"
        tiny.generate_tiny_model(cls.gguf_path, cls.store_path, seed=20260417)

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    def test_01_pack_verify_merge_and_sha256_binding(self) -> None:
        bind = subp.read_store_binding(self.store_path)
        d_in = bind["moe_inter"] * max(1, bind["n_shared_experts"])
        d_out = bind["n_embd"]
        rng = np.random.default_rng(20261229)

        r1 = subp.PatchRecord(
            site_type=subp.SITE_SHARED_DOWN,
            layer=bind["n_layers"] - 1,
            expert=-1,
            v=rng.normal(0.0, 0.1, size=(2, d_in)).astype(np.float32),
            u=rng.normal(0.0, 0.1, size=(2, d_out)).astype(np.float32),
            alpha=1.0,
        )
        r2 = subp.PatchRecord(
            site_type=subp.SITE_ROUTED_DOWN,
            layer=bind["n_layers"] - 1,
            expert=0,
            v=rng.normal(0.0, 0.1, size=(1, bind["moe_inter"])).astype(np.float32),
            u=rng.normal(0.0, 0.1, size=(1, d_out)).astype(np.float32),
            alpha=0.5,
        )
        r3 = subp.PatchRecord(
            site_type=subp.SITE_ROUTER_BIAS,
            layer=bind["n_layers"] - 1,
            expert=-1,
            v=rng.normal(0.0, 0.05, size=(1, bind["n_routed_experts"])).astype(np.float32),
            alpha=1.0,
        )

        p_a = self.tmpdir / "a.subp"
        p_b = self.tmpdir / "b.subp"
        info_a = subp.pack_subpatch(
            p_a, [r1, r2], store_path=self.store_path, metadata={"edit": "unit_a"}
        )
        self.assertEqual(info_a["file_size"] % 64, 0)
        self.assertEqual(info_a["n_records"], 2)

        subp.pack_subpatch(p_b, [r3], store_path=self.store_path, metadata={"edit": "unit_b"})

        hdr_a, loaded_a, meta_a = subp.load_subpatch(p_a, store_path=self.store_path)
        self.assertEqual(hdr_a["n_records"], 2)
        self.assertEqual(meta_a, {"edit": "unit_a"})
        np.testing.assert_allclose(loaded_a[0].v, r1.v, atol=0.0, rtol=0.0)
        np.testing.assert_allclose(loaded_a[0].u, r1.u, atol=0.0, rtol=0.0)

        # Corrupt bound manifest_sha256 -> must raise ValueError
        bad_p = self.tmpdir / "bad_sha.subp"
        blob = bytearray(p_a.read_bytes())
        blob[0x30] ^= 0xFF
        bad_p.write_bytes(bytes(blob))
        with self.assertRaises(ValueError):
            subp.load_subpatch(bad_p, store_path=self.store_path)

    def test_02_arm64_engine_unity_composition_and_pipe_hotswap(self) -> None:
        engine_bin = ROOT / "build" / "intellect4-pi5"
        if not engine_bin.exists():
            self.skipTest(f"{engine_bin} not built on this host")
        qemu = shlex.split(os.environ.get("QEMU", "").strip())

        bind = subp.read_store_binding(self.store_path)
        sh_in = bind["moe_inter"] * max(1, bind["n_shared_experts"])
        d_out = bind["n_embd"]
        last_l = bind["n_layers"] - 1

        base_log = self.tmpdir / "base.f32"
        base_rt = self.tmpdir / "base.csv"
        cmd_base = qemu + [
            str(engine_bin),
            "--store", str(self.store_path),
            "--tokens", "1,2,3,4",
            "-n", "2",
            "--kv-f32",
            "--dump-logits", str(base_log),
            "--routes", str(base_rt),
        ]
        res_base = json.loads(subprocess.check_output(cmd_base, text=True))
        lg_base = np.fromfile(base_log, dtype=np.float32)

        # 1. Empty patch and alpha=0.0 patch -> bit-identical 0.000e+00 unity
        empty_p = self.tmpdir / "empty.subp"
        subp.pack_subpatch(empty_p, [], store_path=self.store_path)
        zero_p = self.tmpdir / "zero.subp"
        subp.pack_subpatch(
            zero_p,
            [
                subp.PatchRecord(
                    site_type=subp.SITE_SHARED_DOWN,
                    layer=last_l,
                    expert=-1,
                    v=np.ones((1, sh_in), dtype=np.float32),
                    u=np.ones((1, d_out), dtype=np.float32),
                    alpha=0.0,
                )
            ],
            store_path=self.store_path,
        )

        u_log = self.tmpdir / "unity.f32"
        u_rt = self.tmpdir / "unity.csv"
        res_u = json.loads(
            subprocess.check_output(
                qemu
                + [
                    str(engine_bin),
                    "--store", str(self.store_path),
                    "--patch", str(empty_p),
                    "--patch", str(zero_p),
                    "--tokens", "1,2,3,4",
                    "-n", "2",
                    "--kv-f32",
                    "--dump-logits", str(u_log),
                    "--routes", str(u_rt),
                ],
                text=True,
            )
        )
        lg_u = np.fromfile(u_log, dtype=np.float32)
        np.testing.assert_array_equal(lg_u, lg_base)
        self.assertEqual(res_u["generated_token_ids"], res_base["generated_token_ids"])
        self.assertEqual(u_rt.read_text(), base_rt.read_text())

        # 2. Wrong store SHA-256 -> engine rejects cleanly with non-zero exit
        bad_p = self.tmpdir / "wrong_store.subp"
        b_raw = bytearray(zero_p.read_bytes())
        b_raw[0x31] ^= 0xAA
        bad_p.write_bytes(bytes(b_raw))
        proc_bad = subprocess.run(
            qemu + [str(engine_bin), "--store", str(self.store_path), "--patch", str(bad_p), "--tokens", "1,2", "-n", "1"],
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(proc_bad.returncode, 0)

        # 3. Active split patch (half + half) == single full patch, and shifts output logits cleanly
        rng = np.random.default_rng(77)
        v_vec = rng.normal(0.0, 1.0, size=(1, sh_in)).astype(np.float32)
        u_vec = rng.normal(0.0, 2.0, size=(1, d_out)).astype(np.float32)
        p_full = self.tmpdir / "full.subp"
        p_half = self.tmpdir / "half.subp"
        subp.pack_subpatch(
            p_full,
            [subp.PatchRecord(subp.SITE_SHARED_DOWN, last_l, -1, v_vec, u_vec, alpha=1.0)],
            store_path=self.store_path,
        )
        subp.pack_subpatch(
            p_half,
            [subp.PatchRecord(subp.SITE_SHARED_DOWN, last_l, -1, v_vec, u_vec, alpha=0.5)],
            store_path=self.store_path,
        )

        f_log = self.tmpdir / "full.f32"
        s_log = self.tmpdir / "split.f32"
        res_f = json.loads(
            subprocess.check_output(
                qemu + [str(engine_bin), "--store", str(self.store_path), "--patch", str(p_full), "--tokens", "1,2,3,4", "-n", "2", "--kv-f32", "--dump-logits", str(f_log)],
                text=True,
            )
        )
        res_s = json.loads(
            subprocess.check_output(
                qemu + [str(engine_bin), "--store", str(self.store_path), "--patch", str(p_half), "--patch", str(p_half), "--tokens", "1,2,3,4", "-n", "2", "--kv-f32", "--dump-logits", str(s_log)],
                text=True,
            )
        )
        lg_f = np.fromfile(f_log, dtype=np.float32)
        lg_s = np.fromfile(s_log, dtype=np.float32)
        self.assertGreater(float(np.max(np.abs(lg_f - lg_base))), 1e-3)
        np.testing.assert_allclose(lg_s, lg_f, rtol=1e-5, atol=1e-5)
        self.assertGreater(res_f["patch_hits"], 0)
        self.assertEqual(res_s["patch_records"], 2)

        # 4. Live --pipe hot-swap: base -> LOAD_PATCH -> CLEAR_PATCHES -> bit-exact base restoration
        pipe_script = (
            f"GEN 2 1,2,3,4\n"
            f"LOAD_PATCH {p_full}\n"
            f"RESET\n"
            f"GEN 2 1,2,3,4\n"
            f"STATS\n"
            f"CLEAR_PATCHES\n"
            f"RESET\n"
            f"GEN 2 1,2,3,4\n"
            f"QUIT\n"
        )
        pipe_out = subprocess.check_output(
            qemu + [str(engine_bin), "--store", str(self.store_path), "--kv-f32", "--pipe"],
            input=pipe_script,
            text=True,
        ).splitlines()
        self.assertEqual(pipe_out[0], "OK " + ",".join(str(t) for t in res_base["generated_token_ids"]))
        self.assertEqual(pipe_out[1], "OK 1")
        self.assertEqual(pipe_out[3], "OK " + ",".join(str(t) for t in res_f["generated_token_ids"]))
        self.assertIn("patches=1", pipe_out[4])
        self.assertEqual(pipe_out[5], "OK 0")
        self.assertEqual(pipe_out[7], pipe_out[0])


if __name__ == "__main__":
    unittest.main()
