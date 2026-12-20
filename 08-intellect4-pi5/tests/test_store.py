"""Gate 2 CI unit and integration tests for store/pack.py and store/verify.py."""

from __future__ import annotations

import json
import re
import shutil
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
STORE_DIR = HERE.parent / "store"
for p in (HERE, STORE_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import make_tiny_intellect4 as tiny_gen  # noqa: E402
from convert_intellect4 import I4_QUANT_TENSOR_TYPES  # noqa: E402
import pack as store_pack  # noqa: E402
import verify as store_verify  # noqa: E402


class TestExpertStorePackAndVerify(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmpdir = tempfile.TemporaryDirectory()
        cls.tmp = Path(cls._tmpdir.name)
        cls.gguf_path = cls.tmp / "tiny_intellect4.gguf"
        cls.store_path = cls.tmp / "tiny_intellect4.store"
        cls.summary = tiny_gen.generate_tiny_model(cls.gguf_path, cls.store_path)

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmpdir.cleanup()

    def test_pack_and_verify_pass_on_synthetic_model(self) -> None:
        self.assertEqual(self.summary["verify"]["status"], "PASS")
        self.assertEqual(self.summary["verify"]["verified_expert_extents"], 4 * 16)
        self.assertEqual(self.summary["verify"]["verified_expert_subtensors"], 4 * 16 * 3)
        self.assertEqual(self.store_path.stat().st_size % 4096, 0)

    def test_quantizer_first_matching_rule(self) -> None:
        rules = [rule.rsplit("=", 1) for rule in I4_QUANT_TENSOR_TYPES]
        for name, expected in {
            "blk.1.attn_compressor_ape.weight": "f32",
            "blk.42.indexer_compressor_ape.weight": "f32",
            "blk.1.hc_attn_fn.weight": "f32",
            "blk.42.hc_ffn_fn.weight": "f32",
            "output_hc_fn.weight": "f32",
            "blk.1.attn_compressor_kv.weight": "q8_0",
            "blk.1.indexer_compressor_gate.weight": "q8_0",
            "blk.42.ffn_gate_exps.weight": "iq1_s",
            "blk.42.ffn_up_exps.weight": "iq1_s",
            "blk.42.ffn_down_exps.weight": "iq2_xxs",
        }.items():
            with self.subTest(name=name):
                actual = next((dtype for pattern, dtype in rules if re.search(pattern, name)), None)
                self.assertEqual(actual, expected)

    def test_quantizer_four_dimensional_gguf(self) -> None:
        # Reproduce the pinned GGUF writer, which emits [in, out, experts, 1]
        # and [width, ratio, 1, 1] even when the logical rank is smaller.
        writer = tiny_gen.GGUFv3Writer
        add_tensor = writer.add_tensor

        def add_padded(obj, name, shape, dtype, raw):
            add_tensor(obj, name, shape + (1,) * (4 - len(shape)), dtype, raw)

        gguf = self.tmp / "padded.gguf"
        store = self.tmp / "padded.store"
        with patch.object(writer, "add_tensor", add_padded):
            result = tiny_gen.generate_tiny_model(gguf, store)
        self.assertEqual(result["verify"]["verified_expert_extents"], 64)

        raw = bytearray(gguf.read_bytes())
        name = b"blk.0.ffn_down_exps.weight"
        # Keep the payload size constant but move an expert axis into the padding.
        struct.pack_into("<QQ", raw, raw.index(name) + len(name) + 4 + 16, 8, 2)
        gguf.write_bytes(raw)
        with self.assertRaisesRegex(ValueError, "ffn_down_exps"):
            store_pack.pack_store(gguf, store)

    def test_reject_incompatible_ape_before_writing_store(self) -> None:
        # Mutate just the GGUF directory. Payloads are irrelevant for this check.
        for name in ("blk.1.attn_compressor_ape.weight", "blk.2.indexer_compressor_ape.weight",
                     "blk.3.attn_compressor_ape.weight"):
            raw = bytearray(self.gguf_path.read_bytes())
            ndims_at = raw.index(name.encode()) + len(name)
            self.assertEqual(struct.unpack_from("<I", raw, ndims_at)[0], 2)
            type_at = ndims_at + 4 + 2 * 8
            bad = self.tmp / "bad-ape.gguf"
            output = self.tmp / "unchanged.store"
            output.write_bytes(b"preserve")
            for field, value in ((type_at, tiny_gen.GGML_Q8_0), (ndims_at + 4, 32)):
                with self.subTest(name=name, field=field):
                    changed = raw.copy()
                    struct.pack_into("<I", changed, field, value)
                    bad.write_bytes(changed)
                    with self.assertRaisesRegex(ValueError, re.escape(name) + " requires F32"):
                        store_pack.pack_store(bad, output)
                    self.assertEqual(output.read_bytes(), b"preserve")

    def test_every_expert_extent_is_4k_aligned(self) -> None:
        with self.store_path.open("rb") as f:
            hdr = f.read(4096)
            manifest_off, manifest_len = struct.unpack_from("<QQ", hdr, 0x018)
            f.seek(manifest_off)
            manifest = json.loads(f.read(manifest_len).decode("utf-8"))
        for ext in manifest["expert_extents"]:
            self.assertEqual(ext["extent_offset"] % 4096, 0)
            self.assertEqual(ext["extent_aligned_length"] % 4096, 0)

    def test_corrupted_shared_or_expert_byte_is_rejected(self) -> None:
        with self.store_path.open("rb") as f:
            hdr = f.read(4096)
            shared_off = struct.unpack_from("<Q", hdr, 0x038)[0]
            experts_off = struct.unpack_from("<Q", hdr, 0x048)[0]

        for label, flip_off in (("shared", shared_off + 8), ("expert", experts_off + 12)):
            bad_path = self.tmp / f"corrupt_{label}.store"
            shutil.copyfile(self.store_path, bad_path)
            with bad_path.open("r+b") as bf:
                bf.seek(flip_off)
                b0 = bf.read(1)[0]
                bf.seek(flip_off)
                bf.write(bytes([b0 ^ 0xFF]))
            with self.assertRaises(ValueError):
                store_verify.verify_store(bad_path, self.gguf_path)

    def test_corrupted_manifest_hash_or_truncation_is_rejected(self) -> None:
        bad_manifest = self.tmp / "corrupt_manifest.store"
        shutil.copyfile(self.store_path, bad_manifest)
        with bad_manifest.open("r+b") as bf:
            bf.seek(4096 + 4)
            bf.write(b"X")
        with self.assertRaises(ValueError):
            store_verify.verify_store(bad_manifest, self.gguf_path)

        truncated = self.tmp / "truncated.store"
        shutil.copyfile(self.store_path, truncated)
        with truncated.open("r+b") as tf:
            tf.truncate(self.store_path.stat().st_size - 4096)
        with self.assertRaises(ValueError):
            store_verify.verify_store(truncated, self.gguf_path)


if __name__ == "__main__":
    unittest.main()
