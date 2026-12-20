"""Gate 2 CI unit and integration tests for store/pack.py and store/verify.py."""

from __future__ import annotations

import json
import shutil
import struct
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
STORE_DIR = HERE.parent / "store"
for p in (HERE, STORE_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import make_tiny_intellect4 as tiny_gen  # noqa: E402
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
