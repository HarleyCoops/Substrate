"""Offline teaching-kit checks, no model or network required."""
from contextlib import redirect_stdout
from hashlib import sha256
from io import BytesIO, StringIO
import json
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

import lab


class LabTest(unittest.TestCase):
    def test_replay(self):
        output = StringIO()
        with redirect_stdout(output):
            lab.replay()
        self.assertIn('3/8       2/8       4/6', output.getvalue())
        self.assertIn('tipi_mduha', output.getvalue())

    def test_patch_matches_checkout(self):
        self.assertEqual(lab.sha(lab.RUN / lab.PATCH), lab.FILES[lab.PATCH][2])

    def test_existing_files_and_downloads(self):
        with tempfile.TemporaryDirectory() as d, patch.object(lab, 'urlopen') as request:
            root = Path(d)
            request.return_value = BytesIO(b'not the tokenizer')
            with self.assertRaisesRegex(ValueError, 'Download mismatch'):
                lab.fetch(root)
            dest = root / 'tokenizer.json'
            self.assertFalse(dest.exists())
            dest.write_bytes(b'personal file')
            with self.assertRaisesRegex(ValueError, 'Existing'):
                lab.fetch(root)
            self.assertEqual(dest.read_bytes(), b'personal file')
            request.assert_called_once()

    def test_header_and_payload_checks_are_distinct(self):
        header = bytearray(4096)
        header[:8] = b'SUBI4ST\0'
        manifest = b'{}'
        struct.pack_into('<QQQ', header, 16, 4100, 4096, len(manifest))
        header[256:288] = sha256(manifest).digest()
        data = header + manifest + b'OK'
        with tempfile.TemporaryDirectory() as d, redirect_stdout(StringIO()):
            root = Path(d)
            store = root/'fixture.store'
            pilot = root/'pilot.json'
            pilot.write_text(json.dumps(dict(store_bytes=len(data), store_manifest=sha256(manifest).hexdigest())))
            with patch.multiple(lab, FILES={}, PILOT=pilot, STORE_SHA=sha256(data).hexdigest()):
                store.write_bytes(data)
                lab.check(root, store, full=True)
                store.write_bytes(data[:-2] + b'XX')
                lab.check(root, store)
                with self.assertRaisesRegex(ValueError, 'Full store digest mismatch'):
                    lab.check(root, store, full=True)
                store.write_bytes(header+b'[]OK')
                with self.assertRaisesRegex(ValueError, 'manifest mismatch'):
                    lab.check(root, store)


if __name__ == '__main__':
    unittest.main()
