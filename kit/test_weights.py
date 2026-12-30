"""Offline downloader tests using a three-piece example."""
import hashlib
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import weights


def digest(b):
    return hashlib.sha256(b).hexdigest()


class DownloadTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.directory = Path(tmp.name)
        self.target = self.directory / weights.NAME
        self.partial = self.directory / (weights.NAME+'.partial')
        self.data = b'ABCDEFGHIJ'
        self.calls = []
        self.manifest = dict(filename=weights.NAME, revision='c'*40, bytes=10, sha256=digest(self.data),
                             parts=[dict(path=f'parts/{weights.NAME}.{i:03d}', bytes=len(b), sha256=digest(b))
                                    for i,b in enumerate([b'ABCD', b'EFGH', b'IJ'])])

        def remote(rev, path):
            if path == 'config.json':
                return BytesIO(json.dumps(self.manifest).encode())
            self.assertEqual(rev, self.manifest['revision'])
            self.calls.append(path)
            offset = int(path[-3:])*4
            return BytesIO(self.data[offset:offset+4])
        fake = patch.multiple(weights, SIZE=10, PART_SIZE=4, SHA256=digest(self.data), open_hub=remote)
        fake.start()
        self.addCleanup(fake.stop)

    def test_resume(self):
        self.partial.write_bytes(b'ABCDE')
        weights.download(self.directory)
        self.assertEqual(self.target.read_bytes(), self.data)
        self.assertFalse(self.partial.exists())
        self.assertEqual(self.calls, [x['path'] for x in self.manifest['parts'][1:]])
        with patch.object(weights, 'open_hub', side_effect=AssertionError):
            weights.download(self.directory)

    def test_repair_damaged_part(self):
        self.partial.write_bytes(b'ABCD1234IJ')
        weights.download(self.directory)
        self.assertEqual(self.calls, [self.manifest['parts'][1]['path']])
        self.assertEqual(self.target.read_bytes(), self.data)

    def test_refuse_overwrite(self):
        self.target.write_bytes(b'0123456789')
        with self.assertRaisesRegex(ValueError,'digest mismatch'):
            weights.download(self.directory)
        self.assertEqual(self.target.read_bytes(),b'0123456789')

    def test_invalid_manifest(self):
        self.manifest['parts'][0]['path'] = '../other'
        with self.assertRaisesRegex(ValueError, 'part descriptor'):
            weights.download(self.directory)
        self.assertEqual(self.calls, [])

    def test_wrong_final_digest(self):
        self.manifest['sha256'] = '0'*64
        with patch.object(weights,'SHA256','0'*64), self.assertRaisesRegex(ValueError,'digest mismatch'):
            weights.download(self.directory)
        self.assertFalse(self.target.exists())


if __name__=='__main__':
    unittest.main()
