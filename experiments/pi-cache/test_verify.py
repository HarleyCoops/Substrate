import unittest

from verify import audit, review_windows


class AuditTests(unittest.TestCase):
    def test_missing_run(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as tmp, self.assertRaises(FileNotFoundError):
            audit(Path(tmp))

    def test_cannot_move_policy_to_other_layer(self):
        pos = [[(1, 2, 3, 4, 5, 6)] * 43] * 14
        off = [{"pins": [], "hits": 0}] * 2
        self.assertEqual(review_windows("lru", off, pos, []), [0, 0])
        with self.assertRaises(ValueError):
            review_windows("rank", off, pos, [])
        with self.assertRaises(ValueError):
            review_windows("lru", off[:1], pos, [])
