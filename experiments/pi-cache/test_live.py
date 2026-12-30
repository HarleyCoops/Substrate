import tempfile
import unittest
from pathlib import Path

from live import assert_pair, check_window, read_serial
from pi_expert_cache.game import BLOCK


class LiveCheck(unittest.TestCase):
    def test_accept_only_complete_serial(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "routes.csv"
            p.write_text("".join(f"{i},1,0,0,1,2,3,4,5\n" for i in range(43)) * 4)
            self.assertEqual(len(read_serial(p, 4)), 4)
            with self.assertRaises(ValueError):
                read_serial(p, 5)
            p.write_text(p.read_text().replace("0,1,0,", "0,2,0,", 1))
            with self.assertRaises(ValueError):
                read_serial(p, 4)

    def test_must_match_and_count(self):
        a = {"routes": "hash", "generated": [1], "logits": ["hash"]}
        for k in a:
            with self.assertRaises(ValueError):
                assert_pair(a, dict(a, **{k: None}))
        before = {"hits": 0, "misses": 0, "bytes_read": 0, "prefetches": 0}
        after = {"hits": 8, "misses": 1024, "bytes_read": BLOCK * 1024, "prefetches": 0}
        check_window(before, after, 8)
        for k, value in after.items():
            with self.assertRaises(ValueError):
                check_window(before, dict(after, **{k: value + 1}), 8)
