from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from residency import counts, physical, plan

class Tests(unittest.TestCase):
    def test_passes(self):
        self.assertEqual([physical(s) for s in [6,24,36,47,23]],[6,6,6,17,23])
        with TemporaryDirectory() as d:
            f=Path(d)/"trace"
            f.write_text("".join(f"{s},1,0,0,1,2,3,4,5,6,7\n" for s in range(48)))
            freq,n=counts(f)
            self.assertEqual(n,1)
            self.assertEqual(sum(freq.values()),384)
            self.assertEqual(freq[(6,0)],3)
            self.assertEqual(freq[(5,0)],1)
            f.write_text("0,1,0,0,1,2,3,4,5,6,7\n")
            with self.assertRaises(ValueError): counts(f)
            f.write_text("0,1,0,0,1,2,3,4,5,6,6\n")
            with self.assertRaises(ValueError): counts(f)
    def test_page_budget(self):
        hot,cold=(6,1),(2,3)
        spans={hot:[(4095,2),(20000,1)],cold:[(0,4096),(8192,4096)]}
        freq={hot:5,cold:1}
        self.assertEqual(list(plan(freq,spans,12288,4096)),[hot])
        self.assertEqual(list(plan(freq,spans,8192,4096)),[cold])
        self.assertFalse(plan(freq,spans,0,16384))
