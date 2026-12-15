import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
from experiment import *

class Test(unittest.TestCase):
    def test_design(self):
        rows=design()
        self.assertEqual(len(rows),312)
        self.assertEqual(rows,design())
        self.assertTrue(all('\n' not in x['text'] and '\t' not in x['text'] and x['text'].endswith(SUFFIX) for x in rows))
        self.assertEqual(len({r['text'] for r in rows}),312)

    def test_known_effect(self):
        rows=design(4)
        for r in rows:
            t=np.zeros((10,48),dtype=DT)
            t['ids'][:]=np.arange(8)
            t['weights'][:]=.125
            t['ids'][:2,:,0]=124
            if r['domain']=='github':
                t['ids'][:,35,0]=124
            r.update(n=10,tokens=list(range(10)),trace=t)
        with TemporaryDirectory() as d:
            s,c=report(rows,d)
            self.assertAlmostEqual(s['difference'],1/3)
            self.assertEqual(s['by_pass'],[0,1,0])
            self.assertTrue(np.allclose(c['github/none/request'].sum(1),8))
            rows[0]['tokens'][-1]=20
            with self.assertRaises(ValueError): report(rows,d)

    def test_file(self):
        with TemporaryDirectory() as d:
            p=Path(d)/'data'
            p.with_suffix('.tsv').write_text('0\t1\t11\t23\n')
            t=np.zeros((2,48),dtype=DT)
            t['ids'][:]=np.arange(8)
            t['weights'][:]=.125
            t.tofile(p.with_suffix('.bin'))
            r=unpack(p,[{'generate':1}])
            self.assertEqual(r[0]['tokens'],[11,23])
            np.testing.assert_allclose(scores(r[0]['trace'])[1].sum(1),1)
            t['ids'][0,0,0]=1
            t.tofile(p.with_suffix('.bin'))
            with self.assertRaises(ValueError): unpack(p,[{'generate':1}])
