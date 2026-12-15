import json
import tempfile
import unittest
from pathlib import Path
from live import Window, learn, save

class TestRolling(unittest.TestCase):
    def batch(self,n,start):
        win=Window()
        ids=','.join(str(i) for i in range(start,start+8))
        for slot in range(48):
            for t in range(n):
                win.add(f'{slot},{n},{t},{ids}'.encode())
        return win

    def test_restart_and_decay(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'rolling.json'
            save(p,learn({},self.batch(2,0)))
            state=learn(json.loads(p.read_text()),self.batch(256,8))
        self.assertEqual(state['positions'],258)
        scores={(l,e):v for l,e,v in state['entries']}
        self.assertAlmostEqual(sum(scores.values()),1)
        self.assertAlmostEqual(scores[6,0],scores[6,8])
        self.assertAlmostEqual(scores[6,0],3*scores[0,0])

    def test_incomplete(self):
        win=Window()
        win.add(b'0,1,0,0,1,2,3,4,5,6,7')
        with self.assertRaises(ValueError): learn({},win)
        with self.assertRaises(ValueError): win.add(b'0,1,0,1,1,2,3,4,5,6,7')
