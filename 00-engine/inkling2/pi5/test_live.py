import json
import tempfile
import unittest
from pathlib import Path
from live import FAST_HALF_LIFE, SLOW_HALF_LIFE, SLOW_WEIGHT, Window, learn, save

class TestRolling(unittest.TestCase):
    def batch(self,n,start,by_slot=None):
        win=Window()
        default=','.join(str(i) for i in range(start,start+8))
        for slot in range(48):
            ids=','.join(str(i) for i in by_slot[slot]) if by_slot and slot in by_slot else default
            for t in range(n):
                win.add(f'{slot},{n},{t},{ids}'.encode())
        return win

    def test_restart_and_decay(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'rolling.json'
            save(p,learn({},self.batch(2,0)))
            state=learn(json.loads(p.read_text()),self.batch(256,8))
        self.assertEqual(state['positions'],258)
        self.assertEqual(state['half_lives'],[FAST_HALF_LIFE,SLOW_HALF_LIFE])
        fast={(s,e):v for s,e,v in state['fast']}
        slow={(s,e):v for s,e,v in state['slow']}
        scores={(l,e):v for l,e,v in state['entries']}
        self.assertAlmostEqual(sum(fast.values()),1)
        self.assertAlmostEqual(sum(slow.values()),1)
        self.assertAlmostEqual(sum(scores.values()),1)
        # Fast horizon (256 half-life) gives equal weight to prior and a 256-token batch.
        self.assertAlmostEqual(fast[6,0],fast[6,8])
        # Slow horizon (65536 half-life) preserves >99.7% of the monthly prior across 256 tokens.
        keep_slow=0.5**(256/SLOW_HALF_LIFE)
        self.assertAlmostEqual(slow[0,0]/(slow[0,0]+slow[0,8]),keep_slow)
        expected_0=(1-SLOW_WEIGHT)*0.5+SLOW_WEIGHT*keep_slow
        expected_8=(1-SLOW_WEIGHT)*0.5+SLOW_WEIGHT*(1-keep_slow)
        self.assertAlmostEqual(scores[6,0]/scores[6,8],expected_0/expected_8)
        self.assertAlmostEqual(scores[6,0],3*scores[0,0])

    def test_long_paste_preserves_monthly_prior_and_pass_slots(self):
        # L17 E124 active on passes 1 and 2 (slots 17, 35) but absent on pass 3 (slot 47).
        early=[124,1,2,3,4,5,6,7]
        late=[99,1,2,3,4,5,6,7]
        base=learn({},self.batch(512,0,{17:early,35:early,47:late}))
        slot_scores={(s,e):v for s,e,v in base['slow']}
        self.assertIn((17,124),slot_scores)
        self.assertIn((35,124),slot_scores)
        self.assertNotIn((47,124),slot_scores)
        self.assertIn((47,99),slot_scores)
        phys_base={(l,e):v for l,e,v in base['entries']}
        self.assertAlmostEqual(phys_base[17,124],2*phys_base[17,99])
        # A 1024-token burst decays fast prior to 6.25%, while blended entries keep >71% prior mass.
        after=learn(base,self.batch(1024,16))
        after_scores={(l,e):v for l,e,v in after['entries']}
        prior_mass=sum(v for (l,e),v in after_scores.items() if e not in range(16,24))
        self.assertGreater(prior_mass,0.70)

    def test_legacy_profile_upgrade(self):
        legacy=dict(positions=100,updates=4,entries=[[0,1,0.25],[6,2,0.75]])
        upgraded=learn(legacy,self.batch(256,8))
        scores={(l,e):v for l,e,v in upgraded['entries']}
        self.assertEqual(upgraded['positions'],356)
        self.assertAlmostEqual(sum(scores.values()),1)
        self.assertGreater(scores[6,2],scores[0,1])

    def test_incomplete(self):
        win=Window()
        win.add(b'0,1,0,0,1,2,3,4,5,6,7')
        with self.assertRaises(ValueError): learn({},win)
        with self.assertRaises(ValueError): win.add(b'0,1,0,1,1,2,3,4,5,6,7')
        with self.assertRaises(ValueError):
            learn({},self.batch(1,0),fast_half_life=512,slow_half_life=256)
        with self.assertRaises(ValueError):
            learn(dict(fast=[]),self.batch(1,0))
