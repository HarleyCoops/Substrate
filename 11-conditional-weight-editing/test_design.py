import unittest
import numpy as np


class Design(unittest.TestCase):
    def test_partition(self):
        from design import cases, grade
        rows = cases()
        self.assertEqual(len(rows),16)
        self.assertEqual(len({r['prompt'] for r in rows}),16)
        dev = {r['noun'] for r in rows if r['split']=='dev'}
        test = {r['noun'] for r in rows if r['split']=='test'}
        self.assertEqual(dev, {'wowapi','mazaska'})
        self.assertEqual(test, {'tipi','wata'})
        for noun in dev | test:
            self.assertEqual({r['verb'] for r in rows if r['noun']==noun}, {'duha','bduha','mduha','yuha'})
        self.assertEqual(grade('wowapi','duha','thou hast a book"'),(True,True))
        self.assertEqual(grade('wowapi','yuha','thou hast a book"'),(False,False))
        self.assertEqual(grade('tipi','bduha','I have a boat'),(True,False))
        self.assertEqual(grade('wata','mduha','I have a canoe.'),(True,True))
        self.assertEqual(grade('tipi','duha','you have a houseboat'),(True,False))
        self.assertEqual(grade('tipi','duha','you have no house'),(True,False))
        self.assertEqual(grade('wowapi','duha','thou hastily'),(False,False))

    def test_rms_in_unit_coordinates(self):
        """Check Phase 10's scaled RMS convention against RMS division, not F.normalize."""
        import torch
        from policy import Gate
        torch.manual_seed(11)
        gate = Gate('rms').eval()
        x = torch.eye(24, dtype=torch.float64)[:3]
        s = x
        for _ in range(3):
            residual = s + .5*(gate.field(s) + .5*x)
            raw_rms = residual / residual.square().mean(-1,keepdim=True).sqrt()
            s = raw_rms / (x.shape[-1]**.5)
        torch.testing.assert_close(gate(x),gate.out(s).squeeze(-1),rtol=0.,atol=1e-14)
        self.assertFalse(torch.allclose(gate(x),gate.out(raw_rms).squeeze(-1)))

    def test_policy(self):
        from policy import fit, decide
        x = np.random.default_rng(71).normal(size=(8,2048)).astype('f')
        y = np.array([1,0,0,0]*2)
        with self.assertRaises(ValueError): fit(x,np.zeros(8))
        with self.assertRaises(ValueError): fit(x[:6],y[:6])
        models = fit(x,y)
        predictions = decide(models,x[0])
        self.assertEqual(set(predictions),{'linear','rms','spin'})
        self.assertTrue(all(p>0 for p in predictions.values()))
        for k in x:
            self.assertTrue(all(np.isfinite(v) for v in decide(models,k).values()))
        with self.assertRaises(ValueError): decide(models,np.full(2048,np.nan))
        with self.assertRaises(ValueError): decide(models,x[0,:64])


if __name__=='__main__': unittest.main()
