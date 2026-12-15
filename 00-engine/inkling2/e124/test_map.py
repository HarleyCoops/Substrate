import unittest
import numpy as np
from experiment import DT, scores
from expert_map import aggregate

class MapTest(unittest.TestCase):
    def test_all_slots(self):
        t=np.zeros((5,48),dtype=DT)
        t['ids'][:]=np.arange(48)[:,None]+np.arange(8)
        t['weights'][:]=.125
        t['ids'][:,[17,35],0]=124
        t['ids'][0,47,0]=124
        n,c,m=aggregate([dict(n=len(a),trace=a) for a in (t[:1],t[1:])])
        np.testing.assert_array_equal(c[:,11,124],[5,5,1])
        np.testing.assert_allclose(c[:,11]/n,scores(t)[0])
        np.testing.assert_allclose(m[:,11],scores(t)[1])
        for i,base in enumerate([6,24,36]):
            for j in range(12):
                self.assertEqual(c[i,j,base+j+7],5)
        t['ids'][0,6,0]=7
        with self.assertRaises(ValueError): aggregate([dict(n=5,trace=t)])
