import unittest
import torch
from spinor98 import Books, PARAMS, matrix_weights
torch.set_num_threads(1)


class Tests(unittest.TestCase):
    def test_causal(self):
        torch.manual_seed(132)
        m = Books().eval()
        self.assertEqual(sum(p.numel() for p in m.parameters()), PARAMS)
        ids = torch.randint(256,(1,35))
        with torch.no_grad():
            z = m(ids)
            for i in (0, 1, 2, 3, 4, 5, 11, 17, 32):
                other = ids.clone()
                other[:,i:] = (other[:,i:]+1)%256
                torch.testing.assert_close(m(other)[:,:i+1], z[:,:i+1], atol=1e-5, rtol=1e-5)
                torch.testing.assert_close(m(ids[:,:i+1])[:,-1], z[:,i], atol=2e-5, rtol=1e-5)

    def test_train(self):
        torch.manual_seed(42)
        m = Books()
        torch.nn.init.normal_(m.bridge, std=.01)
        q = m.orthogonal()
        torch.testing.assert_close(q.transpose(-1,-2)@q, torch.eye(64).expand(6,-1,-1))
        ids = torch.randint(256,(2,71))
        y = m(ids,4,truncate=True)
        torch.testing.assert_close(y, m(ids,4))
        y.square().mean().backward()
        for name,p in m.named_parameters():
            self.assertTrue(p.grad is not None and p.grad.isfinite().all(), name)
        self.assertGreater(m.stem.weight.grad.norm().item(),0.)

    def test_weights(self):
        torch.manual_seed(42)
        a,b = torch.randn(2,2,6,12,12,dtype=torch.double)*.25
        k = torch.rand_like(a)+.1
        beta = torch.ones(6,1,1,dtype=torch.double)*4
        c = torch.randn(2,3,1,1,dtype=torch.double)
        mask = torch.ones(12,12,dtype=torch.bool).tril()
        p,q,x,y = matrix_weights(a,b,k,beta,c,mask)
        for t,v in zip((p,q,x,y),(1,1,0,0)):
            torch.testing.assert_close(t.sum(-1),torch.full_like(t.sum(-1),v))
            self.assertEqual(torch.count_nonzero(t[...,~mask]),0)
        self.assertTrue((p*q >= x*x+y*y-1e-12).all())
        p,q,_,_ = matrix_weights(a,b,k,beta,c*0,mask)
        target = (a*beta+k.log()).masked_fill(~mask,-torch.inf).softmax(-1)
        torch.testing.assert_close(p,target[:,0::2])
        torch.testing.assert_close(q,target[:,1::2])


if __name__ == '__main__':
    unittest.main()
