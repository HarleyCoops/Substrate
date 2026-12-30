"""CPU checks, no network or training required."""
import math
import unittest

import torch


class Geometry(unittest.TestCase):
    def test_step_against_dense_cayley(self):
        from model import spin
        torch.manual_seed(46)
        for magnitude in (0, 1e-8, 0.8, 50):
            s = torch.randn(24, dtype=torch.double)
            s /= s.norm()
            b = torch.randn_like(s) * magnitude
            # Independent dense skew solve and projective form of the boost.
            eye = torch.eye(24, dtype=s.dtype)
            j = torch.kron(eye[:12, :12], torch.tensor([[0., -1.], [1., 0.]], dtype=s.dtype))
            jb = j @ b
            a = (b.dot(b)*j + b.outer(jb) - jb.outer(b)) / (16 * (b.dot(b) + 1e-12).sqrt())
            r = torch.linalg.solve(eye-a, (eye+a) @ s)
            p = b / (16 + b.dot(b) / 0.41742430504416006**2).sqrt()
            v = p / (1 + p.dot(p)/4)
            expected = v + (1-v.dot(v)) * (r+v) / (r+v).square().sum()
            y = spin(s, b)
            torch.testing.assert_close(y, expected, rtol=0, atol=2e-12)
            self.assertAlmostEqual(y.norm().item(), 1., places=12)
            self.assertGreaterEqual(y.dot(b).item() + 1e-10, s.dot(b).item())


class Protocol(unittest.TestCase):
    def test_matched_causal_models(self):
        from model import ARMS, Loop, T, WIDTH
        x = torch.randint(256, (2, T))
        for arm in ARMS:
            net = Loop(arm, 42).double()
            self.assertEqual(sum(t.numel() for t in net.parameters()), 19488)
            self.assertEqual(net.export().shape, (19488,))
            first = net(x, 3)
            self.assertEqual(first.shape, (2, T, 256))
            altered = x.clone()
            altered[:, 23:] ^= 127
            torch.testing.assert_close(first[:, :23], net(altered, 3)[:, :23], atol=0, rtol=0)
            self.assertFalse(torch.equal(first, net(x, 1)))
            first.square().mean().backward()
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in net.parameters()))
        self.assertEqual(WIDTH, 24)

    def test_detached_training_keeps_anchor_live(self):
        from model import ARMS, Loop, T
        from train import depths
        schedule = depths(42)
        self.assertEqual(set(schedule), set(range(2, 8)))
        self.assertEqual(schedule, depths(42))
        x = torch.arange(T)[None]
        for arm in ARMS:
            net = Loop(arm, 43).double()
            y = net(x, 6, anchored=True, truncate=True)
            z = net(x, 6, anchored=True)
            torch.testing.assert_close(y, z, atol=0, rtol=0)
            self.assertFalse(torch.equal(y, net(x, 6)))
            grad = torch.autograd.grad(y.square().mean(), net.emb.weight)[0]
            ref = torch.autograd.grad(z.square().mean(), net.emb.weight)[0]
            self.assertGreater(grad.norm().item(), 0.)
            self.assertFalse(torch.allclose(grad, ref))

    def test_split_and_order(self):
        from train import corpus, batch_indices
        train, test = corpus()
        self.assertEqual(test.shape, (128, 65))
        self.assertEqual(len(set(map(bytes, test))), 128)
        self.assertFalse(any(bytes(block) in train for block in test))
        self.assertTrue(torch.equal(batch_indices(42, len(train)), batch_indices(42, len(train))))


class Assembly(unittest.TestCase):
    @torch.no_grad()
    def test_forward(self):
        import ctypes as ct
        from pathlib import Path
        from model import ARMS, Loop, T, rope
        for anchored in (False, True):
            name = 'build/variable/loop.so' if anchored else 'build/loop.so'
            self.assertTrue(Path(name).is_file(), f'ARM64 transformer missing: {name}')
            self.check_forward(ct, name, anchored, ARMS, Loop, T, rope)

    def check_forward(self, ct, name, anchored, ARMS, Loop, T, rope):
        so = ct.CDLL(name)
        f = so.forward
        f.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_int, ct.c_int, ct.c_void_p]
        f.restype = None
        ids = torch.arange(T, dtype=torch.uint8) * 31
        trig = rope().contiguous()
        for i, arm in enumerate(ARMS):
            model = Loop(arm, 43).double()
            weights = model.export()
            for loops in (1, 3, 12):
                out = torch.full((T, 256), torch.nan, dtype=torch.double)
                f(weights.ctypes.data, trig.data_ptr(), ids.data_ptr(), i, loops, out.data_ptr())
                ref = model(ids.long()[None], loops, anchored=anchored)[0]
                torch.testing.assert_close(out, ref, atol=2e-10, rtol=0)

    def test_score(self):
        import ctypes as ct
        from pathlib import Path
        self.assertTrue(Path('build/score.so').is_file(), 'ARM64 scorer missing')
        so = ct.CDLL('./build/score.so')
        so.score.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_void_p]
        so.score.restype = None
        torch.manual_seed(34)
        for amp in (0., 1., 14.):
            logits = torch.randn(64, 256, dtype=torch.double)*amp
            target = torch.randint(256, (64,), dtype=torch.uint8)
            target[3] = logits[3].argmax()
            expected = torch.nn.functional.cross_entropy(logits, target.long(), reduction='sum') / math.log(2)
            correct = (logits.argmax(-1) == target).sum().item()
            class Result(ct.Structure):
                _fields_ = [('bits', ct.c_double), ('correct', ct.c_uint64)]
            result = Result()
            so.score(logits.data_ptr(), target.data_ptr(), ct.byref(result))
            self.assertAlmostEqual(result.bits, expected.item(), places=9)
            self.assertEqual(result.correct, correct)

    def test_kernel(self):
        from pathlib import Path
        import ctypes as ct
        from model import spin
        self.assertTrue(Path('build/step.so').is_file(), 'Build the ARM64 spin step first')
        so = ct.CDLL('./build/step.so')
        torch.manual_seed(8)
        for scale in (0., 1e-9, .01, 1., 100.):
            s = torch.randn(24, dtype=torch.double)
            s /= s.norm()
            b = scale*torch.randn_like(s)
            expected = spin(s, b)
            so.spin_step(ct.c_void_p(s.data_ptr()), ct.c_void_p(b.data_ptr()))
            torch.testing.assert_close(s, expected, rtol=0, atol=2e-13)


if __name__ == '__main__':
    unittest.main()
