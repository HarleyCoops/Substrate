"""Slow audit of all trained logits. Run from the experiment directory after both fits."""
import ctypes as ct
import hashlib
import json
import math
from pathlib import Path
import unittest

import numpy as np
import torch
from torch.nn import functional as F

from bench import directory
from model import ARMS, Loop, ROOT_D, T, rope
from train import DEPTHS, SEEDS, corpus


class Trained(unittest.TestCase):
    @torch.no_grad()
    def test_all_windows(self):
        torch.set_num_threads(1)
        _, held = corpus()
        windows = torch.tensor(held, dtype=torch.long)
        count = 0
        max_diff = max_loss_diff = 0.0
        for anchored in (False, True):
            root = directory(anchored)
            reference = json.loads((root/'train.json').read_bytes())['runs']
            lib = ct.CDLL(str(root/'loop.so'))
            forward = lib.forward
            forward.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_int, ct.c_int, ct.c_void_p]
            forward.restype = None
            for seed in SEEDS:
                ref = reference[str(seed)]
                blob = (root/f'seed{seed}.bin').read_bytes()
                self.assertEqual(len(blob), 480128)
                self.assertEqual(hashlib.sha256(blob).hexdigest(), ref['payload_sha256'])
                self.assertEqual(blob[-held.nbytes:], held.tobytes())
                table = rope().contiguous()
                self.assertEqual(blob[467712:471808], table.numpy().tobytes())
                weights = np.frombuffer(blob, '<f8', count=3*19488).reshape(3, -1)
                for i, arm in enumerate(ARMS):
                    # Reverse fixed scale folding independently of Loop.export.
                    net = Loop(arm, seed).double().eval()
                    layout = [(net.emb, 1.), (net.qkv, ROOT_D), (net.o, 1/ROOT_D),
                              (net.up, ROOT_D), (net.down, (1 if i == 0 else .5)/ROOT_D)]
                    if net.skip is not None:
                        layout.append((net.skip, 1.))
                    layout.append((net.readout, ROOT_D))
                    start = 0
                    for layer, scale in layout:
                        end = start + layer.weight.numel()
                        layer.weight.copy_(torch.tensor(weights[i, start:end]).view_as(layer.weight)/scale)
                        start = end
                    self.assertEqual(start, 19488)
                    for depth in DEPTHS:
                        expected = net(windows[:, :-1], depth, anchored=anchored)
                        actual = torch.full_like(expected, math.nan, memory_format=torch.contiguous_format)
                        for block, out in zip(held, actual, strict=True):
                            forward(weights[i].ctypes.data, table.data_ptr(), block.ctypes.data,
                                    i, depth, out.data_ptr())
                        delta = (actual-expected).abs().max().item()
                        self.assertLess(delta, 2e-9, (seed, arm, depth))
                        self.assertTrue(torch.equal(actual.argmax(-1), expected.argmax(-1)))
                        loss = F.cross_entropy(actual.flatten(0, 1), windows[:, 1:].reshape(-1))
                        loss_diff = abs(loss.item()/math.log(2) - ref[arm]['reference'][str(depth)]['bpb'])
                        self.assertLess(loss_diff, 1e-8)
                        max_diff = max(delta, max_diff)
                        max_loss_diff = max(loss_diff, max_loss_diff)
                        count += actual.numel()
                print('payload verified', root, seed, flush=True)
        print('logits', count, 'max abs delta', max_diff, 'max training BPB delta', max_loss_diff)


if __name__ == '__main__':
    unittest.main()
