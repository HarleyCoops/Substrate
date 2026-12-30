"""ARM64 interface test against unchanged Phase 08 on a deterministic tiny store."""
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE.parent/'08-intellect4-pi5'
sys.path[:0] = [str(BASE/p) for p in ('store','tests','edit')]
import make_tiny_intellect4 as tiny
import patch
from pi5_verify_edits import Pi5PipeEngine


class Link(unittest.TestCase):
    def test_gate(self):
        from link import Gated, BIN
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store, overlay = root/'tiny.store', root/'x.subp'
            tiny.generate_tiny_model(root/'tiny.gguf', store, seed=20260417)
            b = patch.read_store_binding(store)
            n = b['moe_inter']*b['n_shared_experts']
            rng = np.random.default_rng(22)
            v = rng.normal(size=(1,n)).astype('f')
            u = rng.normal(size=(1,b['n_embd'])).astype('f')
            rec = patch.PatchRecord(patch.SITE_SHARED_DOWN,b['n_layers']-1,-1,v,u,alpha=1.)
            patch.pack_subpatch(overlay,[rec],store_path=store)
            native = Pi5PipeEngine(BASE/'build/intellect4-pi5',store,cache_mib=32)
            gated = Gated(store, root/'routes.csv', n, cache=32)
            try:
                refs = []
                keys = []
                for active in (False, True):
                    native.reset()
                    if active:
                        native.load_patch(overlay)
                    response = native.cmd('GEN 3 1,2,3,4')
                    refs.append(native.dump_logits(root/'ref'))
                    gated.clear_patches()
                    gated.reset()
                    gated.prefill_only([1,2,3])
                    gated.load_patch(overlay)
                    ids, captures = gated.generate(4, 3, lambda k: active)
                    self.assertEqual(response,'OK '+','.join(map(str,ids)))
                    self.assertEqual(len(captures),3)
                    self.assertGreater(np.linalg.norm(captures[0]),0)
                    keys.append(captures[0])
                    self.assertEqual(gated.dump_logits(root/'test').tobytes(),refs[-1].tobytes())
                self.assertFalse(np.array_equal(*refs))
                np.testing.assert_array_equal(*keys)
                gated.clear_patches()
                gated.reset()
                self.assertTrue(gated.cmd('GEN 3 1,2,3,4').startswith('OK '))
                self.assertEqual(gated.dump_logits(root/'post').tobytes(),refs[0].tobytes())
                # An unrecognized authorization byte must never apply the patch.
                gated.load_patch(overlay)
                gated.send('GEN 1 4')
                gated.key()
                gated.sock.sendall(b'X')
                self.assertEqual(gated.proc.wait(timeout=8),91)
            finally:
                gated.close()
                native.close()
                for f in (native.proc.stdin,native.proc.stdout,native.proc.stderr):
                    if f: f.close()


if __name__=='__main__':
    unittest.main()
