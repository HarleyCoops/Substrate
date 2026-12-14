"""CPU-only regression tests. No timing from this file is a GPU result."""
from contextlib import nullcontext
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import bench


class Comparison(unittest.TestCase):
    def test_placement(self):
        for line in ("", "offloaded 0/25 layers to GPU", "offloaded 23/25 layers to GPU"):
            with self.assertRaises(RuntimeError):
                bench.check_log(line,"host","25/25")
        log="load_tensors: offloaded 25/25 layers to GPU"
        self.assertEqual(bench.check_log(log,"reference",None),"25/25")
        with self.assertRaises(RuntimeError):
            bench.check_log(log,"ptx",None)
        with self.assertRaises(RuntimeError):
            bench.check_log(log+bench.MARKER,"host",None)

    def exercise(self, mismatch):
        def simulate(engine,model,prompts,steps,**kw):
            arm="reference" if engine=="reference" else ("host" if "MINI_STOCK_SITU" in kw["env"] else "ptx")
            self.assertEqual(kw["context"],65536)
            marker=bench.MARKER if arm=="ptx" else ""
            (kw["artifacts"]/(engine+".log")).write_text("offloaded 25/25 layers to GPU\n"+marker)
            return [dict(input=[1],output=[2 if mismatch and arm=="ptx" else 3]*steps,
                         timings=dict(predicted_per_second={"reference":20,"host":25,"ptx":30}[arm],
                                      prompt_ms=21,prompt_n=1),tokenize_ms=1,completion_ms=40)
                    for _ in prompts]

        with tempfile.TemporaryDirectory() as d, patch.object(bench,"probe",simulate), \
             patch.object(bench,"telemetry",lambda folder:nullcontext()),patch.object(bench,"output",return_value="fake"):
            root=Path(d)
            for engine in ("reference","candidate"):
                (root/engine).touch()
            out=root/"results"
            def go():
                return bench.main("test.gguf",root,65536,out)
            if mismatch:
                with self.assertRaisesRegex(ValueError,"output token 0"):
                    go()
                r=json.loads((out/"benchmark.json").read_text())
                self.assertEqual(r["status"],"failed")
                self.assertNotIn("median_decode_tps",r)
                self.assertEqual(len(r["runs"]),3)
            else:
                r=go()
                self.assertEqual(r["status"],"complete")
                self.assertEqual(r["ptx_vs_reference"],1.5)
                self.assertEqual(r["ptx_vs_host"],1.2)
                self.assertEqual(len(list(out.glob("*/*.log"))),6)
                with self.assertRaises(FileExistsError):
                    go()

    def test_order_and_summary(self):
        self.exercise(False)

    def test_mismatch_leaves_partial_report(self):
        self.exercise(True)

    def test_kernel(self):
        samples="\n".join(f"SITU {layout} {variant} {n} {value}"
                          for layout in ("separate","interleaved")
                          for variant,value in (("ptx",3),("stock",2)) for n in range(10))
        with tempfile.TemporaryDirectory() as d, patch.object(bench,"output",side_effect=["8.9","",samples]):
            root=Path(d)
            (root/"build-path").write_text(d)
            headers=root/"ggml/src/ggml-cuda"
            headers.mkdir(parents=True)
            for k in ("stock_situ.cuh","mini_situ.cuh"):
                (headers/k).touch()
            r=bench.kernel_profile(root,root)
            self.assertAlmostEqual(r["interleaved"]["speedup"],2/3)

    def test_restore_after_failure(self):
        from types import SimpleNamespace
        from unittest.mock import MagicMock
        from v2.profile_station import profile_station
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            for k in ("reference","candidate","weights","server.log"):
                (root/k).touch()
            active=MagicMock(root=root,binary=root/"candidate",model=root/"weights",log=root/"server.log")
            active.proc.poll.return_value=None
            active.get.return_value={"status":"ok"}
            cli=MagicMock()
            with patch.dict("sys.modules",{"ink":SimpleNamespace(install_cli=cli)}), \
                 patch("subprocess.Popen",side_effect=OSError("test launch failed")):
                with self.assertRaisesRegex(OSError,"test launch failed"):
                    profile_station(active)
            active.stop.assert_called_once()
            active.start.assert_called_once()
            cli.assert_called_once_with(active)
            self.assertEqual(len(list(root.glob("profile-*.zip"))),1)

    def test_health_timeout_and_launch_options(self):
        import run
        with tempfile.TemporaryDirectory() as d, patch("run.call") as call, \
             patch("run.subprocess.Popen") as launch:
            launch.return_value.poll.return_value=None
            call.side_effect=[{"status":"ok"},{"default_generation_settings":{"n_ctx":65536}},
                {},{"prompt":"abc"},{"tokens":[1]},{"tokens":[2],"content":"ok"}]
            run.probe("candidate","test.gguf",["abc"],1,benchmark=True,context=65536,artifacts=d)
            args=launch.call_args.args[0]
            self.assertEqual(args[args.index("-lv")+1],"4")
            self.assertEqual(call.call_args_list[0].kwargs["timeout"],2)
            self.assertNotIn("timeout",call.call_args.kwargs)
            launch.return_value.terminate.assert_called_once()
