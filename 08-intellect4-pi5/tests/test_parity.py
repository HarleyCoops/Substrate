"""End-to-end ARM64 assembly engine vs. llama.cpp reference oracle parity tests.

Verifies on a deterministic synthetic 4-layer INTELLECT-4 (LLM_ARCH_DEEPSEEK4) model:
1. Identical greedy token IDs and logits within stated tolerance across SWA (ratio=0),
   CSA+LID (ratio=4), and HCA (ratio=128) attention tiers.
2. Identical MoE route-observer CSV expert selections across hash-routed and learned layers.
3. Bit-identical outputs under fixed-budget LRU cache eviction (--cache-mib 1 vs 64)
   and across I/O backends (auto/io_uring, mmap, pread64).
4. Persistent --pipe and --socket (AF_UNIX) servers and mid-sequence KV + compressor
   state save/load (SAVE_KV / RESET / LOAD_KV) bit-exactness.
"""

from __future__ import annotations

import json
import os
import shlex
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import make_tiny_intellect4 as tiny  # noqa: E402


def find_or_build_oracle() -> Path:
    candidates = []
    if os.environ.get("I4_ORACLE_BIN"):
        candidates.append(Path(os.environ["I4_ORACLE_BIN"]))
    candidates.extend(
        [
            ROOT / "baseline" / "work" / "i4-oracle",
            ROOT / "baseline" / "work" / "build" / "bin" / "i4-oracle",
            ROOT / "baseline" / "build" / "i4-oracle",
            ROOT / "baseline" / "build" / "bin" / "i4-oracle",
            Path("/tmp/i4-oracle-work/i4-oracle"),
            Path("/tmp/i4-oracle-work/build/bin/i4-oracle"),
        ]
    )
    for c in candidates:
        if c.exists() and os.access(c, os.X_OK):
            return c

    build_sh = ROOT / "baseline" / "build.sh"
    work_dir = Path("/tmp/i4-oracle-work")
    env = os.environ.copy()
    env["I4_ALLOW_NON_ARM64"] = "1"
    env["I4_TARGETS"] = "i4-oracle"
    subprocess.run(["bash", str(build_sh), str(work_dir)], env=env, check=True)
    for built in (work_dir / "i4-oracle", work_dir / "build" / "bin" / "i4-oracle"):
        if built.exists():
            return built
    raise FileNotFoundError(f"Failed to build i4-oracle under {work_dir}")


def parse_routes_csv(path: Path) -> dict[tuple[int, int], tuple[int, ...]]:
    """Parse v1 route CSV rows (layer,batch_n,tok_off,e0,e1,...) into {(seq_step, layer): sorted_or_tuple}."""
    per_layer_step: dict[int, int] = {}
    routes: dict[tuple[int, int], tuple[int, ...]] = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or line.startswith("layer"):
            continue
        parts = [int(x) for x in line.split(",")]
        layer = parts[0]
        experts = tuple(parts[3:])
        step = per_layer_step.get(layer, 0)
        per_layer_step[layer] = step + 1
        routes[(step, layer)] = experts
    return routes


class TestIntellect4Parity(unittest.TestCase):
    tmpdir: Path
    gguf_path: Path
    store_path: Path
    engine_bin: Path
    oracle_bin: Path
    qemu_prefix: list[str]

    @classmethod
    def setUpClass(cls) -> None:
        cls.engine_bin = ROOT / "build" / "intellect4-pi5"
        if not cls.engine_bin.exists():
            raise FileNotFoundError(f"Missing {cls.engine_bin}; build with 'make' first")
        cls.oracle_bin = find_or_build_oracle()
        qemu = os.environ.get("QEMU", "").strip()
        cls.qemu_prefix = shlex.split(qemu) if qemu else []

        # Place test artifacts on native Linux /tmp so AF_UNIX sockets and O_DIRECT work cleanly
        cls.tmpdir = Path(tempfile.mkdtemp(prefix="i4_parity_", dir="/tmp"))
        cls.gguf_path = cls.tmpdir / "tiny_i4.gguf"
        cls.store_path = cls.tmpdir / "tiny_i4.store"
        tiny.generate_tiny_model(cls.gguf_path, cls.store_path, seed=20260417)

    @classmethod
    def tearDownClass(cls) -> None:
        if hasattr(cls, "tmpdir") and cls.tmpdir.exists():
            shutil.rmtree(cls.tmpdir, ignore_errors=True)

    def run_engine(self, args: list[str], env: dict[str, str] | None = None) -> dict:
        cmd = [*self.qemu_prefix, str(self.engine_bin), "--store", str(self.store_path), *args]
        res = subprocess.run(cmd, env=env, capture_output=True, text=True, check=True)
        return json.loads(res.stdout)

    def run_oracle(self, args: list[str], env: dict[str, str] | None = None) -> dict:
        cmd = [
            str(self.oracle_bin),
            "--model",
            str(self.gguf_path),
            "--sequential-prefill",
            *args,
        ]
        res = subprocess.run(cmd, env=env, capture_output=True, text=True, check=True)
        return json.loads(res.stdout)

    def test_01_oracle_token_and_logit_agreement_fixed_prompts(self) -> None:
        prompt_suite = [
            ("single_bos", [0], 6, 1e-4),
            ("short_csa_boundary", [0, 11, 22, 33], 6, 1e-4),
            ("swa_eviction_10", [3, 9, 15, 21, 27, 33, 39, 45, 51, 57], 4, 1e-4),
            ("csa_lid_topk_18", [((i * 7 + 3) % 500 + 1) for i in range(18)], 4, 1e-4),
            ("hca_block_128", [((i * 7 + 3) % 500 + 1) for i in range(128)], 4, 0.10),
        ]

        for name, prompt_ids, n_gen, logit_tol in prompt_suite:
            with self.subTest(prompt=name):
                tok_csv = ",".join(str(t) for t in prompt_ids)
                olog = self.tmpdir / f"oracle_{name}.f32"
                elog = self.tmpdir / f"engine_{name}.f32"

                jo = self.run_oracle(
                    ["--tokens", tok_csv, "-n", str(n_gen), "--ignore-eos", "--dump-logits", str(olog)]
                )
                je = self.run_engine(
                    ["--tokens", tok_csv, "-n", str(n_gen), "--ignore-eos", "--dump-logits", str(elog)]
                )

                self.assertEqual(
                    je["generated_token_ids"],
                    jo["generated_token_ids"],
                    f"Greedy token mismatch on {name}: engine={je['generated_token_ids']} vs oracle={jo['generated_token_ids']}",
                )

                vo = np.fromfile(olog, dtype=np.float32)
                ve = np.fromfile(elog, dtype=np.float32)
                self.assertEqual(vo.size, 512)
                self.assertEqual(ve.size, 512)
                max_diff = float(np.max(np.abs(vo - ve)))
                self.assertLessEqual(
                    max_diff,
                    logit_tol,
                    f"Logit max_abs_diff {max_diff:.6g} exceeded tolerance {logit_tol} on {name}",
                )

    def test_02_route_observer_csv_agreement(self) -> None:
        prompt_ids = [((i * 7 + 3) % 500 + 1) for i in range(18)]
        tok_csv = ",".join(str(t) for t in prompt_ids)
        oroutes_path = self.tmpdir / "routes_oracle.csv"
        eroutes_path = self.tmpdir / "routes_engine.csv"

        env_o = os.environ.copy()
        env_o["SUBSTRATE_ROUTES"] = str(oroutes_path)
        jo = self.run_oracle(["--tokens", tok_csv, "-n", "4", "--ignore-eos"], env=env_o)
        je = self.run_engine(["--tokens", tok_csv, "-n", "4", "--ignore-eos", "--routes", str(eroutes_path)])
        self.assertEqual(je["generated_token_ids"], jo["generated_token_ids"])

        ro = parse_routes_csv(oroutes_path)
        re = parse_routes_csv(eroutes_path)
        # 18 prompt steps + (4 - 1) decode forward steps = 21 forward positions x 4 layers = 84 rows
        self.assertEqual(len(re), 21 * 4)
        self.assertEqual(set(re.keys()), set(ro.keys()))
        for key in sorted(re.keys()):
            # Hash layers preserve exact table order; learned layers select the identical top-4 set
            self.assertEqual(
                set(re[key]),
                set(ro[key]),
                f"Selected expert set mismatch at step/layer {key}: engine={re[key]} vs oracle={ro[key]}",
            )

    def test_03_lru_eviction_and_io_modes(self) -> None:
        prompt_ids = [((i * 7 + 3) % 500 + 1) for i in range(18)]
        tok_csv = ",".join(str(t) for t in prompt_ids)

        ref_log = self.tmpdir / "ref_64m.f32"
        j_ref = self.run_engine(
            ["--tokens", tok_csv, "-n", "4", "--cache-mib", "64", "--ignore-eos", "--dump-logits", str(ref_log)]
        )
        self.assertEqual(j_ref["cache_evictions"], 0)
        ref_bytes = ref_log.read_bytes()

        # 1 MiB budget -> 14 slots across 64 routed experts -> heavy LRU eviction
        ev_log = self.tmpdir / "evict_1m.f32"
        j_ev = self.run_engine(
            ["--tokens", tok_csv, "-n", "4", "--cache-mib", "1", "--ignore-eos", "--dump-logits", str(ev_log)]
        )
        self.assertGreater(j_ev["cache_evictions"], 20)
        self.assertGreater(j_ev["cache_hits"], 0)
        self.assertEqual(j_ev["generated_token_ids"], j_ref["generated_token_ids"])
        self.assertEqual(ev_log.read_bytes(), ref_bytes)

        # Verify auto, mmap, and pread64 backends (plus explicit io_uring on native Linux kernels;
        # qemu-user linux-user returns -ENOSYS for io_uring_setup, which --io-mode auto handles via fallback).
        modes = ("auto", "mmap", "pread") if self.qemu_prefix else ("auto", "mmap", "pread", "uring")
        for mode in modes:
            mlog = self.tmpdir / f"mode_{mode}.f32"
            jm = self.run_engine(
                [
                    "--tokens",
                    tok_csv,
                    "-n",
                    "4",
                    "--cache-mib",
                    "1",
                    "--io-mode",
                    mode,
                    "--ignore-eos",
                    "--dump-logits",
                    str(mlog),
                ]
            )
            self.assertEqual(jm["generated_token_ids"], j_ref["generated_token_ids"])
            self.assertEqual(mlog.read_bytes(), ref_bytes)

    def test_layer_major_prefill(self) -> None:
        """Check bytes, including CSV order and all compressor state, under eviction."""
        for precision, length, batch in (("f16", 19, 8), ("f32", 129, 64)):
            with self.subTest(precision=precision, batch=batch):
                # Both fixtures wrap the sliding window and cross CSA boundaries.
                # F32 also fills an HCA block and ends with a scalar tail.
                ids = ",".join(str((i * 7 + 3) % 500 + 1) for i in range(length))
                common = [
                    "--tokens", ids, "-n", "4", "--ignore-eos", f"--kv-{precision}",
                    "--cache-mib", "1", "--max-seq", "256", "--io-mode", "pread",
                ]
                outputs = []
                for size in (1, batch):
                    stem = self.tmpdir / f"prefill-{precision}-{size}"
                    files = [stem.with_suffix(ext) for ext in (".f32", ".csv", ".kv")]
                    result = self.run_engine([
                        *common, "--dump-logits", str(files[0]), "--routes", str(files[1]),
                        "--save-kv", str(files[2]), *(["--prefill-batch", str(size)] if size > 1 else []),
                    ])
                    self.assertEqual(result["prefill_batch"], size)
                    self.assertEqual(result["final_pos"], length + 3)
                    self.assertEqual(len(files[1].read_text().splitlines()), 4 * (length + 3))
                    outputs.append((result, [file.read_bytes() for file in files]))
                (serial, expected), (chunked, actual) = outputs
                self.assertEqual(chunked["generated_token_ids"], serial["generated_token_ids"])
                for name, ref, got in zip(("logits", "routes", "KV"), expected, actual):
                    self.assertTrue(got == ref, f"{name} differ for {precision} batch {batch}")
                self.assertGreater(serial["cache_prefetches"], 0)
                self.assertEqual(chunked["cache_prefetches"], 0)
                self.assertLess(chunked["cache_bytes_read"], serial["cache_bytes_read"])

    def test_prefill_resume_without_observer(self) -> None:
        """A chunk may start at a nonzero KV position and end before its capacity."""
        prefix, suffix = "1,4,7,10,13", "16,19,22,25,28,31,34,37,40,43"
        snap = self.tmpdir / "batch-prefix.kv"
        args = ["--kv-f32", "--cache-mib", "1", "--io-mode", "mmap", "--ignore-eos"]
        self.run_engine([*args, "--tokens", prefix, "-n", "0", "--save-kv", str(snap)])
        ref = self.tmpdir / "batch-full.kv"
        out = self.tmpdir / "batch-resumed.kv"
        serial = self.run_engine([
            *args, "--tokens", prefix + "," + suffix, "-n", "3", "--save-kv", str(ref),
        ])
        resumed = self.run_engine([
            *args, "--tokens", suffix, "-n", "3", "--prefill-batch", "6",
            "--load-kv", str(snap), "--save-kv", str(out),
        ])
        self.assertEqual(resumed["generated_token_ids"], serial["generated_token_ids"])
        self.assertTrue(ref.read_bytes() == out.read_bytes())

    def test_prefill_input_limits(self) -> None:
        cmd = [*self.qemu_prefix, str(self.engine_bin), "--store", str(self.store_path)]
        for value in ("0", "-1", "65", "8x", "18446744073709551617"):
            with self.subTest(value=value):
                res = subprocess.run(
                    [*cmd, "--tokens", "1", "--prefill-batch", value], capture_output=True, text=True,
                )
                self.assertNotEqual(res.returncode, 0)
                self.assertIn("usage:", res.stderr)

        # A bad ID inside a chunk must not advance any layer of the session.
        proc = subprocess.run(
            [*cmd, "--prefill-batch", "4", "--pipe"], capture_output=True, text=True,
            input="GEN 1 1,2,512,4\nSTATS\nGEN 1 1,2,3,4\nSTATS\nQUIT\n", check=True,
        )
        error, first, ok, second, _ = proc.stdout.splitlines()
        self.assertTrue(error.startswith("ERR "))
        self.assertIn("pos=0 ", first)
        self.assertTrue(ok.startswith("OK "))
        self.assertIn("pos=4 ", second)

    def test_pilot_precision_and_rollback(self) -> None:
        """The hardware launcher must give the engine and reference the same precision."""
        engine = self.engine_bin
        if self.qemu_prefix:
            engine = self.tmpdir / "engine-wrapper"
            cmd = shlex.join([*self.qemu_prefix, str(self.engine_bin)])
            engine.write_text(f'#!/bin/sh\nexec {cmd} "$@"\n')
            engine.chmod(0o700)
        for bits, batch, options in (
            (32, 1, []),
            (32, 16, ["--prefill-batch", "16"]),
            (16, 1, ["--kv-type", "f16"]),
        ):
            report = self.tmpdir / f"pilot-f{bits}-batch{batch}.json"
            subprocess.run([
                sys.executable, str(ROOT / "pi" / "experiment.py"), "--allow-non-arm64",
                "--engine", str(engine), "--oracle", str(self.oracle_bin),
                "--store", str(self.store_path), "--gguf", str(self.gguf_path),
                "--cache-mib", "4", "--max-seq", "256", "--io-mode", "pread",
                "--pilot-suite", "short", "--out", str(report), *options,
            ], cwd=self.tmpdir, check=True, stdout=subprocess.DEVNULL, timeout=120)
            result = json.loads(report.read_text())
            self.assertEqual(result["engine"]["prefill_batch"], batch)
            self.assertEqual(result["engine"]["kv_bits_reported"], bits)
            self.assertEqual(result["oracle"]["kv_type"], f"f{bits}")
            comparison = result["comparison"]
            self.assertTrue(comparison["same_tokens"])
            self.assertTrue(comparison["kv_nvme_resume_verified"])
            self.assertEqual(comparison["matching_expert_sets"], 24)
            self.assertEqual(comparison["total_expert_sets"], 24)

    def test_04_pipe_and_unix_socket_and_kv_state_persistence(self) -> None:
        prefix = [((i * 7 + 3) % 500 + 1) for i in range(10)]  # pos 0..9 (mid-CSA & mid-HCA & wrapped SWA)
        suffix = [((i * 7 + 3) % 500 + 1) for i in range(10, 18)]
        full_csv = ",".join(str(t) for t in (prefix + suffix))
        prefix_csv = ",".join(str(t) for t in prefix)
        suffix_csv = ",".join(str(t) for t in suffix)

        # 1. Test --pipe persistent session
        pipe_cmd = [*self.qemu_prefix, str(self.engine_bin), "--store", str(self.store_path), "--pipe", "--ignore-eos"]
        proc = subprocess.Popen(
            pipe_cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            assert proc.stdin is not None and proc.stdout is not None
            proc.stdin.write(f"GEN 4 {full_csv}\n")
            proc.stdin.flush()
            line_gen = proc.stdout.readline().strip()
            self.assertTrue(line_gen.startswith("OK "), line_gen)
            ref_gen = [int(x) for x in line_gen[3:].split(",")]
            self.assertEqual(len(ref_gen), 4)

            proc.stdin.write("STATS\n")
            proc.stdin.flush()
            line_st = proc.stdout.readline().strip()
            self.assertIn("pos=21", line_st)

            proc.stdin.write("QUIT\n")
            proc.stdin.flush()
            self.assertEqual(proc.stdout.readline().strip(), "OK")
            proc.wait(timeout=5)
            self.assertEqual(proc.returncode, 0)
        finally:
            if proc.poll() is None:
                proc.kill()
            for p in (proc.stdin, proc.stdout, proc.stderr):
                if p is not None:
                    p.close()

        # 2. Test --socket (AF_UNIX) server + SAVE_KV / RESET / LOAD_KV mid-sequence resume
        sock_path = self.tmpdir / "i4.sock"
        kv_path = self.tmpdir / "prefix10.kv"
        sock_cmd = [
            *self.qemu_prefix,
            str(self.engine_bin),
            "--store",
            str(self.store_path),
            "--socket",
            str(sock_path),
            "--ignore-eos",
        ]
        sproc = subprocess.Popen(sock_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        try:
            deadline = time.time() + 5.0
            while not sock_path.exists():
                if sproc.poll() is not None:
                    err = sproc.stderr.read().decode("utf-8", errors="replace") if sproc.stderr else ""
                    raise RuntimeError(f"Socket server exited early: {err}")
                if time.time() > deadline:
                    raise TimeoutError(f"Timed out waiting for socket {sock_path}")
                time.sleep(0.02)

            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as cli:
                cli.connect(str(sock_path))
                f = cli.makefile("rw", encoding="utf-8", newline="\n")

                # Prefill prefix (10 tokens, max_new=0) and save KV + compressor snapshot to disk
                f.write(f"GEN 0 {prefix_csv}\n")
                f.flush()
                self.assertEqual(f.readline().strip(), "OK")

                f.write(f"SAVE_KV {kv_path}\n")
                f.flush()
                self.assertEqual(f.readline().strip(), "OK")
                self.assertTrue(kv_path.exists())

                # Reset KV cache completely, verify pos=0
                f.write("RESET\n")
                f.flush()
                self.assertEqual(f.readline().strip(), "OK")
                f.write("STATS\n")
                f.flush()
                self.assertIn("pos=0", f.readline().strip())

                # Restore KV snapshot from disk, verify pos=10, then feed suffix and generate 4 tokens
                f.write(f"LOAD_KV {kv_path}\n")
                f.flush()
                self.assertEqual(f.readline().strip(), "OK 10")

                f.write(f"GEN 4 {suffix_csv}\n")
                f.flush()
                resumed_line = f.readline().strip()
                self.assertTrue(resumed_line.startswith("OK "), resumed_line)
                resumed_gen = [int(x) for x in resumed_line[3:].split(",")]
                self.assertEqual(resumed_gen, ref_gen)

                f.write("QUIT\n")
                f.flush()
                self.assertEqual(f.readline().strip(), "OK")
                f.close()

            sproc.wait(timeout=5)
            self.assertEqual(sproc.returncode, 0)
        finally:
            if sproc.poll() is None:
                sproc.kill()
            for p in (sproc.stdout, sproc.stderr):
                if p is not None:
                    p.close()


if __name__ == "__main__":
    unittest.main()
