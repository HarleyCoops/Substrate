"""Gate 4 CI test suite: WARM/PIN assembly parity, renderers bridge, closed-loop residency,
multi-turn offline Prime Agent RLM tool loop, SAVE_KV/LOAD_KV prefix restore, and PNG plates.

Runs against build/intellect4-pi5 on the deterministic synthetic 4-layer INTELLECT-4 store
under qemu-aarch64 -cpu cortex-a76 (on x86_64) or natively on Linux AArch64.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock
from pathlib import Path

HERE = Path(__file__).resolve().parent
GATE_ROOT = HERE.parent
for p in (HERE, GATE_ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import make_tiny_intellect4 as tiny  # noqa: E402
from agent.plot_plates import main as plot_plates_main  # noqa: E402
from agent.prime_pi5 import (  # noqa: E402
    DEFAULT_SYSTEM_PROMPT,
    OFFLINE_TOOL_SCHEMAS,
    OfflineToolWorkspace,
    main as prime_pi5_main,
    spawn_engine_daemon,
)
from agent.renderer_bridge import (  # noqa: E402
    EngineSessionClient,
    PrefixContinuousStreamer,
    PrefixDivergenceError,
    load_offline_renderer,
    SyntheticByteTokenRenderer,
    ToolCallSpec,
)
from agent.residency_harness import (  # noqa: E402
    ClosedLoopResidencyHarness,
    DualHorizonBrickScorer,
    KVPrefixSnapshotManager,
    StoreHashLookahead,
    VALID_MODES,
)


class TestGate4PrimeAgent(unittest.TestCase):
    tmpdir: Path
    gguf_path: Path
    store_path: Path
    engine_bin: Path
    qemu_cmd: str

    @classmethod
    def setUpClass(cls) -> None:
        cls.engine_bin = GATE_ROOT / "build" / "intellect4-pi5"
        if not cls.engine_bin.is_file():
            subprocess.run(["make", "-C", str(GATE_ROOT), "all"], check=True)
        cls.qemu_cmd = os.environ.get("QEMU", "").strip()

        cls.tmpdir = Path(tempfile.mkdtemp(prefix="i4_gate4_ci_", dir="/tmp"))
        cls.gguf_path = cls.tmpdir / "tiny_intellect4.gguf"
        cls.store_path = cls.tmpdir / "tiny_intellect4.store"
        tiny.generate_tiny_model(cls.gguf_path, cls.store_path, seed=20260417)

    @classmethod
    def tearDownClass(cls) -> None:
        if hasattr(cls, "tmpdir") and cls.tmpdir.exists():
            shutil.rmtree(cls.tmpdir, ignore_errors=True)

    def _start_session(
        self,
        *,
        cache_mib: int = 1,
        max_seq: int = 512,
        routes_name: str = "routes.csv",
    ) -> tuple[Path, subprocess.Popen[bytes], EngineSessionClient, Path]:
        run_dir = Path(tempfile.mkdtemp(prefix="i4_g4_sess_", dir=str(self.tmpdir)))
        sock_path = run_dir / "engine.sock"
        routes_csv = run_dir / routes_name
        proc = spawn_engine_daemon(
            engine_bin=self.engine_bin,
            store_path=self.store_path,
            sock_path=sock_path,
            routes_csv_path=routes_csv,
            cache_mib=cache_mib,
            max_seq=max_seq,
            io_mode="auto",
            qemu_cmd=self.qemu_cmd,
        )
        client = EngineSessionClient.connect_unix(sock_path, timeout_s=15.0)
        return run_dir, proc, client, routes_csv

    @staticmethod
    def _stop_session(proc: subprocess.Popen[bytes], client: EngineSessionClient) -> None:
        try:
            client.quit()
        except Exception:
            client.close()
        try:
            proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            proc.kill()

    def test_01_warm_pin_unpin_zero_byte_logit_and_token_parity(self) -> None:
        """WARM, PIN (50% slot cap), and UNPIN_ALL produce 0-byte logit diff and 100% token parity."""
        prompt = [3, 9, 15, 21, 27, 33, 39, 45, 51, 57]

        # Run A: Cold unsteered baseline under forced 1 MiB LRU eviction (23 slots for 64 bricks)
        dir_a, proc_a, cli_a, _ = self._start_session(cache_mib=1)
        try:
            logits_a_path = dir_a / "logits_a.bin"
            toks_a = cli_a.gen_step(prompt, max_new=6)
            cli_a.dump_logits(logits_a_path)
            st_a = cli_a.stats()
            self.assertEqual(st_a["pinned"], 0)
            self.assertGreater(st_a["evictions"], 0)
        finally:
            self._stop_session(proc_a, cli_a)

        # Run B: Persistent PIN hitting 50% cap + WARM preloading + invalid spec rejection
        dir_b, proc_b, cli_b, _ = self._start_session(cache_mib=1)
        try:
            st0 = cli_b.stats()
            slots = st0["slots"]
            expected_pin_cap = slots // 2
            self.assertGreaterEqual(expected_pin_cap, 1)

            # Attempt to pin more than 50% of total slots -> must cap cleanly at slots // 2
            over_pin_bricks = [(i % 4, (i * 3) % 16) for i in range(expected_pin_cap + 6)]
            # Deduplicate while keeping order
            over_pin_bricks = list(dict.fromkeys(over_pin_bricks))
            self.assertGreater(len(over_pin_bricks), expected_pin_cap)
            pinned_cnt = cli_b.pin(over_pin_bricks)
            self.assertEqual(pinned_cnt, expected_pin_cap)

            # Warm 6 distinct bricks; first WARM loads non-resident ones, second WARM loads 0
            warm_candidates = [(3, e) for e in range(10, 16) if (3, e) not in over_pin_bricks[:expected_pin_cap]]
            loaded_first = cli_b.warm(warm_candidates)
            self.assertEqual(loaded_first, len(warm_candidates))
            loaded_second = cli_b.warm(warm_candidates)
            self.assertEqual(loaded_second, 0)

            # Out-of-bounds coordinates must return ERR without crashing session
            with self.assertRaises(RuntimeError):
                cli_b.send_raw("WARM 99:0")
            with self.assertRaises(RuntimeError):
                cli_b.send_raw("PIN 0:999")

            # Run identical prompt + 6 greedy tokens while 50% of slots stay pinned during eviction
            logits_b_path = dir_b / "logits_b.bin"
            toks_b = cli_b.gen_step(prompt, max_new=6)
            cli_b.dump_logits(logits_b_path)
            st_b = cli_b.stats()
            self.assertEqual(st_b["pinned"], expected_pin_cap)
            self.assertGreaterEqual(st_b["warmed"], len(warm_candidates))

            # UNPIN_ALL clears persistent pins back to 0
            self.assertEqual(cli_b.unpin_all(), 0)
            self.assertEqual(cli_b.stats()["pinned"], 0)
        finally:
            self._stop_session(proc_b, cli_b)

        self.assertEqual(toks_a, toks_b, "Greedy token IDs diverged under WARM/PIN steering")
        bytes_a = logits_a_path.read_bytes()
        bytes_b = logits_b_path.read_bytes()
        self.assertGreater(len(bytes_a), 0)
        self.assertEqual(bytes_a, bytes_b, "Logit dump differed by > 0 bytes under WARM/PIN steering")

    def test_02_renderers_bridge_prefix_continuity_and_gen1_streaming_parity(self) -> None:
        """GEN 1 live token streaming matches batch GEN N and rejects prefix re-tokenization drift."""
        # Real renderer round trips run separately with the frozen tokenizer.
        with self.assertRaises(ValueError):
            load_offline_renderer("synthetic", vocab_size=129280)

        # Long prompts can exceed either the byte or ID capacity of the wire protocol.
        for prompt in ([128016] * 8000, [1] * 8193):
            client = Mock()
            client.send_raw.return_value = "OK"
            EngineSessionClient.gen_step(client, prompt, 1)
            lines = [args[0][0] for args in client.send_raw.call_args_list]
            self.assertEqual([line.split()[1] for line in lines], ["0", "1"])
            self.assertTrue(all(len(line) < 32768 for line in lines))
            self.assertEqual([int(t) for line in lines for t in line.split()[2].split(",")], prompt)

        # Verify live GEN 1 streaming parity on the real ARM64 assembly engine across 2 turns
        rdr = SyntheticByteTokenRenderer(vocab_size=512, stop_ids=())
        msgs: list[dict[str, object]] = [{"role": "user", "content": "hello"}]

        _, proc, cli, _ = self._start_session(cache_mib=4)
        try:
            streamer = PrefixContinuousStreamer(cli, rdr)
            streamed_chunks: list[int] = []
            turn1, m1 = streamer.stream_turn(
                msgs,
                max_new_tokens=5,
                on_content_delta=lambda _txt, tid: streamed_chunks.append(tid),
                stop_on_tool_call=False,
            )
            self.assertEqual(len(turn1.completion_ids), 5)
            self.assertEqual(m1.generated_tokens, 5)

            # Batch reference from pos=0 for Turn 1
            full_t1 = rdr.render_ids(msgs, add_generation_prompt=True)
            cli.reset()
            batch_t1 = cli.gen_step(full_t1, max_new=5)
            self.assertEqual(turn1.completion_ids, batch_t1)

            # Replay Turn 1 into KV, append Turn 1 completion_ids + Turn 2 user message, and verify delta suffix
            cli.reset()
            streamer = PrefixContinuousStreamer(cli, rdr)
            turn1_replay, _ = streamer.stream_turn(msgs, max_new_tokens=5, stop_on_tool_call=False)
            self.assertEqual(turn1_replay.completion_ids, batch_t1)

            msgs.append({"role": "assistant", "content": turn1_replay.content, "completion_ids": turn1_replay.completion_ids})
            msgs.append({"role": "user", "content": "next"})

            full_t2, cur_pos_before_t2, delta_t2 = streamer.compute_unforwarded_suffix(msgs)
            # Only the last token of Turn 1 + END_ID + Turn 2 user tokens + assistant header are unforwarded!
            self.assertEqual(cur_pos_before_t2, len(full_t1) + 4)
            self.assertLess(len(delta_t2), len(full_t2))

            turn2, _ = streamer.stream_turn(msgs, max_new_tokens=4, stop_on_tool_call=False)

            # Compare Turn 2 streamed tokens against a single full-history one-shot batch evaluation!
            cli.reset()
            batch_t2 = cli.gen_step(full_t2, max_new=4)
            self.assertEqual(turn2.completion_ids, batch_t2)

            # Mutating historical message must raise PrefixDivergenceError instead of re-tokenizing
            bad_msgs = [{"role": "user", "content": "MUTATED"}, *msgs[1:]]
            with self.assertRaises(PrefixDivergenceError):
                streamer.compute_unforwarded_suffix(bad_msgs)
        finally:
            self._stop_session(proc, cli)

    def test_03_tid2eid_lookahead_and_dual_horizon_residency_scorer(self) -> None:
        """StoreHashLookahead matches 100% of hash-layer experts in --routes CSV and scorer updates profiles."""
        lookahead = StoreHashLookahead(self.store_path, max_lookahead_layers=3)
        self.assertEqual(lookahead.lookahead_layers, 2)  # tiny_intellect4 has n_hash_layers=2

        test_tokens = [5, 19, 42, 108, 255, 310]
        predicted = set(lookahead.lookahead_bricks(test_tokens))
        self.assertGreater(len(predicted), 0)

        profile_dir = Path(tempfile.mkdtemp(prefix="i4_prof_", dir=str(self.tmpdir)))
        _, proc, cli, routes_csv = self._start_session(cache_mib=2)
        try:
            _ = cli.gen_step(test_tokens, max_new=0)
            scorer = DualHorizonBrickScorer(
                routes_csv_path=routes_csv,
                profile_dir=profile_dir,
                hash_layer_cutoff=lookahead.header.n_hash_layers,
            )
            scorer.set_mode("code")
            tail = scorer.tail_routes_csv()
            self.assertEqual(tail.positions_delta, len(test_tokens))
            self.assertGreater(len(tail.top_layer_experts), 0)

            # Parse actual hash-layer (L0, L1) bricks emitted by the assembly router
            observed_hash: set[tuple[int, int]] = set()
            for raw in routes_csv.read_text(encoding="utf-8").splitlines():
                line = raw.strip()
                if not line or line.startswith("layer"):
                    continue
                parts = [int(x) for x in line.split(",")]
                if parts[0] < lookahead.lookahead_layers:
                    for eid in parts[3:]:
                        observed_hash.add((parts[0], eid))

            self.assertEqual(predicted, observed_hash)

            # Verify all 3 mode profile JSONs exist and profile_code.json recorded bricks
            scorer.save_all_profiles()
            for mode in VALID_MODES:
                p = profile_dir / f"profile_{mode}.json"
                self.assertTrue(p.is_file())
            code_prof = json.loads((profile_dir / "profile_code.json").read_text(encoding="utf-8"))
            self.assertGreater(len(code_prof["bricks"]), 0)

            # Exercise idle steering against live engine
            steer = scorer.steer_idle_window(cli, mode="code", pin_fraction=0.35, warm_limit=8)
            self.assertGreater(steer["pinned"], 0)
            self.assertLessEqual(steer["pinned"], cli.stats()["slots"] // 2)
        finally:
            self._stop_session(proc, cli)

    def test_kv_precision_snapshots_and_rollback(self) -> None:
        """One prefix under both precisions must leave the original F16 snapshot usable."""
        root = self.tmpdir / "precision"
        kv_dir = root / "kv"
        original = None
        for name, bits, options in (
            ("initial", 16, ["--save-system-kv"]),
            ("pilot", 32, ["--kv-type", "f32", "--save-system-kv"]),
            ("rollback", 16, ["--kv-type", "f16"]),
        ):
            session = root / name
            rc = prime_pi5_main([
                "--engine", str(self.engine_bin), "--store", str(self.store_path),
                "--qemu", self.qemu_cmd, "--cache-mib", "1", "--max-seq", "128",
                "--tokenizer", "synthetic", "--no-tools", "--quiet",
                "--session-dir", str(session), "--kv-dir", str(kv_dir),
                "--system-prompt", "Test", "--prompt", "Hello", "--max-new-tokens", "2",
                *options,
            ])
            self.assertEqual(rc, 0)
            summary = json.loads((session / "summary.json").read_text())
            self.assertEqual(summary["final_engine_stats"]["kv_bits"], bits)
            loaded = [Path(e["kv_path"]) for e in summary["kv_events"] if e["action"] == "load_kv"]
            self.assertEqual(len(loaded), 1)
            self.assertEqual(loaded[0].parent, kv_dir if bits == 16 else kv_dir / "f32")
            if name == "initial":
                original = loaded[0].read_bytes()
            if name == "rollback":
                self.assertEqual(loaded[0].read_bytes(), original)

    def test_reading_packet_is_a_fixed_bounded_tool_surface(self) -> None:
        packet = self.tmpdir / "packet.txt"
        packet.write_text("床前看月光，\n疑是地上霜。\n举头望山月，\n低头思故乡。\n", encoding="utf-8")
        ws = OfflineToolWorkspace(self.tmpdir, reading_packet=packet)
        self.addCleanup(ws.close)
        self.assertEqual([s["name"] for s in ws.tool_schemas], ["find_lines", "read_lines"])
        packet.write_text("replaced\n", encoding="utf-8")

        def call(name, **args):
            return ws.execute(ToolCallSpec("test", name, args))

        self.assertEqual(call("find_lines", query="月")["lines"], [1, 3])
        self.assertEqual(call("find_lines", query=".*")["lines"], [])
        self.assertEqual(call("read_lines", start=3, end=4)["content"], "3: 举头望山月，\n4: 低头思故乡。")
        for tool in OFFLINE_TOOL_SCHEMAS:
            self.assertFalse(call(tool["name"])["ok"])
        self.assertIsNone(ws._worker)
        self.assertFalse(call("find_lines", query="")["ok"])
        self.assertFalse(call("read_lines", start=1, end=2, path="elsewhere")["ok"])
        for a, b in [(0, 1), (1, 5), (4, 2), (True, 1), (1, "3")]:
            self.assertFalse(call("read_lines", start=a, end=b)["ok"])

    def test_reading_packet_limits(self) -> None:
        folder = self.tmpdir / "packet-root"
        folder.mkdir()
        packet = folder / "text.txt"
        for raw in (b"", " \t\u3000\n".encode("utf-8"), b"\xff", b"x" * 161, b"a\n" * 32769):
            packet.write_bytes(raw)
            with self.assertRaises(ValueError):
                OfflineToolWorkspace(folder, reading_packet=packet)
        link = folder / "outside"
        link.symlink_to(self.store_path)
        with self.assertRaises(PermissionError):
            OfflineToolWorkspace(folder, reading_packet=link)
        packet.write_text("月\n" * 14, encoding="utf-8")
        ws = OfflineToolWorkspace(folder, reading_packet=packet)
        self.addCleanup(ws.close)
        hits = ws.execute(ToolCallSpec("a", "find_lines", {"query": "月"}))
        self.assertEqual((hits["lines"], hits["total"]), (list(range(1, 13)), 14))
        self.assertFalse(ws.execute(ToolCallSpec("b", "read_lines", {"start": 2, "end": 6}))["ok"])

    def test_reading_packet_cli_and_prefix(self) -> None:
        rdr = SyntheticByteTokenRenderer(vocab_size=512)
        packet = self.tmpdir / "lines.txt"
        packet.write_text("床前明月光，\n疑是地上霜。\n", encoding="utf-8")
        guided = self.tmpdir / "packet-guided.json"
        steps = []
        for name, args in [("find_lines", {"query": "霜"}), ("read_lines", {"start": 2, "end": 2})]:
            payload = json.dumps({"name": name, "arguments": args})
            steps.append([rdr.TOOL_OPEN, *rdr.encode_text(payload), rdr.TOOL_CLOSE])
        steps.append([*rdr.encode_text("Line 2"), rdr.END_ID])
        guided.write_text(json.dumps(steps), encoding="utf-8")
        out = self.tmpdir / "packet-session"
        args = ["--store", str(self.store_path), "--tokenizer", "synthetic", "--cache-mib", "1",
                "--workspace", str(self.tmpdir), "--reading-packet", packet.name, "--quiet",
                "--session-dir", str(out), "--kv-dir", str(self.tmpdir / "packet-kv"),
                "--save-system-kv", "--no-steering", "--max-seq", "2048", "--prompt", "Check line 2",
                "--guided-completions-json", str(guided)]
        self.assertEqual(prime_pi5_main(args), 0)
        r = json.loads((out / "summary.json").read_bytes())
        self.assertEqual(r["tool_names"], ["find_lines", "read_lines"])
        self.assertEqual(r["packet_sha256"], hashlib.sha256(packet.read_bytes()).hexdigest())
        self.assertEqual([e["action"] for e in r["kv_events"]], ["save_kv", "load_kv"])
        tools = [(e["tool"], e["ok"]) for e in r["runs"][0]["phases"] if e["phase"] == "tool"]
        self.assertEqual(tools, [("find_lines", True), ("read_lines", True)])

    def test_04_multi_turn_agent_tool_loop_kv_resume_parity_and_plates(self) -> None:
        """Full multi-turn RLM agent loop + SAVE_KV/LOAD_KV + greedy parity with/without WARM/PIN + PNG plates."""
        # 1. Direct unit check of all 5 offline tools + path escape protection
        ws = OfflineToolWorkspace(GATE_ROOT)
        self.addCleanup(ws.close)
        self.assertEqual(ws.execute(ToolCallSpec("c1", "multiply", {"a": 17, "b": 23}))["result"], 391)
        r_py1 = ws.execute(ToolCallSpec("c2", "python_exec", {"code": "rlm_acc = 17 * 23\nrlm_acc"}))
        self.assertTrue(r_py1["ok"])
        self.assertEqual(r_py1["result"], "391")
        r_py2 = ws.execute(ToolCallSpec("c3", "python_exec", {"code": "rlm_acc + 9"}))
        self.assertEqual(r_py2["result"], "400")
        blocked = ws.execute(ToolCallSpec("network", "python_exec", {"code": "import socket; socket.socket()"}))
        self.assertFalse(blocked["ok"])
        self.assertIn("PermissionError", blocked["error"])
        self.assertEqual(ws.execute(ToolCallSpec("again", "python_exec", {"code": "rlm_acc"}))["result"], "391")
        r_ls = ws.execute(ToolCallSpec("c4", "list_dir", {"path": "agent"}))
        self.assertTrue(r_ls["ok"])
        self.assertIn("prime_pi5.py", r_ls["entries"])
        r_rd = ws.execute(ToolCallSpec("c5", "read_file", {"path": "Makefile", "max_lines": 5}))
        self.assertTrue(r_rd["ok"])
        self.assertGreater(r_rd["total_lines"], 5)
        r_git = ws.execute(ToolCallSpec("c6", "git_log", {"n": 2}))
        self.assertTrue(r_git["ok"])
        r_esc = ws.execute(ToolCallSpec("c7", "read_file", {"path": "../../../../etc/passwd"}))
        self.assertFalse(r_esc["ok"])

        # 2. Construct guided Turn 1 completions (<|thought|> -> multiply(17,23) -> python_exec -> final answer)
        #    leaving Turn 2 unscripted so Turn 2 executes pure greedy argmax on Cortex-A76!
        rdr = SyntheticByteTokenRenderer(vocab_size=512)
        call_1 = json.dumps({"name": "multiply", "arguments": {"a": 17, "b": 23}}, separators=(",", ":"))
        guided_step_1 = [
            rdr.THOUGHT_OPEN,
            *rdr.encode_text("Call multiply for 17 * 23."),
            rdr.THOUGHT_CLOSE,
            rdr.TOOL_OPEN,
            *rdr.encode_text(call_1),
            rdr.TOOL_CLOSE,
        ]
        call_2 = json.dumps(
            {"name": "python_exec", "arguments": {"code": "verified = 17 * 23\nverified"}},
            separators=(",", ":"),
        )
        guided_step_2 = [
            rdr.THOUGHT_OPEN,
            *rdr.encode_text("Verify in persistent Python RLM."),
            rdr.THOUGHT_CLOSE,
            rdr.TOOL_OPEN,
            *rdr.encode_text(call_2),
            rdr.TOOL_CLOSE,
        ]
        guided_step_3 = [
            rdr.THOUGHT_OPEN,
            *rdr.encode_text("Both tools agree on 391."),
            rdr.THOUGHT_CLOSE,
            *rdr.encode_text("Verified answer: 17 * 23 = 391."),
            rdr.END_ID,
        ]
        guided_json = self.tmpdir / "guided_turns.json"
        guided_json.write_bytes(
            json.dumps([guided_step_1, guided_step_2, guided_step_3]).encode("utf-8")
        )

        kv_dir = self.tmpdir / "kv_sessions"
        sess_steered = self.tmpdir / "session_steered"
        sess_unsteered = self.tmpdir / "session_unsteered"

        common_args = [
            "--engine",
            str(self.engine_bin),
            "--store",
            str(self.store_path),
            "--tokenizer",
            "synthetic",
            "--workspace",
            str(GATE_ROOT),
            "--cache-mib",
            "1",
            "--max-seq",
            "1024",
            "--max-new-tokens",
            "6",
            "--qemu",
            self.qemu_cmd,
            "--guided-completions-json",
            str(guided_json),
            "--prompt",
            "Multiply 17 by 23 using multiply and verify with python_exec.",
            "--prompt",
            "State a short follow-up token sequence.",
            "--quiet",
        ]

        # Run 1: With SAVE_KV + LOAD_KV prefix restore + closed-loop tid2eid WARM + tool-window PIN/WARM
        rc1 = prime_pi5_main(
            [
                *common_args,
                "--kv-dir",
                str(kv_dir),
                "--session-dir",
                str(sess_steered),
                "--prefill-batch", "16",
                "--save-system-kv",
            ]
        )
        self.assertEqual(rc1, 0)

        # Run 2: Without steering (--no-steering) and fresh empty KV dir (cold prefill from pos=0)
        rc2 = prime_pi5_main(
            [
                *common_args,
                "--kv-dir",
                str(self.tmpdir / "kv_empty"),
                "--session-dir",
                str(sess_unsteered),
                "--no-steering",
            ]
        )
        self.assertEqual(rc2, 0)

        sum_steered = json.loads((sess_steered / "summary.json").read_text(encoding="utf-8"))
        sum_unsteered = json.loads((sess_unsteered / "summary.json").read_text(encoding="utf-8"))

        self.assertEqual(sum_steered["final_engine_stats"]["prefill_batch"], 16)
        self.assertEqual(sum_unsteered["final_engine_stats"]["prefill_batch"], 1)

        # Verify SAVE_KV and LOAD_KV both executed in the steered session
        kv_actions = [ev["action"] for ev in sum_steered["kv_events"]]
        self.assertIn("save_kv", kv_actions)
        self.assertIn("load_kv", kv_actions)

        phases_s = sum_steered["runs"][0]["phases"]
        phases_u = sum_unsteered["runs"][0]["phases"]
        phase_names = [p["phase"] for p in phases_s]
        self.assertEqual(
            phase_names,
            ["model_to_tool", "tool", "model_to_tool", "tool", "model_after_tool", "model_turn"],
        )
        self.assertEqual([p["phase"] for p in phases_u], phase_names)

        # Verify closed-loop PIN and WARM activated during tool execution in the steered session
        self.assertGreater(sum_steered["final_engine_stats"]["warmed"], 0)
        self.assertGreater(phases_s[1]["pinned"], 0)
        self.assertEqual(sum_unsteered["final_engine_stats"]["warmed"], 0)
        self.assertEqual(sum_unsteered["final_engine_stats"]["pinned"], 0)

        # Verify 100% identical routes on the unscripted greedy Turn 2 between steered+LOAD_KV vs cold unsteered!
        def last_turn_routes(routes_file: Path, n_pos: int) -> list[str]:
            rows = [
                ln.strip()
                for ln in routes_file.read_text(encoding="utf-8").splitlines()
                if ln.strip() and not ln.startswith("layer")
            ]
            # 4 layers per position
            tail_rows = rows[-(n_pos * 4) :]
            # Normalize out batch_n/tok_off columns so we compare (layer, e0, e1) sequence directly
            norm = []
            for r in tail_rows:
                cols = r.split(",")
                norm.append(f"{cols[0]}:{','.join(cols[3:])}")
            return norm

        turn2_pos = phases_s[-1]["positions"]
        self.assertEqual(turn2_pos, phases_u[-1]["positions"])
        self.assertEqual(
            last_turn_routes(sess_steered / "routes.csv", turn2_pos),
            last_turn_routes(sess_unsteered / "routes.csv", turn2_pos),
            "Unscripted greedy Turn 2 routes diverged between LOAD_KV+WARM/PIN and cold unsteered run!",
        )

        # 3. Generate PNG plates via agent/plot_plates.py and verify PNG headers & dimensions
        plates_dir = sess_steered / "plates"
        rc_plot = plot_plates_main(
            [
                "--phases",
                str(sess_steered / "phases.jsonl"),
                "--routes",
                str(sess_steered / "routes.csv"),
                "--out-dir",
                str(plates_dir),
                "--prefix",
                "pi5-v2",
                "--hash-layers",
                "2",
            ]
        )
        self.assertEqual(rc_plot, 0)
        for plate_name in ("pi5-v2-timeline.png", "pi5-v2-top-bricks.png"):
            plate_path = plates_dir / plate_name
            self.assertTrue(plate_path.is_file(), f"Missing generated plate {plate_path}")
            blob = plate_path.read_bytes()
            self.assertEqual(blob[:8], b"\x89PNG\r\n\x1a\n")
            self.assertEqual(blob[12:16], b"IHDR")
            width, height = struct.unpack(">II", blob[16:24])
            self.assertGreaterEqual(width, 600)
            self.assertGreaterEqual(height, 400)

        # 4. Verify stage_offline.sh --verify-only mode offline
        mock_stage = self.tmpdir / "mock_nvme_stage"
        (mock_stage / "wheels").mkdir(parents=True)
        (mock_stage / "tokenizer").mkdir(parents=True)
        w_file = mock_stage / "wheels" / "renderers-0.1.0-py3-none-any.whl"
        t_file = mock_stage / "tokenizer" / "tokenizer.json"
        w_file.write_bytes(b"mock-wheel-payload")
        t_file.write_text('{"version":"1.0"}\n', encoding="utf-8")
        sums = (
            f"{hashlib.sha256(t_file.read_bytes()).hexdigest()}  tokenizer/tokenizer.json\n"
            f"{hashlib.sha256(w_file.read_bytes()).hexdigest()}  wheels/renderers-0.1.0-py3-none-any.whl\n"
        )
        (mock_stage / "SHA256SUMS").write_text(sums, encoding="utf-8")
        cp = subprocess.run(
            ["bash", str(GATE_ROOT / "agent" / "stage_offline.sh"), "--verify-only", str(mock_stage)],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(cp.returncode, 0, msg=cp.stderr)
        self.assertIn("PASS", cp.stdout)


if __name__ == "__main__":
    unittest.main()
