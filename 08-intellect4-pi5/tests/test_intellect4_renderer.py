"""Offline INTELLECT-4 format and ARM64 socket integration, with scripted samples.

The tiny random model has a production-sized vocabulary here. It forwards every
ID, saves and restores real KV and computes logits. Only the sampled IDs are
substituted to exercise a predictable sequence of calls and replies.
"""
from __future__ import annotations

import contextlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from agent.prime_pi5 import (
    DEFAULT_SYSTEM_PROMPT, OFFLINE_TOOL_SCHEMAS as TOOLS, OfflineToolWorkspace,
    PrimePi5AgentRunner, spawn_engine_daemon,
)
from agent.renderer_bridge import EngineSessionClient, PrefixDivergenceError, load_offline_renderer
from agent.residency_harness import ClosedLoopResidencyHarness
from make_tiny_intellect4 import generate_tiny_model


class NativeRendererTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from renderers import Intellect4RendererConfig, create_renderer
        from renderers.base import load_tokenizer

        path = Path(os.environ["I4_TOKENIZER_DIR"]).resolve(strict=True)
        cls.tok = load_tokenizer(str(path))
        cls.ref = create_renderer(cls.tok, Intellect4RendererConfig())
        cls.adapter = load_offline_renderer(path, vocab_size=129280)
        cls.system = [{"role": "system", "content": DEFAULT_SYSTEM_PROMPT}]

    def completion(self, **fields):
        prompt = self.ref.render_ids(self.system, tools=TOOLS)
        return self.ref.render_ids([*self.system, dict(role="assistant", **fields)], tools=TOOLS)[len(prompt):]

    def test_boundaries(self):
        self.assertEqual(set(self.adapter.stop_token_ids), {1, 128016})
        call = {"name": "multiply", "arguments": {"a": 6, "b": 7}}
        ids = self.completion(tool_calls=[call, call])
        self.assertEqual(len(self.adapter.parse_response(ids, tools=TOOLS).tool_calls), 2)
        for cut in range(len(ids)):
            self.assertFalse(self.adapter.parse_response(ids[:cut], tools=TOOLS).tool_calls)
        self.assertFalse(self.adapter.parse_response(ids[:-1] + [1], tools=TOOLS).tool_calls)
        for bad in ({"name": "unknown"}, {"name": "multiply", "arguments": {"a": 1}},
                    {"name": "multiply", "arguments": {"a": "abc", "b": 1}}):
            with self.assertRaises(ValueError):
                self.adapter.parse_response(self.completion(tool_calls=[bad]), tools=TOOLS)
        with self.assertRaises(ValueError):
            self.adapter.parse_response(ids[:-2] + [128016], tools=TOOLS)

    def test_socket_and_kv(self):
        with tempfile.TemporaryDirectory(dir="/tmp") as d:
            root = Path(d)
            store, sock, routes = root / "tiny.store", root / "test.sock", root / "routes.csv"
            generate_tiny_model(root / "tiny.gguf", store, vocab_size=len(self.tok))
            proc = spawn_engine_daemon(
                engine_bin=ROOT / "build/intellect4-pi5", store_path=store, sock_path=sock,
                routes_csv_path=routes, cache_mib=4, max_seq=1024, qemu_cmd=os.environ.get("QEMU", ""),
            )
            try:
                client = EngineSessionClient.connect_unix(sock)
                try:
                    runner = PrimePi5AgentRunner(
                        client=client, renderer=self.adapter,
                        harness=ClosedLoopResidencyHarness(store, routes, kv_dir=root / "kv"),
                        workspace=OfflineToolWorkspace(root), session_dir=root, store_path=store,
                    )
                    self.check_turns(client, runner)
                finally:
                    client.quit()
            finally:
                if proc.poll() is None:
                    proc.terminate()
                proc.wait(timeout=10)

    def check_turns(self, client, runner):
        question = "What is 6 times 7?"
        prompt = self.ref.render_ids([*self.system, {"role": "user", "content": question}],
                                     tools=TOOLS, add_generation_prompt=True)
        saved = runner.save_system_prefix_snapshot()["token_ids"]
        self.assertEqual(saved, prompt[:len(saved)])
        self.assertGreater(len(saved), 1)
        runner.streamer.sync_reset()

        # Intentionally noncanonical tokenization. Decoding and re-encoding
        # historical reasoning would silently change this sequence.
        reasoning = sum((self.tok.encode(c, add_special_tokens=False) for c in "Check"), [])
        self.assertNotEqual(reasoning, self.tok.encode("Check", add_special_tokens=False))
        first = reasoning + self.completion(tool_calls=[{"name": "multiply", "arguments": {"a": 6, "b": 7}}])
        final = self.completion(reasoning_content="Done", content="42 漢𝛼")
        samples = iter(first + final + [1])
        prefill = []
        gen = client.gen_step

        def sample(ids, max_new=1):
            self.assertEqual(max_new, 1)
            self.assertEqual(len(gen(ids, max_new)), 1)
            if len(ids) > 1:
                prefill.append(list(ids))
            return [next(samples)]

        history = list(self.system)
        stdout = io.StringIO()
        with patch.object(client, "gen_step", sample), contextlib.redirect_stdout(stdout):
            turns = runner.run_user_turn(history, question)
            self.assertEqual([ev["action"] for ev in runner.kv_events], ["save_kv", "load_kv"])
            self.assertEqual(turns[0].tool_calls[0].arguments, {"a": 6, "b": 7})
            self.assertEqual(json.loads(history[3]["content"])["result"], 42)
            self.assertEqual(turns[1].content, "42 漢𝛼")
            self.assertIn("[thought] Check", stdout.getvalue())
            self.assertIn("[assistant] 42 漢𝛼", stdout.getvalue())
            self.assertNotIn("[prefill round=", stdout.getvalue())
            self.assertNotIn("<｜", stdout.getvalue())
            self.assertEqual(prefill[0], prompt[len(saved):])
            expected = self.ref.bridge_to_next_turn(prompt, first, [history[3]], tools=TOOLS).token_ids
            self.assertEqual(prefill[1], expected[len(prompt) + len(first) - 1:])
            self.assertEqual(prefill[1][0], 128016)
            self.assertEqual(runner.streamer.forwarded_ids, expected + final[:-1])
            with self.assertRaises(PrefixDivergenceError):
                runner.streamer.compute_unforwarded_suffix(history, tools=[])
            with patch.object(self.adapter, "render_ids", side_effect=AssertionError("history re-rendered")):
                eos, = runner.run_user_turn(history, "Again?")
            self.assertEqual(eos.completion_ids, [1])
            self.assertEqual(prefill[2][0], 128016)
            self.assertEqual(client.stats()["pos"], len(runner.streamer.forwarded_ids))


if __name__ == "__main__":
    def guard(event, args):
        if event == "socket.getaddrinfo" or (event == "socket.connect" and isinstance(args[1], tuple)):
            raise AssertionError("Unexpected network access in offline test")
    sys.addaudithook(guard)
    unittest.main()
