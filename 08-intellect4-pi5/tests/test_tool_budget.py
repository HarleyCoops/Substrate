"""Run from 08-intellect4-pi5 with python3 -m unittest discover -s tests -p test_tool_budget.py."""
import inspect
import json
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from agent.prime_pi5 import PrimePi5AgentRunner, ParsedAssistantTurn, ToolCallSpec


def request(*ids):
    return ParsedAssistantTurn("", "", [ToolCallSpec(i, "web_search", {}) for i in ids],
                               stop_reason="tool_call")


def answer(text="Done"):
    return ParsedAssistantTurn(text, "", stop_reason="stop")


class ToolBudgetTest(unittest.TestCase):
    def setUp(self):
        r = self.runner = PrimePi5AgentRunner.__new__(PrimePi5AgentRunner)
        r.enable_tools = r.quiet = True
        r.max_tool_rounds = inspect.signature(PrimePi5AgentRunner).parameters["max_tool_rounds"].default
        r.max_new_tokens = 128
        r.disk_dev = None
        r.harness = Mock()
        r.harness.post_phase_tail.return_value = SimpleNamespace(
            positions_delta=1, updates_delta=0, top_layer_experts=[])
        r.harness.on_idle_or_tool_window.return_value = {}
        r.client = Mock()
        r.client.stats.return_value = {"bytes_read": 0}
        r.streamer = Mock()
        r.workspace = Mock()
        r.tools = r.workspace.tool_schemas = [{"name": "web_search", "parameters": {"type": "object"}}]
        r.workspace.execute.return_value = {"ok": True}
        r.maybe_restore_prefix = r.write_summary = Mock()
        self.messages, self.phases = [], []
        r._append_phase = self.phases.append

    def run_turn(self, *turns):
        metrics = SimpleNamespace(stats_after={}, stats_before={}, prefill_tokens=1,
                                  generated_tokens=1, prefill_seconds=0, decode_seconds=0)
        self.runner.streamer.stream_turn.side_effect = [(t, metrics) for t in turns]
        return self.runner.run_user_turn(self.messages, "6EQUJ5 Wow!")

    def test_default_runs_all_six_then_answers(self):
        self.assertEqual(self.runner.max_tool_rounds, 6)
        out = self.run_turn(*(request(str(i)) for i in range(6)), answer())
        self.assertEqual(self.runner.workspace.execute.call_count, 6)
        self.assertEqual(out[-1].content, "Done")

    def test_wow_limit_and_recovery(self):
        self.runner.max_tool_rounds = 2
        out = self.run_turn(request("1"), request("2"), request("3", "4"), answer())
        self.assertEqual(self.runner.workspace.execute.call_count, 2)
        self.assertEqual(out[-1].content, "Done")
        denied = self.messages[-3:-1]
        self.assertEqual([m["tool_call_id"] for m in denied], ["3", "4"])
        self.assertTrue(all(not json.loads(m["content"])["ok"] for m in denied))
        self.assertEqual(self.phases[-2]["phase"], "tool_round_limit")
        schemas = [c.kwargs["tools"] for c in self.runner.streamer.stream_turn.call_args_list]
        self.assertTrue(all(x is self.runner.workspace.tool_schemas for x in schemas))

    def test_no_silent_repeated_request(self):
        self.runner.max_tool_rounds = 0
        with self.assertRaisesRegex(RuntimeError, "no tool rounds"):
            self.run_turn(request("1"), request("2"))
        self.runner.workspace.execute.assert_not_called()
        self.assertEqual(self.phases[-1]["phase"], "tool_round_limit_failed")

    def test_empty_recovery_is_not_success(self):
        self.runner.max_tool_rounds = 0
        with self.assertRaisesRegex(RuntimeError, "No visible answer"):
            self.run_turn(request("1"), answer(""))

    def test_direct_answer(self):
        self.assertEqual(len(self.run_turn(answer())), 1)
        self.runner.workspace.execute.assert_not_called()
