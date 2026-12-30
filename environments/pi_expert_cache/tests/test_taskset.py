import unittest

import verifiers.v1 as vf
from pi_expert_cache import CacheTaskset
from pi_expert_cache.taskset import CacheConfig, make_task


class Environment(unittest.IsolatedAsyncioTestCase):
    async def test_model_view_and_grading(self):
        a = next(iter(CacheTaskset(CacheConfig(split="eval"))))
        b = make_task(a.data.id, a.data.rows, (0, 0, 0, 0, 0, 0), a.config)
        self.assertEqual(a.data.prompt, b.data.prompt)
        self.assertNotIn("multiply-", a.data.prompt)
        self.assertNotIn("counts", a.data.prompt)
        task = make_task("demo", a.data.rows, (0, 0, 0, 4, 4, 2), a.config)
        for r, drop, trunc, want in [
            ("DE", None, False, 1.0),
            ("DF", None, False, 0.75),
            ("FF", None, False, 0.0),
            ("DE", "excluded", False, 0.0),
            ("DE", None, True, 0.0),
            ("", None, False, 0.0),
        ]:
            t = vf.Trace(
                task=vf.TraceTask(type="test", data=task.data),
                agent=vf.AgentInfo(
                    config=vf.AgentConfig(runtime=vf.SubprocessConfig())
                ),
                root_reply=r,
                dropped=drop,
                is_completed=True,
                ok=True,
                stop_condition="max_output_tokens" if trunc else None,
            )
            self.assertEqual(t.is_truncated, trunc)
            await task.score(t)
            self.assertEqual(t.reward, want)

        for condition, expected in [
            ("agent_completed", 1.0),
            ("agent_error", 0.0),
            ("agent_timeout", 0.0),
        ]:
            live = vf.Trace(task=t.task, agent=t.agent, root_reply="DE")
            live.stop(condition)
            self.assertTrue(live.is_completed)
            self.assertFalse(live.ok)
            await task.score(live)
            self.assertEqual(live.reward, expected)
