import unittest

from pi_expert_cache.demo import evaluate, prompt_rows
from pi_expert_cache.taskset import CacheConfig, CacheTaskset


class Demo(unittest.IsolatedAsyncioTestCase):
    async def test_real_prompt_only(self):
        tasks = list(CacheTaskset(CacheConfig(split="eval")))[:10]
        for task in tasks:
            self.assertEqual(prompt_rows(task.data.prompt), task.data.rows)
        report = await evaluate(tasks, [0.0] * 8)
        total = report["all"]
        self.assertEqual(total["decisions"], 10)
        self.assertGreaterEqual(total["best"], total["learned"])
        self.assertEqual(total["learned"], sum(sum(t.data.counts[:2]) for t in tasks))
        self.assertAlmostEqual(
            total["uniform_expected"], sum(sum(t.data.counts) for t in tasks) / 3
        )
        with self.assertRaises(ValueError):
            prompt_rows(tasks[0].data.prompt + "\nAF")
