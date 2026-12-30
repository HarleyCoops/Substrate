import unittest

from rollout import run


class Rollout(unittest.IsolatedAsyncioTestCase):
    async def test_verifiers_default_harness_calls_local_policy(self):
        report = await run(limit=1)
        self.assertEqual(report["episodes"], 1)
        self.assertEqual(report["policy_calls"], 1)
        self.assertEqual(report["first"], {"action": "AD", "reward": 0.5})
        self.assertEqual(report["reuses"], 4)
