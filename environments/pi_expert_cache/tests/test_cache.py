import unittest

from pi_expert_cache.game import BLOCK, candidates, oracle, outcomes, pin_plan, score


class GameTest(unittest.TestCase):
    def setUp(self):
        self.history = [
            (9, 8, 7, 6, 5, 4),
            (8, 7, 6, 5, 4, 3),
            (7, 6, 5, 4, 3, 2),
            (6, 5, 4, 3, 2, 1),
        ]
        self.future = [(6, 4, 2, 12, 10, 11)] * 3 + [(6, 1, 2, 12, 10, 11)]

    def test_candidate_and_future_separation(self):
        keys, rows = candidates(self.history)
        self.assertEqual(keys, (1, 2, 3, 4, 5, 6))
        self.assertEqual(rows[0], (0, 0, 0, 6))
        self.assertEqual(rows[-1], (4, 3, 2, 1))
        counts = outcomes(keys, self.future)
        self.assertEqual(counts, (1, 4, 0, 3, 0, 4))
        self.assertEqual(oracle(counts), "BF")
        self.assertEqual(score(" FB\n", counts), 1.0)
        self.assertEqual(score("AB", counts), 5 / 8)
        for action in ["BB", "BF BF", "A B", "fb", "AG", "", None, "Answer: BF", "BF."]:
            self.assertEqual(score(action, counts), 0)
        for bad in [
            self.history[:-1],
            self.history[:3] + [(1, 1, 2, 3, 4, 5)],
            self.history[:3] + [(1, 2, 3, 4, 5, 256)],
        ]:
            with self.assertRaises(ValueError):
                candidates(bad)

    def test_resident_budget_and_layer_identity(self):
        positions = [[ids] * 43 for ids in self.history]
        pins = pin_plan(positions, lambda rows: "BF")
        self.assertEqual(pins, [(l, e) for l in range(33, 43) for e in (2, 6)])
        self.assertLessEqual(len(pins), (512 << 20) // BLOCK // 2)
        with self.assertRaises(ValueError):
            pin_plan(positions, lambda rows: "AA")
