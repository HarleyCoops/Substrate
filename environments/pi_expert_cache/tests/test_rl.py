import unittest

from pi_expert_cache.game import score
from pi_expert_cache.policy import baseline, data, decide, fit


class PolicyTest(unittest.TestCase):
    def test_learning_and_splits(self):
        train, held = data("train"), data("eval")
        self.assertEqual((len(train), len(held)), (6070, 340))
        self.assertTrue(all(row[0].startswith("wow-") for row in train))
        self.assertFalse(any(row[0].startswith("wow-") for row in held))
        w1, draws = fit(train[:120])
        w2, _ = fit(train[:120])
        self.assertEqual(w1, w2)
        self.assertTrue(any(abs(x) > 0.00001 for x in w1))
        self.assertEqual(len(draws), 120)
        for pair, (_, rows, counts) in zip(draws, train[:120], strict=True):
            self.assertEqual(len(pair), 2)
            self.assertTrue(0 <= score(pair, counts) <= 1)
            self.assertEqual(len(decide(w1, rows)), 2)
        rows = [
            [0, 0, 0, 1],
            [2, 2, 2, 4],
            [3, 3, 3, 2],
            [0, 0, 0, 3],
            [0, 0, 0, 5],
            [0, 0, 0, 6],
        ]
        self.assertEqual(baseline("rank", rows), "AC")
        self.assertEqual(baseline("frequency", rows), "BC")
