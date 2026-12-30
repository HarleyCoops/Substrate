import unittest

from build_tasks import read_positions, replay, samples


class SourceTest(unittest.TestCase):
    def test_integrity(self):
        base = [f"{layer},1,0,0,1,2,3,4,5" for layer in range(43)]
        for lines in [
            [],
            base[:-1],
            base[1:] + base[:1],
            [base[0][:-1] + "0"] + base[1:],
            [base[0].replace("1,0,", "2,0,")] + base[1:],
        ]:
            with self.assertRaises(ValueError):
                read_positions(lines)
        stream = read_positions(base * 12)
        self.assertEqual(replay(stream, 98), (0, 12 * 258, 0))
        self.assertEqual(len(list(samples(stream))), 20)
        self.assertEqual(next(samples(stream))[2], (4,) * 6)
