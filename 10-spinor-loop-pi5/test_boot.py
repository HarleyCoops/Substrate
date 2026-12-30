"""Integration gate: build a real trained payload before running this check."""
import sys
import math
from pathlib import Path
import unittest

VARIABLE = '--variable' in sys.argv
if VARIABLE:
    sys.argv.remove('--variable')


class Boot(unittest.TestCase):
    def test_variable(self):
        from bench import directory
        self.assertEqual(directory(True), Path('build/variable'))
        self.assertEqual(directory(False), Path('build'))

    def test_seed42_parity(self):
        from bench import directory, run
        self.assertTrue((directory(VARIABLE)/'linux42').is_file(), 'no native binary')
        self.assertTrue((directory(VARIABLE)/'kernel42.elf').is_file(), 'no bare-metal kernel')
        pair = []
        for target in ('linux', 'kvm'):
            rows = run(target, 42, VARIABLE)
            self.assertEqual(len(rows), 18)
            self.assertTrue(all(math.isfinite(r['bpb']) and r['ticks'] > 0 for r in rows))
            pair.append([(r['arm'], r['loops'], r['bits_hex'], r['correct']) for r in rows])
        self.assertEqual(pair[0], pair[1])


if __name__ == '__main__':
    unittest.main()
