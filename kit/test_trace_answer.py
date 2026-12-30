import json
from pathlib import Path
import tempfile
import unittest

import trace_answer as trace


class TraceTests(unittest.TestCase):
    def test_example(self):
        data = json.loads(trace.EXAMPLE.read_text())
        self.assertEqual(data['input_ids'], [0, 1002, 982, 223, 1349, 438])
        self.assertEqual([s['id'] for s in data['steps']], [223, 23005])
        self.assertEqual(data['steps'][-1]['answer'], ' 391')
        for step in data['steps']:
            self.assertEqual(len(step['experts']), 43)
            for layer in step['experts']:
                self.assertEqual(len(layer), 6)
                self.assertEqual(len(set(layer)), 6)
                self.assertTrue(all(0 <= x < 256 for x in layer))
            self.assertEqual(len(step['shared_42']['channels']), 5)

    def test_one_step_after_prefill(self):
        rows = [f'{i},0,0,0,1,2,3,4,255\n' for i in range(43)]
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / 'routes'
            path.write_text('prefix\n' + ''.join(rows))
            self.assertEqual(trace.read_routes(path, 7), [[0, 1, 2, 3, 4, 255]] * 43)
            for bad in [rows[:-1], rows[::-1], rows + rows, rows[:-1] + [rows[-1].replace('255', '256')],
                        rows[:-1] + [rows[-1].replace('255', '2')]]:
                path.write_text(''.join(bad))
                with self.assertRaises(ValueError):
                    trace.read_routes(path, 0)

    def test_signed_channels(self):
        values = [3, -4] + [0] * 2046
        result = trace.summarize(values)
        self.assertEqual(result['l2'], 5.0)
        self.assertEqual(result['channels'][:2], [[1, -4], [0, 3]])
        for bad in [values[1:], [0] * 2048, [float('nan')] * 2048]:
            with self.assertRaises(ValueError):
                trace.summarize(bad)
