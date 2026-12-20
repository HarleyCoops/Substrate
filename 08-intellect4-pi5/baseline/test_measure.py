"""Unit tests for the /proc parsers in measure.py. Standard library only."""
import tempfile
import unittest
from pathlib import Path

import measure


class Parsers(unittest.TestCase):
    def test_stat_with_spaces_in_name(self):
        text = ('4242 (llama server) S 1 4242 4242 0 -1 4194304 1234 0 56 0 700 80 0 0 20 0 5 0 '
                '100 1000000 2000 18446744073709551615')
        self.assertEqual(measure.parse_stat(text), dict(minflt=1234, majflt=56, utime=700, stime=80))

    def test_status(self):
        text = 'Name:\tx\nVmHWM:\t  900 kB\nVmRSS:\t  800 kB\nVmSwap:\t   12 kB\nThreads:\t5\n'
        self.assertEqual(measure.parse_status(text), dict(VmHWM=900, VmRSS=800, VmSwap=12))

    def test_diskstats(self):
        text = (' 259       0 nvme0n1 100 0 2048 30 5 0 80 2 0 40 32\n'
                ' 259       1 nvme0n1p1 90 0 1024 20 5 0 80 2 0 30 22\n')
        self.assertEqual(measure.parse_diskstats(text, 'nvme0n1'), dict(reads=100, bytes_read=2048*512))
        self.assertEqual(measure.parse_diskstats(text, 'nvme0n1p1')['bytes_read'], 1024*512)
        with self.assertRaises(KeyError):
            measure.parse_diskstats(text, 'sda')

    def test_vmstat_and_meminfo(self):
        self.assertEqual(measure.parse_vmstat('pswpin 3\npswpout 4\npgmajfault 9\nother 1\n'),
                         dict(pswpin=3, pswpout=4, pgmajfault=9, pgpgin=0))
        self.assertEqual(measure.meminfo('MemTotal:  16000 kB\nSwapFree:  5 kB\n'),
                         dict(MemTotal=16000, SwapFree=5))

    def test_shards(self):
        with tempfile.TemporaryDirectory() as tmp:
            names = [f'm-UD-IQ1_S-0000{i}-of-00003.gguf' for i in (1, 2, 3)] + ['other.gguf']
            for name in names:
                (Path(tmp)/name).write_bytes(b'x')
            found = measure.shards(Path(tmp)/names[0])
            self.assertEqual([f.name for f in found], names[:3])
            self.assertEqual(measure.shards(Path(tmp)/'other.gguf'), [Path(tmp)/'other.gguf'])

    def test_delta(self):
        a = dict(t=1.0, majflt=5, bytes_read=100, VmRSS=7)
        b = dict(t=3.5, majflt=9, bytes_read=400, VmRSS=8)
        self.assertEqual(measure.delta(a, b), dict(t=2.5, majflt=4, bytes_read=300))


if __name__ == '__main__':
    unittest.main()
