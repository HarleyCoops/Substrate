"""Unit tests for Gate 1 Linux /proc and /sys telemetry parsers in baseline/measure.py."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import measure


class TestMeasureParsers(unittest.TestCase):
    def test_parse_proc_stat_majflt_with_spaces_and_parens_in_comm(self) -> None:
        # Fields after (comm): state(3) ppid(4) pgrp(5) session(6) tty(7) tpgid(8)
        # flags(9) minflt(10) cminflt(11) majflt(12) cmajflt(13) ...
        stat_line = "12345 (llama-server (w)) S 1 12345 12345 0 -1 4194304 900 120 4321 79 10 5 0 0 20 0 4 0 1000 0 0"
        self.assertEqual(measure.parse_proc_stat_majflt(stat_line), 4321 + 79)

    def test_parse_proc_status_bytes(self) -> None:
        text = (
            "Name:\tllama-server\n"
            "VmPeak:\t74000000 kB\n"
            "VmHWM:\t12582912 kB\n"
            "VmRSS:\t11000000 kB\n"
            "VmSwap:\t   16384 kB\n"
        )
        parsed = measure.parse_proc_status_bytes(text)
        self.assertEqual(parsed["vm_hwm_bytes"], 12582912 * 1024)
        self.assertEqual(parsed["vm_rss_bytes"], 11000000 * 1024)
        self.assertEqual(parsed["vm_swap_bytes"], 16384 * 1024)

    def test_parse_meminfo_bytes(self) -> None:
        text = (
            "MemTotal:       16384000 kB\n"
            "MemFree:         1024000 kB\n"
            "MemAvailable:   14000000 kB\n"
            "SwapTotal:       2097152 kB\n"
            "SwapFree:        2000000 kB\n"
        )
        parsed = measure.parse_meminfo_bytes(text)
        self.assertEqual(parsed["mem_total_bytes"], 16384000 * 1024)
        self.assertEqual(parsed["mem_available_bytes"], 14000000 * 1024)
        self.assertEqual(parsed["swap_used_bytes"], (2097152 - 2000000) * 1024)

    def test_parse_diskstats(self) -> None:
        text = (
            " 259       0 nvme0n1 10500 0 8388608 42100 300 0 4096 120 0 35000 42220 0 0 0 0 0 0\n"
            " 259       1 nvme0n1p1 10400 0 8380416 42050 290 0 4096 118 0 34900 42168 0 0 0 0 0 0\n"
        )
        parsed = measure.parse_diskstats(text)
        self.assertEqual(parsed["nvme0n1"]["sectors_read"], 8388608)
        self.assertEqual(parsed["nvme0n1p1"]["reads_completed"], 10400)

    def test_probe_pcie_from_synthetic_sysfs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sys_root = Path(tmp)
            pci_dev = sys_root / "devices" / "platform" / "axi" / "1000110000.pcie" / "pci0000:00" / "0000:01:00.0"
            nvme_part = pci_dev / "nvme" / "nvme0" / "nvme0n1" / "nvme0n1p1"
            nvme_part.mkdir(parents=True)
            (pci_dev / "current_link_speed").write_text("8.0 GT/s PCIe\n", encoding="utf-8")
            (pci_dev / "current_link_width").write_text("1\n", encoding="utf-8")
            (pci_dev / "max_link_speed").write_text("16.0 GT/s PCIe\n", encoding="utf-8")
            (pci_dev / "max_link_width").write_text("4\n", encoding="utf-8")

            info = measure.probe_pcie_from_sysfs(nvme_part, sys_root=sys_root)
            self.assertEqual(info["pcie_link_speed"], "8.0 GT/s PCIe x1")
            self.assertEqual(info["pcie_current_link_width"], "1")
            self.assertEqual(info["pcie_device"], "0000:01:00.0")

    def test_discover_model_shards(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            for idx in range(1, 5):
                (d / f"DeepSeek-V4-Flash-0731-AD-IQ1_M-{idx:05d}-of-00004.gguf").write_bytes(b"GGUF")
            shards = measure.discover_model_shards(d / "DeepSeek-V4-Flash-0731-AD-IQ1_M-00001-of-00004.gguf")
            self.assertEqual(len(shards), 4)


if __name__ == "__main__":
    unittest.main()
