"""Gate 1 Raspberry Pi 5 baseline measurement harness for DeepSeek-V4-Flash / INTELLECT-4 GGUF.

Runs a fixed prompt with greedy sampling on the pinned CPU-only llama.cpp build using
demand-paged mmap with no full-file prefetch (I4_NO_PREFETCH=1), recording a single JSON
artifact with token IDs, prompt and generation seconds/token, major page faults,
NVMe bytes read (/proc/diskstats), peak RSS, swap use, and PCIe link speed.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import secrets
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any

PINNED_LLAMA_REV = "165d8a2fefaffe02335ca2c98a225c6b1158b04a"
DEFAULT_PROMPT = (
    "Explain in two sentences why demand-paged expert storage matters when running "
    "a sparse mixture-of-experts language model on a 16 GB Raspberry Pi 5."
)
SECTOR_BYTES = 512
SHARD_RE = re.compile(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$")


def parse_proc_stat_majflt(stat_line: str) -> int:
    """Parse majflt + cmajflt from /proc/<pid>/stat safely past arbitrary (comm) strings."""
    rparen = stat_line.rfind(")")
    if rparen < 0:
        raise ValueError(f"Malformed /proc/<pid>/stat line: {stat_line!r}")
    rest = stat_line[rparen + 2 :].split()
    # Field 3 is state (rest[0]); field 12 is majflt (rest[9]); field 13 is cmajflt (rest[10]).
    if len(rest) < 11:
        raise ValueError(f"Short /proc/<pid>/stat line: {stat_line!r}")
    return int(rest[9]) + int(rest[10])


def parse_proc_status_bytes(status_text: str) -> dict[str, int]:
    """Extract VmHWM, VmRSS, and VmSwap in bytes from /proc/<pid>/status."""
    out = {"vm_hwm_bytes": 0, "vm_rss_bytes": 0, "vm_swap_bytes": 0}
    mapping = {
        "VmHWM:": "vm_hwm_bytes",
        "VmRSS:": "vm_rss_bytes",
        "VmSwap:": "vm_swap_bytes",
    }
    for line in status_text.splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[0] in mapping:
            out[mapping[parts[0]]] = int(parts[1]) * 1024
    return out


def parse_meminfo_bytes(meminfo_text: str) -> dict[str, int]:
    """Parse MemTotal, MemAvailable, SwapTotal, SwapFree, and swap_used_bytes from /proc/meminfo."""
    kv: dict[str, int] = {}
    for line in meminfo_text.splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[0].endswith(":"):
            kv[parts[0][:-1]] = int(parts[1]) * 1024
    swap_total = kv.get("SwapTotal", 0)
    swap_free = kv.get("SwapFree", 0)
    return {
        "mem_total_bytes": kv.get("MemTotal", 0),
        "mem_available_bytes": kv.get("MemAvailable", 0),
        "swap_total_bytes": swap_total,
        "swap_free_bytes": swap_free,
        "swap_used_bytes": max(0, swap_total - swap_free),
    }


def parse_diskstats(diskstats_text: str) -> dict[str, dict[str, int]]:
    """Parse /proc/diskstats into {dev_name: {major, minor, reads_completed, sectors_read, read_ms}}."""
    result: dict[str, dict[str, int]] = {}
    for line in diskstats_text.splitlines():
        parts = line.split()
        if len(parts) < 7:
            continue
        major, minor, name = int(parts[0]), int(parts[1]), parts[2]
        reads_completed = int(parts[3])
        sectors_read = int(parts[5])
        read_ms = int(parts[6])
        result[name] = {
            "major": major,
            "minor": minor,
            "reads_completed": reads_completed,
            "sectors_read": sectors_read,
            "read_ms": read_ms,
        }
    return result


def discover_model_shards(model_path: Path) -> list[Path]:
    """Return all GGUF shard paths if model_path is a split shard, else [model_path]."""
    m = SHARD_RE.match(model_path.name)
    if not m:
        return [model_path]
    prefix, _, total_str = m.groups()
    total = int(total_str)
    shards = [model_path.parent / f"{prefix}-{idx:05d}-of-{total:05d}.gguf" for idx in range(1, total + 1)]
    if all(p.is_file() for p in shards):
        return shards
    return [model_path]


def resolve_block_device_and_pcie(
    model_path: Path,
    sys_root: Path = Path("/sys"),
    diskstats_text: str | None = None,
) -> dict[str, Any]:
    """Resolve backing block device for model_path and walk sysfs ancestors for PCIe link speed."""
    st = os.stat(model_path)
    dev_major = os.major(st.st_dev)
    dev_minor = os.minor(st.st_dev)

    if diskstats_text is None:
        diskstats_path = Path("/proc/diskstats")
        diskstats_text = diskstats_path.read_text(encoding="utf-8") if diskstats_path.is_file() else ""
    disk_map = parse_diskstats(diskstats_text)

    sys_block_link = sys_root / "dev" / "block" / f"{dev_major}:{dev_minor}"
    block_name: str | None = None
    whole_disk_name: str | None = None
    sysfs_realpath: Path | None = None

    if sys_block_link.exists():
        sysfs_realpath = Path(os.path.realpath(sys_block_link))
        block_name = sysfs_realpath.name
        parent = sysfs_realpath.parent
        if (sysfs_realpath / "partition").exists() and (parent / "dev").exists():
            whole_disk_name = parent.name
        else:
            whole_disk_name = block_name
    else:
        for name, entry in disk_map.items():
            if entry["major"] == dev_major and entry["minor"] == dev_minor:
                block_name = name
                whole_disk_name = name
                candidate = sys_root / "class" / "block" / name
                if candidate.exists():
                    sysfs_realpath = Path(os.path.realpath(candidate))
                break

    diskstats_device = None
    if whole_disk_name and whole_disk_name in disk_map:
        diskstats_device = whole_disk_name
    elif block_name and block_name in disk_map:
        diskstats_device = block_name
    else:
        # Fallback when model is on an overlay/bind mount above a single NVMe device.
        nvme_candidates = sorted(
            name for name in disk_map if re.match(r"^nvme\d+n\d+$", name)
        )
        if len(nvme_candidates) == 1:
            diskstats_device = nvme_candidates[0]
            candidate = sys_root / "class" / "block" / diskstats_device
            if sysfs_realpath is None and candidate.exists():
                sysfs_realpath = Path(os.path.realpath(candidate))

    pcie_info = probe_pcie_from_sysfs(sysfs_realpath, sys_root=sys_root)

    return {
        "st_dev_major": dev_major,
        "st_dev_minor": dev_minor,
        "partition_device": block_name,
        "whole_disk_device": whole_disk_name,
        "diskstats_device": diskstats_device,
        **pcie_info,
    }


def probe_pcie_from_sysfs(start_path: Path | None, sys_root: Path = Path("/sys")) -> dict[str, Any]:
    """Walk sysfs ancestors from start_path (or /sys/bus/pci/devices fallback) for PCIe link attributes."""
    cur_speed = None
    cur_width = None
    max_speed = None
    max_width = None
    pci_bdf = None

    def read_attr(d: Path, name: str) -> str | None:
        p = d / name
        if p.is_file():
            try:
                val = p.read_text(encoding="utf-8", errors="replace").strip()
                if val and "Unknown" not in val:
                    return val
            except OSError:
                return None
        return None

    if start_path is not None:
        cur = start_path
        for _ in range(16):
            sp = read_attr(cur, "current_link_speed")
            wd = read_attr(cur, "current_link_width")
            if sp is not None:
                cur_speed = sp
                cur_width = wd
                max_speed = read_attr(cur, "max_link_speed")
                max_width = read_attr(cur, "max_link_width")
                pci_bdf = cur.name
                break
            if cur.parent == cur:
                break
            cur = cur.parent

    if cur_speed is None:
        pci_dir = sys_root / "bus" / "pci" / "devices"
        if pci_dir.is_dir():
            for dev in sorted(pci_dir.iterdir()):
                # Prefer NVMe class 0x010802 if present.
                cls = read_attr(dev, "class")
                sp = read_attr(dev, "current_link_speed")
                if sp is not None and (cls == "0x010802" or cur_speed is None):
                    cur_speed = sp
                    cur_width = read_attr(dev, "current_link_width")
                    max_speed = read_attr(dev, "max_link_speed")
                    max_width = read_attr(dev, "max_link_width")
                    pci_bdf = dev.name
                    if cls == "0x010802":
                        break

    if cur_speed is not None and cur_width is not None:
        formatted = f"{cur_speed} x{cur_width}"
    elif cur_speed is not None:
        formatted = cur_speed
    else:
        formatted = "unavailable"

    return {
        "pcie_link_speed": formatted,
        "pcie_current_link_speed": cur_speed,
        "pcie_current_link_width": cur_width,
        "pcie_max_link_speed": max_speed,
        "pcie_max_link_width": max_width,
        "pcie_device": pci_bdf,
    }


class ProcessTelemetrySampler:
    """Polls /proc/<pid>/{stat,status} and /proc/meminfo at 50 ms intervals while child runs."""

    def __init__(self, pid: int, interval_s: float = 0.05) -> None:
        self.pid = pid
        self.interval_s = interval_s
        self.peak_rss_bytes = 0
        self.peak_proc_swap_bytes = 0
        self.peak_sys_swap_bytes = 0
        self.polled_majflt = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def start(self) -> None:
        self.sample_once()
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2.0)

    def sample_once(self) -> None:
        stat_path = Path(f"/proc/{self.pid}/stat")
        status_path = Path(f"/proc/{self.pid}/status")
        meminfo_path = Path("/proc/meminfo")
        try:
            if stat_path.is_file():
                maj = parse_proc_stat_majflt(stat_path.read_text(encoding="utf-8"))
                self.polled_majflt = max(self.polled_majflt, maj)
        except (OSError, ValueError):
            pass
        try:
            if status_path.is_file():
                st = parse_proc_status_bytes(status_path.read_text(encoding="utf-8"))
                self.peak_rss_bytes = max(self.peak_rss_bytes, st["vm_hwm_bytes"], st["vm_rss_bytes"])
                self.peak_proc_swap_bytes = max(self.peak_proc_swap_bytes, st["vm_swap_bytes"])
        except (OSError, ValueError):
            pass
        try:
            if meminfo_path.is_file():
                mi = parse_meminfo_bytes(meminfo_path.read_text(encoding="utf-8"))
                self.peak_sys_swap_bytes = max(self.peak_sys_swap_bytes, mi["swap_used_bytes"])
        except (OSError, ValueError):
            pass

    def _loop(self) -> None:
        while not self._stop.wait(self.interval_s):
            self.sample_once()


def wait_child_with_rusage(proc: subprocess.Popen[Any], timeout_s: float = 15.0) -> tuple[int, int, int]:
    """Terminate/wait for proc using os.wait4 when available to capture ru_majflt and ru_maxrss."""
    deadline = time.monotonic() + timeout_s
    if hasattr(os, "wait4"):
        while True:
            try:
                wpid, status, rusage = os.wait4(proc.pid, os.WNOHANG)
                if wpid == proc.pid:
                    rc = os.WEXITSTATUS(status) if os.WIFEXITED(status) else -os.WTERMSIG(status)
                    proc.returncode = rc
                    # On Linux ru_maxrss is in KiB.
                    return rc, int(rusage.ru_majflt), int(rusage.ru_maxrss) * 1024
            except ChildProcessError:
                return proc.returncode or 0, 0, 0
            if time.monotonic() >= deadline:
                proc.kill()
                wpid, status, rusage = os.wait4(proc.pid, 0)
                rc = os.WEXITSTATUS(status) if os.WIFEXITED(status) else -os.WTERMSIG(status)
                proc.returncode = rc
                return rc, int(rusage.ru_majflt), int(rusage.ru_maxrss) * 1024
            time.sleep(0.05)
    try:
        rc = proc.wait(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        proc.kill()
        rc = proc.wait()
    return rc, 0, 0


def read_diskstats_snapshot(device_name: str | None) -> dict[str, int] | None:
    path = Path("/proc/diskstats")
    if not device_name or not path.is_file():
        return None
    parsed = parse_diskstats(path.read_text(encoding="utf-8"))
    return parsed.get(device_name)


def run_server_measurement(args: argparse.Namespace, env: dict[str, str]) -> dict[str, Any]:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]

    api_key = secrets.token_hex(24)
    run_env = dict(env, LLAMA_API_KEY=api_key)

    cmd = [
        str(args.server.resolve()),
        "-m",
        str(args.model.resolve()),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--load-mode",
        "mmap",
        "--no-repack",
        "--no-warmup",
        "--fit",
        "off",
        "-ngl",
        "0",
        "-np",
        "1",
        "-c",
        str(args.ctx_size),
        "-b",
        str(args.batch_size),
        "-ub",
        str(min(args.batch_size, 64)),
        "--no-mmproj",
        "--no-webui",
        "-t",
        str(args.threads),
        "-tb",
        str(args.threads),
    ]

    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def http_call(endpoint: str, payload: dict[str, Any] | None = None, timeout: float = 3600.0) -> dict[str, Any]:
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/{endpoint}",
            data=json.dumps(payload).encode("utf-8") if payload is not None else None,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
        )
        with opener.open(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    log_path = args.output.resolve().with_suffix(".server.log")
    with log_path.open("w", encoding="utf-8") as log_file:
        proc = subprocess.Popen(cmd, stdout=log_file, stderr=log_file, env=run_env)
        sampler = ProcessTelemetrySampler(proc.pid)
        sampler.start()

        def abort_handler(signum: int, _frame: Any) -> None:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
            raise KeyboardInterrupt(f"Aborted on signal {signum}; terminated llama-server pid {proc.pid}")

        old_sigint = signal.signal(signal.SIGINT, abort_handler)
        old_sigterm = signal.signal(signal.SIGTERM, abort_handler)
        try:
            deadline = time.monotonic() + args.startup_timeout
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    raise RuntimeError(f"llama-server exited during startup; see {log_path}")
                try:
                    health = http_call("health", None, timeout=2.0)
                    if health.get("status") == "ok":
                        break
                except OSError:
                    pass
                time.sleep(0.5)
            else:
                raise TimeoutError(f"llama-server startup exceeded {args.startup_timeout}s; see {log_path}")

            tok_res = http_call(
                "tokenize",
                {"content": args.prompt, "add_special": True, "parse_special": True},
                timeout=60.0,
            )
            prompt_token_ids = [int(x) for x in tok_res["tokens"]]

            t_wall_0 = time.monotonic()
            cmpl = http_call(
                "completion",
                {
                    "prompt": prompt_token_ids,
                    "n_predict": args.n_predict,
                    "temperature": 0.0,
                    "top_k": 1,
                    "seed": 0,
                    "cache_prompt": False,
                    "stream": False,
                    "return_tokens": True,
                },
                timeout=args.inference_timeout,
            )
            t_wall_1 = time.monotonic()
            sampler.sample_once()
        finally:
            signal.signal(signal.SIGINT, old_sigint)
            signal.signal(signal.SIGTERM, old_sigterm)
            sampler.stop()
            if proc.poll() is None:
                proc.terminate()
            _, ru_majflt, ru_maxrss_bytes = wait_child_with_rusage(proc)

    generated_token_ids = [int(x) for x in cmpl.get("tokens", [])]
    timings = cmpl.get("timings", {})
    prompt_n = int(timings.get("prompt_n") or cmpl.get("tokens_evaluated") or len(prompt_token_ids))
    predicted_n = int(timings.get("predicted_n") or cmpl.get("tokens_predicted") or len(generated_token_ids))
    prompt_ms = float(timings.get("prompt_ms", 0.0))
    predicted_ms = float(timings.get("predicted_ms", 0.0))

    if "prompt_per_token_ms" in timings and float(timings["prompt_per_token_ms"]) > 0.0:
        prompt_s_per_tok = float(timings["prompt_per_token_ms"]) / 1000.0
    elif prompt_n > 0:
        prompt_s_per_tok = (prompt_ms / 1000.0) / prompt_n
    else:
        prompt_s_per_tok = 0.0

    # In llama-server, the first predicted token comes from the prompt batch logits;
    # predicted_per_token_ms divides predicted_ms by (predicted_n - 1) decode steps.
    if "predicted_per_token_ms" in timings and float(timings["predicted_per_token_ms"]) > 0.0:
        gen_s_per_tok = float(timings["predicted_per_token_ms"]) / 1000.0
    elif predicted_n > 1:
        gen_s_per_tok = (predicted_ms / 1000.0) / (predicted_n - 1)
    elif predicted_n == 1:
        gen_s_per_tok = predicted_ms / 1000.0
    else:
        gen_s_per_tok = 0.0

    return {
        "backend": "llama-server",
        "prompt_token_ids": prompt_token_ids,
        "generated_token_ids": generated_token_ids,
        "generated_text": cmpl.get("content", ""),
        "prompt_tokens_evaluated": prompt_n,
        "generated_tokens_predicted": predicted_n,
        "prompt_ms": prompt_ms,
        "generation_ms": predicted_ms,
        "wall_inference_seconds": t_wall_1 - t_wall_0,
        "prompt_seconds_per_token": prompt_s_per_tok,
        "generation_seconds_per_token": gen_s_per_tok,
        "major_page_faults": max(sampler.polled_majflt, ru_majflt),
        "peak_rss_bytes": max(sampler.peak_rss_bytes, ru_maxrss_bytes),
        "process_peak_swap_bytes": sampler.peak_proc_swap_bytes,
        "system_peak_swap_bytes": sampler.peak_sys_swap_bytes,
        "server_log": str(log_path),
    }


def run_cli_measurement(args: argparse.Namespace, env: dict[str, str]) -> dict[str, Any]:
    cmd = [
        str(args.oracle.resolve()),
        "-m",
        str(args.model.resolve()),
        "--prompt",
        args.prompt,
        "-n",
        str(args.n_predict),
        "-t",
        str(args.threads),
        "-c",
        str(args.ctx_size),
        "-b",
        str(args.batch_size),
        "--mmap",
    ]
    t_wall_0 = time.monotonic()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env)
    sampler = ProcessTelemetrySampler(proc.pid)
    sampler.start()
    stdout_chunks: list[bytes] = []
    stderr_chunks: list[bytes] = []

    def reader(pipe: Any, sink: list[bytes]) -> None:
        data = pipe.read()
        if data:
            sink.append(data)

    t_out = threading.Thread(target=reader, args=(proc.stdout, stdout_chunks), daemon=True)
    t_err = threading.Thread(target=reader, args=(proc.stderr, stderr_chunks), daemon=True)
    t_out.start()
    t_err.start()
    try:
        rc, ru_majflt, ru_maxrss_bytes = wait_child_with_rusage(proc, timeout_s=args.inference_timeout)
    finally:
        sampler.stop()
        t_out.join(timeout=2.0)
        t_err.join(timeout=2.0)
    t_wall_1 = time.monotonic()

    if rc != 0:
        err_text = b"".join(stderr_chunks).decode("utf-8", errors="replace")
        raise RuntimeError(f"i4-oracle exited with {rc}: {err_text}")

    parsed = json.loads(b"".join(stdout_chunks).decode("utf-8"))
    return {
        "backend": "i4-oracle",
        "prompt_token_ids": [int(x) for x in parsed["prompt_token_ids"]],
        "generated_token_ids": [int(x) for x in parsed["generated_token_ids"]],
        "generated_text": "",
        "prompt_tokens_evaluated": len(parsed["prompt_token_ids"]),
        "generated_tokens_predicted": len(parsed["generated_token_ids"]),
        "prompt_ms": float(parsed["prompt_ms"]),
        "generation_ms": float(parsed["generation_ms"]),
        "wall_inference_seconds": t_wall_1 - t_wall_0,
        "prompt_seconds_per_token": float(parsed["prompt_seconds_per_token"]),
        "generation_seconds_per_token": float(parsed["generation_seconds_per_token"]),
        "major_page_faults": max(sampler.polled_majflt, ru_majflt),
        "peak_rss_bytes": max(sampler.peak_rss_bytes, ru_maxrss_bytes),
        "process_peak_swap_bytes": sampler.peak_proc_swap_bytes,
        "system_peak_swap_bytes": sampler.peak_sys_swap_bytes,
    }


def measure(args: argparse.Namespace) -> dict[str, Any]:
    if not args.model.is_file():
        raise FileNotFoundError(f"GGUF model not found: {args.model}")

    shards = discover_model_shards(args.model.resolve())
    total_model_bytes = sum(p.stat().st_size for p in shards)

    mem_before = (
        parse_meminfo_bytes(Path("/proc/meminfo").read_text(encoding="utf-8"))
        if Path("/proc/meminfo").is_file()
        else {"mem_total_bytes": 0, "mem_available_bytes": 0, "swap_total_bytes": 0, "swap_used_bytes": 0}
    )

    storage = resolve_block_device_and_pcie(args.model.resolve())
    disk_dev = storage["diskstats_device"]
    disk_before = read_diskstats_snapshot(disk_dev)

    env = dict(os.environ, I4_NO_PREFETCH="1", MINI_DEMAND_PAGE="1")
    if args.routes:
        routes_path = args.routes.resolve()
        if routes_path.exists():
            routes_path.unlink()
        env["SUBSTRATE_ROUTES"] = str(routes_path)
    else:
        env.pop("SUBSTRATE_ROUTES", None)
        env.pop("I4_ROUTES", None)

    if args.backend == "server":
        if not args.server.is_file():
            raise FileNotFoundError(f"llama-server binary not found: {args.server} (run baseline/build.sh first)")
        core = run_server_measurement(args, env)
    else:
        if not args.oracle.is_file():
            raise FileNotFoundError(f"i4-oracle binary not found: {args.oracle} (run baseline/build.sh first)")
        core = run_cli_measurement(args, env)

    disk_after = read_diskstats_snapshot(disk_dev)
    mem_after = (
        parse_meminfo_bytes(Path("/proc/meminfo").read_text(encoding="utf-8"))
        if Path("/proc/meminfo").is_file()
        else {"mem_total_bytes": 0, "mem_available_bytes": 0, "swap_total_bytes": 0, "swap_used_bytes": 0}
    )

    if disk_before is not None and disk_after is not None:
        sectors_delta = max(0, disk_after["sectors_read"] - disk_before["sectors_read"])
        reads_delta = max(0, disk_after["reads_completed"] - disk_before["reads_completed"])
        read_ms_delta = max(0, disk_after["read_ms"] - disk_before["read_ms"])
        nvme_bytes_read: int | None = sectors_delta * SECTOR_BYTES
    else:
        sectors_delta = 0
        reads_delta = 0
        read_ms_delta = 0
        nvme_bytes_read = None

    system_swap_delta = max(0, core["system_peak_swap_bytes"] - mem_before["swap_used_bytes"])
    swap_used_bytes = max(
        core["process_peak_swap_bytes"],
        core["system_peak_swap_bytes"],
        mem_after["swap_used_bytes"],
    )

    prompt_ids = core["prompt_token_ids"]
    gen_ids = core["generated_token_ids"]

    record: dict[str, Any] = {
        "schema": "substrate.pi5.v2.gate1.baseline.v1",
        "measurement_status": "measured",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "host": {
            "hostname": platform.node(),
            "machine": platform.machine(),
            "kernel": platform.release(),
            "cpu_count": os.cpu_count(),
            "mem_total_bytes": mem_before["mem_total_bytes"],
            "mem_available_before_bytes": mem_before["mem_available_bytes"],
            "swap_total_bytes": mem_before["swap_total_bytes"],
        },
        "reference": {
            "llama_cpp_commit": PINNED_LLAMA_REV,
            "backend": core["backend"],
            "mmap": True,
            "full_file_prefetch": False,
            "sampling": "greedy",
            "threads": args.threads,
            "ctx_size": args.ctx_size,
            "batch_size": args.batch_size,
        },
        "model": {
            "entry_file": args.model.name,
            "shard_count": len(shards),
            "shard_files": [p.name for p in shards],
            "total_bytes": total_model_bytes,
        },
        "prompt": args.prompt,
        "prompt_token_ids": prompt_ids,
        "generated_token_ids": gen_ids,
        "token_ids": prompt_ids + gen_ids,
        "generated_text": core["generated_text"],
        "prompt_seconds_per_token": core["prompt_seconds_per_token"],
        "generation_seconds_per_token": core["generation_seconds_per_token"],
        "major_page_faults": core["major_page_faults"],
        "nvme_bytes_read": nvme_bytes_read,
        "peak_rss_bytes": core["peak_rss_bytes"],
        "swap_used_bytes": swap_used_bytes,
        "pcie_link_speed": storage["pcie_link_speed"],
        "details": {
            "prompt_ms": core["prompt_ms"],
            "generation_ms": core["generation_ms"],
            "wall_inference_seconds": core["wall_inference_seconds"],
            "prompt_tokens_evaluated": core["prompt_tokens_evaluated"],
            "generated_tokens_predicted": core["generated_tokens_predicted"],
            "diskstats_device": disk_dev,
            "nvme_sectors_read": sectors_delta,
            "nvme_read_ios": reads_delta,
            "nvme_read_ms": read_ms_delta,
            "process_peak_swap_bytes": core["process_peak_swap_bytes"],
            "system_swap_before_bytes": mem_before["swap_used_bytes"],
            "system_swap_peak_bytes": core["system_peak_swap_bytes"],
            "system_swap_after_bytes": mem_after["swap_used_bytes"],
            "system_swap_increase_bytes": system_swap_delta,
            "storage": storage,
        },
    }
    return record


def build_arg_parser() -> argparse.ArgumentParser:
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Gate 1 Raspberry Pi 5 demand-paged llama.cpp baseline measurement.")
    parser.add_argument("--model", type=Path, required=True, help="Path to GGUF file (or shard 00001-of-NNNNN.gguf)")
    parser.add_argument("--output", type=Path, default=Path("baseline.json"), help="Output JSON report path")
    parser.add_argument("--backend", choices=["server", "cli"], default="server", help="Reference binary driver")
    parser.add_argument("--server", type=Path, default=here / "build" / "llama-server", help="Path to llama-server")
    parser.add_argument("--oracle", type=Path, default=here / "build" / "i4-oracle", help="Path to i4-oracle")
    parser.add_argument("--prompt", type=str, default=DEFAULT_PROMPT, help="Fixed prompt text")
    parser.add_argument("--n-predict", type=int, default=8, help="Number of greedy tokens to generate (>=2 recommended)")
    parser.add_argument("--threads", type=int, default=4, help="CPU worker threads (1..4 on Pi 5)")
    parser.add_argument("--ctx-size", type=int, default=512, help="Context size")
    parser.add_argument("--batch-size", type=int, default=64, help="Logical batch size")
    parser.add_argument("--startup-timeout", type=float, default=600.0, help="Server startup timeout in seconds")
    parser.add_argument("--inference-timeout", type=float, default=7200.0, help="Inference timeout in seconds")
    parser.add_argument("--routes", type=Path, default=None, help="Optional path to record MoE route trace CSV")
    return parser


def main() -> int:
    parser = build_arg_parser()
    args = parser.parse_args()
    record = measure(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote Gate 1 baseline JSON: {args.output.resolve()}", flush=True)
    print(
        json.dumps(
            {
                "prompt_tokens": len(record["prompt_token_ids"]),
                "generated_token_ids": record["generated_token_ids"],
                "prompt_seconds_per_token": round(record["prompt_seconds_per_token"], 4),
                "generation_seconds_per_token": round(record["generation_seconds_per_token"], 4),
                "major_page_faults": record["major_page_faults"],
                "nvme_bytes_read": record["nvme_bytes_read"],
                "peak_rss_bytes": record["peak_rss_bytes"],
                "swap_used_bytes": record["swap_used_bytes"],
                "pcie_link_speed": record["pcie_link_speed"],
            },
            indent=2,
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
