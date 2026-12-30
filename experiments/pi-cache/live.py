"""Single-tenant native Pi test. No networking, model or persistent engine edits."""

import argparse
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

from build_tasks import ROOT, read_positions
from pi_expert_cache.game import BLOCK, pin_plan
from pi_expert_cache.policy import baseline, data, decide, fit

ENGINE = ROOT / "08-intellect4-pi5/build/intellect4-pi5"
BIND = "fc68abb446c6cf3edac2a352f2413b09587bcc1278331ae37d43b45df6ead56a"
TEXT = "白日依山尽，"


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def now():
    return datetime.now(UTC).isoformat(timespec="seconds")


def read_serial(path, n):
    with path.open() as f:
        positions = read_positions(f)
    require(
        len(positions) == n and all(batch == 1 for batch, _, _ in positions),
        "partial or nonserial trace",
    )
    return [pos[2] for pos in positions]


def check_window(before, after, hits):
    misses = 4 * 43 * 6 - hits
    for key, expected in [
        ("hits", hits),
        ("misses", misses),
        ("bytes_read", misses * BLOCK),
        ("prefetches", 0),
    ]:
        require(after[key] - before[key] == expected, "unexpected " + key)


def assert_pair(a, b):
    for k in ("routes", "generated", "logits"):
        require(a[k] == b[k], "different " + k)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def timed_out(*args):
    raise TimeoutError("native arm exceeded deadline")


def run_arm(mode, policy, prompt, store, root):
    sys.path.insert(0, str(ROOT / "08-intellect4-pi5/agent"))
    from renderer_bridge import EngineSessionClient

    folder = root / mode
    folder.mkdir()
    path = folder / "routes.csv"
    cmd = [
        str(ENGINE),
        "--store",
        str(store),
        "--cache-mib",
        "512",
        "--kv-f32",
        "--io-mode",
        "pread",
        "--max-seq",
        "64",
        "--prefill-batch",
        "1",
        "--routes",
        str(path),
        "--pipe",
    ]
    started = now()
    begin = time.monotonic()
    outputs = []
    logits: list[str] = []
    windows = []
    proc = subprocess.Popen(
        cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
    )
    try:
        signal.alarm(750)
        client = EngineSessionClient(proc=proc)
        print(started, mode, "pid", proc.pid, "trace", path, flush=True)
        st = client.stats()
        require(
            st["pos"] == 0
            and st["slots"] == 98
            and st["patches"] == 0
            and st["kv_bits"] == 32
            and st["prefill_batch"] == 1,
            "wrong engine state",
        )

        def step(t):
            (pred,) = client.gen_step([t])
            f = folder / f"step{len(logits)}.f32"
            client.dump_logits(f)
            require(f.stat().st_size == 129280 * 4, "bad logit length")
            logits.append(digest(f))
            print(now(), mode, "forward", len(logits), flush=True)
            return pred

        for t in prompt:
            first = step(t)
        outputs.append(first)
        for _ in range(2):
            history = read_serial(path, len(logits))
            pins = pin_plan(history, policy) if policy else []
            before = client.stats()
            require(
                before["pinned"] == 0 and client.pin(pins) == len(pins), "pin count"
            )
            require(
                client.stats()["bytes_read"] == before["bytes_read"],
                "pin fetched absent experts",
            )
            for _ in range(4):
                outputs.append(step(outputs[-1]))
            after = client.stats()
            require(client.unpin_all() == 0, "pin release")
            observed = read_serial(path, len(logits))[-4:]
            hits = sum(e in pos[l] for pos in observed for l, e in pins)
            check_window(before, after, hits)
            windows.append(
                {"pins": pins, "hits": hits, "before": before, "after": after}
            )
            print(now(), mode, "window hits", hits, flush=True)
        end = client.stats()
        require(
            end["pos"] == 14
            and end["pinned"] == 0
            and end["prefetches"] == 0
            and end["hits"] == sum(w["hits"] for w in windows),
            "bad final counters",
        )
        client.quit()
        require(proc.wait(timeout=15) == 0, "engine exit")
    finally:
        signal.alarm(0)
        if proc.poll() is None:
            proc.kill()
            proc.wait()
    record = {
        "cmd": cmd,
        "pid": proc.pid,
        "start": started,
        "end": now(),
        "seconds": time.monotonic() - begin,
        "generated": outputs,
        "routes": digest(path),
        "logits": logits,
        "windows": windows,
        "stats": end,
    }
    (folder / "private.json").write_text(json.dumps(record, indent=2) + "\n")
    return record


def main():
    from tokenizers import Tokenizer

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("store", type=Path)
    p.add_argument("tokenizer", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    os.umask(0o077)
    signal.signal(signal.SIGALRM, timed_out)
    require(
        not any(x.isspace() for x in str(args.output.resolve())),
        "use a path without whitespace",
    )
    require(args.store.stat().st_size == 67912630272, "wrong store length")
    with args.store.open("rb") as f:
        header = f.read(4096)
    require(header[:8] == b"SUBI4ST\0" and header[256:288].hex() == BIND, "wrong store")
    require(
        digest(args.tokenizer)
        == "d530214eb867f380ca0f76c1f2064439b4b1bd6e5056cbff1100fb4088b695ac",
        "wrong tokenizer",
    )
    tok = Tokenizer.from_file(str(args.tokenizer))
    prompt = [0] + tok.encode(TEXT, add_special_tokens=False).ids
    require(len(prompt) == 6, "prompt length")
    weights, _ = fit(data("train"))
    root = args.output.resolve()
    root.mkdir(mode=0o700)
    freeze = {
        "utc": now(),
        "weights": weights,
        "engine": digest(ENGINE),
        "manifest": BIND,
        "prompt": prompt,
        "protocol": digest(Path(__file__).with_name("PROTOCOL.md")),
    }
    (root / "frozen.json").write_text(json.dumps(freeze, indent=2) + "\n")
    records = {}
    for mode, policy in [
        ("lru", None),
        ("learned", lambda x: decide(weights, x)),
        ("rank", lambda x: baseline("rank", x)),
    ]:
        # Advisory only: run as the sole inference workload on the device.
        require(
            subprocess.run(["fuser", str(args.store.resolve())], check=False).returncode
            == 1,
            "store busy or unavailable",
        )
        result = run_arm(mode, policy, prompt, args.store, root)
        records[mode] = result
        assert_pair(records["lru"], result)
        print(
            mode,
            "answer",
            repr(tok.decode(result["generated"], skip_special_tokens=False)),
            result["stats"],
            flush=True,
        )
    (root / "complete.json").write_text(
        json.dumps({k: v["stats"] for k, v in records.items()}, indent=2) + "\n"
    )
    print(now(), "PASS: paired routes, IDs, all per-step logits and reward accounting")


if __name__ == "__main__":
    main()
