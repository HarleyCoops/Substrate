"""Build anonymous bandit examples solely from four already-public Pi traces."""

import argparse
import csv
import gzip
import hashlib
import json
from collections import OrderedDict
from pathlib import Path

from pi_expert_cache.game import BLOCK, LAYERS, candidates, outcomes

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "08-intellect4-pi5/pi/results"
DEST = ROOT / "environments/pi_expert_cache/pi_expert_cache"
# Source sha256, recorded hits, misses, lookahead loads and logical bytes.
SOURCES = {
    "wow": (
        "ac762472171d867096f16a00c4c16d848c425bdc10985d5d9be0369d490fcb8f",
        414564,
        819708,
        39850,
        4675555426304,
    ),
    "multiply": (
        "e00e294dc8d06939ef030cfca31e34bb637d225caa185a1d5e1a9d3428c58db2",
        25554,
        41010,
        2368,
        235954110464,
    ),
    "earlier": (
        "f668b7b7c754471d7ac1dba81f1cee870cd219a821c5b6af3fb741fa99d0380c",
        553,
        4865,
        0,
        26463109120,
    ),
    "textbook": (
        "a61709c3688eb7e5d2de4caa14f2d627fd3b0e4295b8a4d071b766550b38985f",
        579,
        4839,
        0,
        26321682432,
    ),
}


def read_positions(lines):
    positions: list[tuple[int, int, list[tuple[int, ...]]]] = []
    for i, line in enumerate(csv.reader(lines)):
        layer, batch, offset, *ids = map(int, line)
        if (
            layer != i % 43
            or not 0 <= offset < batch
            or len(ids) != 6
            or len(set(ids)) != 6
            or min(ids) < 0
            or max(ids) >= 256
        ):
            raise ValueError(f"bad route at row {i}")
        if layer == 0:
            if positions and positions[-1][1] + 1 < positions[-1][0]:
                if (batch, offset) != (positions[-1][0], positions[-1][1] + 1):
                    raise ValueError("discontinuous positions")
            elif offset:
                raise ValueError("missing batch prefix")
            positions.append((batch, offset, []))
        if positions[-1][:2] != (batch, offset):
            raise ValueError("inconsistent batch")
        positions[-1][2].append(tuple(ids))
    if (
        not positions
        or len(positions[-1][2]) != 43
        or positions[-1][0] != positions[-1][1] + 1
    ):
        raise ValueError("incomplete capture")
    return positions


def replay(positions, slots, layer_major=False):
    """Reconstruct old serial+hash or later layer-major (one prefill chunk) LRU."""
    cache: OrderedDict[tuple[int, int], None] = OrderedDict()
    tallies = [0, 0, 0]

    def touch(layer, ids, ahead=False):
        for eid in ids:
            key = layer, eid
            if key in cache:
                cache.move_to_end(key)
                if not ahead:
                    tallies[0] += 1
            else:
                if len(cache) == slots:
                    cache.popitem(last=False)
                cache[key] = None
                tallies[1 + ahead] += 1

    for i, (b, o, rows) in enumerate(positions):
        if layer_major and b > 1:
            if o == 0:
                for layer in range(43):
                    for step in positions[i : i + b]:
                        touch(layer, step[2][layer])
        else:
            for layer, ids in enumerate(rows):
                touch(layer, ids)
                if layer < 3 and o + 1 < b:
                    touch(layer, positions[i + 1][2][layer], True)
    return tuple(tallies)


def samples(positions):
    i = 4
    while i + 4 <= len(positions):
        if not all(b == 1 for b, _, _ in positions[i : i + 4]):
            i += 1
            continue
        for layer in LAYERS:
            keys, rows = candidates([r[layer] for _, _, r in positions[i - 4 : i]])
            counts = outcomes(keys, [r[layer] for _, _, r in positions[i : i + 4]])
            yield f"{i}-{layer}", rows, counts
        i += 4


def build(name, path):
    digest, *expected = SOURCES[name]
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError("unexpected source digest " + name)
    with gzip.open(path, "rt") if name == "wow" else path.open() as f:
        positions = read_positions(f)
    poem = name in ("earlier", "textbook")
    hits, misses, extra = replay(positions, 98 if poem else 394, poem)
    actual = [hits, misses, extra, (misses + extra) * BLOCK]
    if actual != expected:
        raise ValueError((name, actual, expected))
    rows = list(samples(positions))
    print(name, len(positions), actual, "tasks", len(rows))
    return [(name + "-" + key, x, y) for key, x, y in rows]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("wow_gz", type=Path)
    args = p.parse_args()
    train = build("wow", args.wow_gz)
    held = build("multiply", RESULTS / "2026-12-20-multiply/routes.csv")
    for name in ("earlier", "textbook"):
        held += build(name, RESULTS / "2026-12-23-jingyesi" / name / "routes.csv")
    for split, data in [("train", train), ("eval", held)]:
        text = "".join(json.dumps(r, separators=(",", ":")) + "\n" for r in data)
        (DEST / (split + ".jsonl")).write_text(text)
        print(split, len(data), hashlib.sha256(text.encode()).hexdigest())
