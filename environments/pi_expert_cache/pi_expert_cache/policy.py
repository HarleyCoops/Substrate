"""Small CPU-only REINFORCE reference; no model endpoint or training service."""

import hashlib
import json
import math
import random
from importlib.resources import files

from .game import LABELS, PAIRS, score

DIGESTS = {
    "train": "51d8a57e34eac8eb43a988868ce7cfe5eebbbb26d7c42f52c900c0f69207f13f",
    "eval": "504088925cbb532ff29ba31d0dd168b75d3279ab0ac0cce5b48723b21abcf97d",
}


def data(split):
    expected = DIGESTS[split]
    raw = files("pi_expert_cache").joinpath(split + ".jsonl").read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError("task data checksum mismatch")
    return [json.loads(line) for line in raw.splitlines()]


def features(ranks):
    # Only the four observed ranks for this anonymous option, oldest first.
    return (
        [(7 - r) / 6 if r else 0.0 for r in ranks]
        + [float(r != 0) for r in ranks[:3]]
        + [float(ranks[-1] == 1)]
    )


def options(rows):
    x = dict(zip(LABELS, map(features, rows), strict=True))
    return [[u + v for u, v in zip(x[p[0]], x[p[1]], strict=True)] for p in PAIRS]


def logits(w, opts):
    return [sum(a * b for a, b in zip(w, x, strict=True)) for x in opts]


def decide(w, rows):
    values = logits(w, options(rows))
    return PAIRS[max(range(len(values)), key=values.__getitem__)]


def baseline(name, rows):
    if name not in ("rank", "frequency"):
        raise ValueError(name)

    def key(i):
        return (rows[i].count(0) if name == "frequency" else 0, rows[i][-1])

    return "".join(LABELS[i] for i in sorted(sorted(range(6), key=key)[:2]))


def fit(train):
    rng = random.Random(43)
    order = list(range(len(train)))
    rng.shuffle(order)
    w = [0.0] * 8
    mean = 0.0
    draws = [""] * len(train)
    for n, idx in enumerate(order, 1):
        _, rows, counts = train[idx]
        opts = options(rows)
        z = logits(w, opts)
        probs = [math.exp(v - max(z)) for v in z]
        norm = sum(probs)
        j = rng.choices(range(len(opts)), weights=probs)[0]
        draws[idx] = PAIRS[j]
        # Only this chosen pair's payoff reaches the optimizer.
        advantage = score(draws[idx], counts) - mean
        for k, column in enumerate(zip(*opts, strict=True)):
            expected = sum(p * x for p, x in zip(probs, column, strict=True)) / norm
            w[k] += 0.08 * advantage * (column[j] - expected)
        mean += advantage / n
    return w, draws
