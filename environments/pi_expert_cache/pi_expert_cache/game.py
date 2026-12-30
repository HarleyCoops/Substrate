"""Two pins, four forwards. Shared by the Hub task and the native Pi driver."""

from itertools import combinations

BLOCK = 5_439_488
LAYERS = range(33, 43)
LABELS = "ABCDEF"
PAIRS = tuple("".join(p) for p in combinations(LABELS, 2))


def check(window):
    if len(window) != 4 or any(
        len(r) != 6
        or len(set(r)) != 6
        or any(type(e) is not int or not 0 <= e < 256 for e in r)
        for r in window
    ):
        raise ValueError("need four ordered top-six selections at one layer")


def candidates(history):
    check(history)
    keys = tuple(sorted(history[-1]))
    return keys, tuple(
        tuple(r.index(k) + 1 if k in r else 0 for r in history) for k in keys
    )


def outcomes(keys, future):
    check(future)
    return tuple(sum(k in r for r in future) for k in keys)


def action(reply):
    if isinstance(reply, str):
        pair = reply.strip()
        if len(pair) == 2 and pair[0] != pair[1] and all(c in LABELS for c in pair):
            return "".join(sorted(pair))
    return ""


def score(reply, counts):
    return sum(counts[LABELS.index(c)] for c in action(reply)) / 8


def oracle(counts):
    return max(PAIRS, key=lambda a: score(a, counts))


def pin_plan(positions, policy):
    pins: list[tuple[int, int]] = []
    for layer in LAYERS:
        keys, rows = candidates([pos[layer] for pos in positions[-4:]])
        pair = action(policy(rows))
        if not pair:
            raise ValueError("bad cache action")
        pins.extend((layer, keys[LABELS.index(c)]) for c in pair)
    return pins
