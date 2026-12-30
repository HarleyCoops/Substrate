"""Recount from private captures and emit only aggregate, shareable fields."""

import argparse
import hashlib
import json
import math
import struct
from pathlib import Path

from live import (
    BIND,
    ENGINE,
    TEXT,
    assert_pair,
    check_window,
    digest,
    read_serial,
    require,
)
from pi_expert_cache.game import BLOCK, pin_plan
from pi_expert_cache.policy import baseline, data, decide, fit


def review_windows(mode, windows, positions, weights):
    require(len(positions) == 14 and len(windows) == 2, "bad window count")

    def policy(x):
        return decide(weights, x) if mode == "learned" else baseline(mode, x)

    reuses = []
    for i, w in zip((6, 10), windows, strict=True):
        expected = [] if mode == "lru" else pin_plan(positions[:i], policy)
        require([tuple(p) for p in w["pins"]] == expected, "policy mismatch")
        count = sum(e in pos[l] for l, e in expected for pos in positions[i : i + 4])
        require(count == w["hits"], "reuse mismatch")
        reuses.append(count)
    return reuses


def read(path):
    return json.loads(path.read_bytes())


def audit(root, followup=None):
    frozen = read(root / "frozen.json")
    totals = read(root / "complete.json")
    require(set(totals) == {"lru", "learned", "rank"}, "run incomplete")
    require(
        frozen["engine"] == digest(ENGINE) and frozen["manifest"] == BIND,
        "engine or binding mismatch",
    )
    require(
        frozen["protocol"] == digest(Path(__file__).with_name("PROTOCOL.md")),
        "protocol mismatch",
    )
    require(frozen["prompt"] == [0, 112509, 3046, 1850, 3795, 303], "wrong poem")
    weights, _ = fit(data("train"))
    require(
        all(
            math.isclose(a, b, rel_tol=1e-12)
            for a, b in zip(weights, frozen["weights"], strict=True)
        ),
        "policy mismatch",
    )
    folders = {name: root / name for name in ["lru", "learned", "rank"]}
    if followup is not None:
        folders["frequency"] = followup / "frequency"
    reports = {}
    reference = read(root / "lru/private.json")
    for name, folder in folders.items():
        rec = read(folder / "private.json")
        assert_pair(reference, rec)
        require(digest(folder / "routes.csv") == rec["routes"], "changed routes")
        positions = read_serial(folder / "routes.csv", 14)
        require(len(rec["logits"]) == 14, "short logit capture")
        predictions = []
        for i, expected in enumerate(rec["logits"]):
            raw = (folder / f"step{i}.f32").read_bytes()
            require(hashlib.sha256(raw).hexdigest() == expected, "changed logits")
            v = struct.unpack("<129280f", raw)
            require(all(map(math.isfinite, v)), "nonfinite logits")
            predictions.append(v.index(max(v)))
        require(predictions[5:] == rec["generated"], "argmax differs")
        hits = review_windows(name, rec["windows"], positions, weights)
        for w, h in zip(rec["windows"], hits, strict=True):
            check_window(w["before"], w["after"], h)
        final = rec["stats"]
        if name in totals:
            require(final == totals[name], "counter mismatch")
        misses = 14 * 43 * 6 - sum(hits)
        for key, n in [
            ("hits", sum(hits)),
            ("misses", misses),
            ("bytes_read", BLOCK * misses),
            ("prefetches", 0),
            ("kv_bits", 32),
            ("pos", 14),
            ("slots", 98),
            ("patches", 0),
            ("pinned", 0),
            ("io_mode", 3),
            ("prefill_batch", 1),
        ]:
            require(final[key] == n, "wrong " + key)
        reports[name] = {
            "window_hits": hits,
            "logical_bytes_saved": BLOCK * sum(hits),
            "instrumented_seconds": rec["seconds"],
            "stats": final,
            "start": rec["start"],
            "end": rec["end"],
            "post_hoc": name == "frequency",
        }
    return {
        "opening": TEXT,
        "model_manifest": BIND,
        "engine_sha256": frozen["engine"],
        "protocol_sha256": frozen["protocol"],
        "fit_utc": frozen["utc"],
        "same_generated_tokens": len(reference["generated"]),
        "same_routes_positions": 14,
        "same_logit_vectors": 14,
        "logits_per_vector": 129280,
        "block_bytes": BLOCK,
        "arms": reports,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--followup", type=Path)
    args = parser.parse_args()
    print(
        json.dumps(
            audit(args.run, args.followup),
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )
    )
