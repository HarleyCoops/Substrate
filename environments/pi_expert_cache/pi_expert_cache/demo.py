"""Offline demo: native Python bandit, using real Verifiers reward hooks, not LLM calls."""

import argparse
import asyncio
import json
from collections import defaultdict

import verifiers.v1 as vf

from .game import LABELS, oracle, score
from .policy import baseline, data, decide, fit
from .taskset import HEADER, CacheConfig, CacheTaskset


def prompt_rows(prompt):
    lines = prompt.splitlines()
    if len(lines) != 7 or lines[0] != HEADER:
        raise ValueError("invalid prompt")
    rows = []
    for label, line in zip(LABELS, lines[1:], strict=True):
        name, values = line.split(": ")
        row = tuple(map(int, values.split()))
        if name != label or len(row) != 4 or not all(0 <= r <= 6 for r in row):
            raise ValueError("invalid ranks")
        rows.append(row)
    return tuple(rows)


async def grade(task, reply):
    trace = vf.Trace(
        task=vf.TraceTask(type="pi-expert-cache", data=task.data),
        agent=vf.AgentInfo(config=vf.AgentConfig(runtime=vf.SubprocessConfig())),
        root_reply=reply,
        is_completed=True,
        ok=True,
    )
    await task.score(trace)
    return trace.reward


async def evaluate(tasks, weights, seen=frozenset()):
    totals: defaultdict[str, dict[str, float]] = defaultdict(
        lambda: dict.fromkeys(
            (
                "decisions",
                "best",
                "learned",
                "rank",
                "frequency",
                "uniform_expected",
                "zero_ceiling",
            ),
            0,
        )
    )
    for task in tasks:
        rows = prompt_rows(task.data.prompt)
        reply = decide(weights, rows)
        reward = await grade(task, reply)
        counts = task.data.counts
        if reward != score(reply, counts):
            raise RuntimeError("reward mismatch")
        groups = ["all", task.data.id.split("-")[0]]
        if rows not in seen:
            groups.append("unseen_observation")
        for name in groups:
            t = totals[name]
            t["decisions"] += 1
            t["best"] += int(8 * score(oracle(counts), counts))
            t["learned"] += int(8 * reward)
            t["uniform_expected"] += sum(counts)
            t["zero_ceiling"] += int(max(counts) == 0)
            for rule in ("rank", "frequency"):
                t[rule] += int(8 * score(baseline(rule, rows), counts))
    for t in totals.values():
        t["uniform_expected"] /= 3
        t["mean_reward"] = t["learned"] / (8 * t["decisions"])
    return dict(totals)


async def run(args):
    train = data("train")
    w, draws = fit(train)
    seen = {tuple(map(tuple, r)) for _, r, _ in train}
    tasks = list(CacheTaskset(CacheConfig(split="eval")))
    if args.play:
        task = tasks[args.case]
        print(task.data.prompt)
        answer = input("Your pair: ")
        reply = decide(w, prompt_rows(task.data.prompt))
        for who, pair in [
            ("You", answer),
            ("REINFORCE", reply),
            ("Best in hindsight", oracle(task.data.counts)),
        ]:
            print(who, repr(pair), "reward", await grade(task, pair))
        print("Observed reuses:", dict(zip(LABELS, task.data.counts, strict=True)))
        return
    report = {
        "seed": 43,
        "train_decisions": len(draws),
        "unique_train_observations": len(seen),
        "weights": w,
        "eval": await evaluate(tasks, w, seen),
    }
    if args.json:
        print(json.dumps(report, indent=2, allow_nan=False))
        return
    print("Pi Expert Cache | REINFORCE on", len(draws), "Wow! trace decisions")
    print("Held-out replay: total reuses, not wall time. Uniform is an expectation.")
    print(
        f"{'Trace':20} {'N':>5} {'Uniform':>8} {'Rank':>6} {'Freq':>6} {'Policy':>7} {'Ceiling':>7}"
    )
    for name, t in report["eval"].items():
        print(
            f"{name:20} {t['decisions']:5} {t['uniform_expected']:8.1f} {t['rank']:6} {t['frequency']:6} {t['learned']:7} {t['best']:7}"
        )
    print("Try one: pi-cache-demo --play --case 0")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--play", action="store_true")
    mode.add_argument("--json", action="store_true")
    parser.add_argument("--case", type=int, default=0, help="eval index (0-339)")
    args = parser.parse_args()
    if not 0 <= args.case < 340:
        parser.error("case must be 0-339")
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
