"""One choice per layer; the prompt omits the actual four-position suffix."""

from typing import Literal

import verifiers.v1 as vf

from .game import LABELS, action, oracle, score
from .policy import data


class CacheData(vf.TaskData):
    rows: tuple[tuple[int, ...], ...]
    counts: tuple[int, ...]


class CacheTask(vf.Task[CacheData]):
    def pair(self, trace):
        if (
            trace.errors
            or trace.is_truncated
            or trace.is_dropped
            or trace.is_timeout
            # v1.0 API in verifiers 0.5.2: stop() sets is_completed before
            # live scoring. The framework sets ok only after scoring.
            or (
                trace.is_completed
                and not trace.ok
                and trace.stop_condition != "agent_completed"
            )
        ):
            return ""
        return action(trace.last_reply)

    @vf.reward
    async def reuse(self, trace: vf.Trace) -> float:
        return score(self.pair(trace), self.data.counts)

    @vf.metric
    async def valid_pair(self, trace: vf.Trace) -> float:
        return float(bool(self.pair(trace)))

    @vf.metric
    async def best_possible(self, trace: vf.Trace) -> float:
        return score(oracle(self.data.counts), self.data.counts)

    async def validate(self, runtime: vf.Runtime, trace: vf.Trace) -> bool:
        # Max reward can be zero when no candidate returns. Check against
        # the two largest actual counts independently of action enumeration.
        trace.root_reply = oracle(self.data.counts)
        await self.score(trace)
        return (
            bool(self.pair(trace))
            and trace.reward == sum(sorted(self.data.counts)[-2:]) / 8
        )


HEADER = (
    "Choose two resident experts to keep for the next four token positions. "
    "Maximize total reuses. Ranks oldest to current, 1 strongest, 6 weakest, 0 absent. "
    "Answer with exactly two different uppercase letters A-F and nothing else."
)


def make_task(key, rows, counts, config):
    lines = [
        label + ": " + " ".join(map(str, row))
        for label, row in zip(LABELS, rows, strict=True)
    ]
    prompt = "\n".join([HEADER, *lines])
    return CacheTask(CacheData(id=key, prompt=prompt, rows=rows, counts=counts), config)


class CacheConfig(vf.TasksetConfig):
    split: Literal["train", "eval"] = "train"


class CacheTaskset(vf.Taskset[CacheTask, CacheConfig]):
    def load(self):
        for key, rows, counts in data(self.config.split):
            yield make_task(key, rows, counts, self.config.task)
