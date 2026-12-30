"""Use Verifiers' single-turn harness with the actual local eight-weight policy.

Only the adapter speaks the Chat Completions protocol. No LLM, hosted endpoint,
model weights or access from other machines. The adapter receives no labels.
"""

import argparse
import asyncio
import json
import time
import tomllib
import uuid
from pathlib import Path

import verifiers.v1 as vf
from aiohttp import web
from pi_expert_cache.demo import prompt_rows
from pi_expert_cache.game import score
from pi_expert_cache.policy import data, decide, fit

MODEL = "local-pi-reinforce"


def environment():
    config = tomllib.loads(Path(__file__).with_name("source.toml").read_text())
    (source,) = config["orchestrator"]["train"]["source"]
    env = source["env"]
    if (
        env["taskset"] != {"id": "pi-expert-cache", "split": "train"}
        or env["agent"]
        != {"harness": {"id": "null"}, "runtime": {"type": "subprocess"}}
        or set(env) != {"taskset", "agent"}
    ):
        raise ValueError("unexpected environment configuration")
    vf.resolve_env_config(env)
    env["taskset"]["split"] = "eval"
    return vf.load_environment(vf.resolve_env_config(env))


class Policy:
    def __init__(self):
        self.weights, _ = fit(data("train"))
        self.decisions: list[tuple[str, str]] = []

    async def complete(self, request):
        try:
            body = await request.json()
            (msg,) = body["messages"]
            if body["model"] != MODEL or msg["role"] != "user":
                raise ValueError("unexpected request")
            prompt = msg["content"]
            if not isinstance(prompt, str):
                raise TypeError("expected plain text")
            pair = decide(self.weights, prompt_rows(prompt))
        except (TypeError, ValueError, KeyError) as err:
            raise web.HTTPBadRequest(text="Expected one cache problem") from err
        self.decisions.append((prompt, pair))
        stream = body.get("stream", False)
        response = {
            "id": uuid.uuid4().hex,
            "created": int(time.time()),
            "object": "chat.completion.chunk" if stream else "chat.completion",
            "model": MODEL,
            "choices": [
                {
                    "index": 0,
                    "delta" if stream else "message": {
                        "role": "assistant",
                        "content": pair,
                    },
                    "finish_reason": "stop",
                }
            ],
        }
        if stream:
            # The policy makes exactly one atomic decision, not token-by-token text.
            return web.Response(
                content_type="text/event-stream",
                text=f"data: {json.dumps(response)}\n\ndata: [DONE]\n\n",
            )
        return web.json_response(response)


async def run(limit):
    env = environment()
    tasks = list(env.taskset)
    if not 1 <= limit <= len(tasks):
        raise ValueError("limit must be between 1 and the size of the evaluation set")
    policy = Policy()
    app = web.Application(client_max_size=16384)
    app.router.add_post("/v1/chat/completions", policy.complete)
    runner = web.AppRunner(app, access_log=None)
    await runner.setup()
    reuses = 0
    first = {}
    try:
        await web.TCPSite(runner, "127.0.0.1", 0).start()
        host, port = runner.addresses[0]
        client = vf.EvalClientConfig(
            base_url=f"http://{host}:{port}/v1", api_key_var=""
        )
        ctx = vf.ModelContext(model=MODEL, client=client)
        async with env.serving():
            for i, task in enumerate(tasks[:limit], 1):
                async with asyncio.timeout(90):
                    episode = await env.run_episode(task, ctx)
                if not episode.ok or len(episode.traces) != 1:
                    raise RuntimeError(
                        f"episode {i}: {episode.errors}, {[t.errors for t in episode.traces]}"
                    )
                trace = episode.traces[0]
                if (
                    not trace.ok
                    or len(policy.decisions) != i
                    or policy.decisions[-1] != (task.data.prompt, trace.last_reply)
                    or trace.reward != score(trace.last_reply, task.data.counts)
                ):
                    raise RuntimeError(
                        f"episode {i}: policy, prompt or reward mismatch"
                    )
                if i == 1:
                    first = {"action": trace.last_reply, "reward": trace.reward}
                reuses += int(trace.reward * 8)
    finally:
        await runner.cleanup()
    return {
        "model": MODEL,
        "split": "eval",
        "episodes": limit,
        "policy_calls": len(policy.decisions),
        "reuses": reuses,
        "first": first,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=4)
    print(json.dumps(asyncio.run(run(parser.parse_args().limit)), indent=2))
