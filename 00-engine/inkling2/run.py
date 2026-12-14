"""Run stock and assembly-backed llama-server sequentially on the same GGUF."""
import argparse
from functools import partial
import socket
import json
from pathlib import Path
import subprocess
import time
from urllib.request import Request, urlopen
from urllib.error import HTTPError

def call(path, *, port=18086, timeout=900, **data):
    req = Request(f"http://127.0.0.1:{port}/" + path,
                  data=json.dumps(data).encode() if data else None,
                  headers={"Content-Type":"application/json"})
    try:
        with urlopen(req, timeout=timeout) as response:
            return json.load(response)
    except HTTPError as e:
        raise RuntimeError(e.read().decode()) from e

def probe(binary, model, prompts, steps, benchmark=False, *, context=4096,
          folder=".", artifacts=".", env=None):
    log = Path(artifacts) / (binary + ".log")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    request = partial(call, port=port)
    options = ["-lv", "4", "-b", "256", "-ub", "128"] if benchmark else []
    with log.open("w") as f:
        p = subprocess.Popen([str((Path(folder)/binary).resolve()), "-m", model, "--host", "127.0.0.1",
                              "--port", str(port), "-c", str(context), "-np", "1", "--no-mmproj",
                              "--no-webui", "--no-warmup", "--jinja", "--fit", "on", *options],
                             stdout=f, stderr=f, env=env)
    try:
        for _ in range(600):
            if p.poll() is not None:
                raise RuntimeError(log.read_text(errors="replace")[-3000:])
            try:
                if request("health", timeout=2).get("status") == "ok":
                    break
            except (OSError, RuntimeError):
                pass
            time.sleep(1)
        else:
            raise TimeoutError(log)
        rows = []
        if benchmark:
            actual = request("props")["default_generation_settings"]["n_ctx"]
            if actual != context:
                raise RuntimeError(f"Expected {context} context, got {actual}")
            request("completion", prompt="Warm up", n_predict=12, temperature=0, cache_prompt=False)
        for prompt in prompts:
            rendered = request("apply-template", messages=[dict(role="user",content=prompt)])["prompt"]
            start = time.perf_counter()
            ids = request("tokenize", content=rendered, add_special=True, parse_special=True)["tokens"]
            tokenize_ms = 1000*(time.perf_counter()-start)
            started = time.perf_counter()
            out = request("completion", prompt=ids, n_predict=steps, temperature=0, seed=17,
                       ignore_eos=benchmark, return_tokens=True, cache_prompt=False, stream=False)
            wall_ms = 1000*(time.perf_counter()-started)
            if (benchmark and len(out["tokens"]) != steps) or not ids or not out["tokens"] or out.get("truncated"):
                raise RuntimeError(f"Invalid trace: {len(ids)} input, {len(out['tokens'])}/{steps} output, truncated={out.get('truncated')}")
            rows.append(dict(prompt=prompt, input=ids, output=out["tokens"], text=out["content"],
                             tokenize_ms=tokenize_ms, completion_ms=wall_ms, timings=out.get("timings",{})))
            print(binary, "decode tok/s", rows[-1]["timings"].get("predicted_per_second"),
                  "tokenize RPC ms", round(tokenize_ms,2))
            if not benchmark:
                print(binary, out["content"], flush=True)
        (Path(artifacts)/(binary+".json")).write_text(json.dumps(rows,indent=2))
        return rows
    finally:
        p.terminate()
        try:
            p.wait(20)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()

def compare(left, right):
    if not left or len(left) != len(right):
        raise ValueError("Missing traces")
    for i, (a,b) in enumerate(zip(left,right)):
        for field in ("input","output"):
            x,y = a[field],b[field]
            if not x or x != y:
                j = next((j for j,(u,v) in enumerate(zip(x,y)) if u!=v), min(len(x),len(y)))
                raise ValueError(f"case {i} {field} token {j}: {x[j:j+1]} vs {y[j:j+1]}")
    print("Exact prompt and greedy token match.", sum(len(a["output"]) for a in left), "generated IDs")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("--prompt")
    parser.add_argument("--tokens", type=int, default=64)
    parser.add_argument("--engine", choices=["reference","candidate","both"], default="both")
    args = parser.parse_args()
    prompts = [args.prompt] if args.prompt else [
        "What is 17 times 23? Give the integer only.",
        "Repeat exactly, preserving whitespace and accents:\n  Canmore\tQuébec  0123456789",
        "Read this list and return its final word. " + "blue green red "*360 + "ochre"]
    traces = [probe(binary,args.model,prompts,args.tokens) for binary in
              (["reference","candidate"] if args.engine=="both" else [args.engine])]
    if len(traces)==2:
        compare(*traces)
