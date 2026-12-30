# Pin two before the next token

Can a policy learned from INTELLECT-4's own routing behavior reduce the amount of expert data the Raspberry Pi must request, without changing the answer? We used a genuine Pi inference problem, not an artificial answer key. See the [Hub package](../../environments/pi_expert_cache/README.md), [pre-run protocol](PROTOCOL.md), [replay results](results/replay.json) and [native counters](results/native.json).

## What ran

One pass of a small REINFORCE learner on the Pi, **not** fine-tuning INTELLECT-4. Eight coefficients score ranks and persistence; the score of a pair is the sum of its two expert scores. The policy samples one of 15 pairs, observes only that pair's reward, and takes a softmax policy-gradient step against a running-mean baseline. Greedy deployment uses only rank history. Because pinning affects residence, not model routing, a frozen trace can supply the payoff of any pair; parity is checked, not assumed, for the live example. We did not run a hosted language model or submit a paid training job.

The 6,070 training choices come from one published Wow! trace. Evaluation uses other captures: a multiplication tool session and two readings of one poem. `build_tasks.py` verifies four input hashes and reproduces the original hit, miss, prefetch and logical-byte counters before deriving any examples. The serial captures use hash lookahead on layers 0–2 only when the next prompt token is already known. The two short poem captures used layer-major prefill. The Hub task never uses lookahead as a feature.

| Held-out replay | Decisions | Uniform expectation | Current rank | Frequency | REINFORCE | Hindsight |
|---|---:|---:|---:|---:|---:|---:|
| Multiply | 280 | 525.67 | 676 | 812 | 806 | 1,179 |
| Earlier opening | 30 | 133.67 | 199 | 221 | 224 | 235 |
| Textbook opening | 30 | 117.33 | 162 | 193 | 193 | 213 |
| Total reuses | 340 | 776.67 | 1,037 | **1,226** | 1,223 | 1,627 |

On the 337 evaluation observations not identical to a training grid, the frequency rule still leads 1,224 to 1,221. Reuse is a portable reward, not measured I/O savings on the larger historical caches. Seven evaluation decisions have a ceiling of zero. The published examples are not a secret test set.

## The hardware test

The new prompt was `白日依山尽，`. In all four runs, the nine-token continuation was `黄河入海流。欲穷千里目`. The ARM64 engine's routes and all 129,280 FP32 logits at each of 14 forwarded positions were identical. Six positions consumed the prompt one token at a time, sampling but discarding intermediate predictions. The last prompt position produces the first retained output; eight further forward passes produce the other eight outputs.

| Fresh process, execution order | Hits in windows 1 / 2 | Total expert loads | Logical bytes requested | Instrumented seconds |
|---|---:|---:|---:|---:|
| Stock LRU | 0 / 0 | 3,612 | 19,647,430,656 | 117.67 |
| REINFORCE | 60 / 63 | 3,489 | 18,978,373,632 | 87.43 |
| Current rank | 57 / 41 | 3,514 | 19,114,360,832 | 92.26 |
| Frequency, follow-up | 62 / 63 | 3,487 | 18,967,494,656 | 90.83 |

The follow-up was added after seeing the replay ranking, not part of the original live comparison. At 512 MiB, 98 cache slots cannot bridge 258 requests per serial position. The last ten layers fit just before each decision, even with 20 old pins. We unpin and choose two resident blocks per layer for the next four positions. The engine confirmed that the PIN commands themselves fetched no additional bytes. In this setting each reuse counted by the reward exactly matched one additional cache hit. The learned policy avoided 123 loads (638.06 MiB), 5.96% of the 2,064 window requests or 3.41% across the whole run. **Frequency won on loads**, by two. Nothing here shows that RL is necessary. Traffic is counted by the engine, not an SSD meter. No OS cache flush, counterbalancing or isolated timing; do not interpret elapsed times as a speedup. The live test is one prompt and the two poem evaluation captures are related. Test a larger working cache and independent workloads before deployment.

## Reproduce

From the repository root with Python 3.13 and uv, use an isolated environment. The tested engine is from Substrate `a9bfbb791f7751820aa7de1ca537bdb9c59839c7`.

```sh
uv venv --python 3.13
uv pip install -e environments/pi_expert_cache pytest tokenizers==0.23.3
.venv/bin/python -m pytest -q experiments/pi-cache environments/pi_expert_cache/tests
.venv/bin/pi-cache-demo --play --case 0
.venv/bin/pi-cache-demo --json
.venv/bin/vf-validate pi-expert-cache --taskset.split eval -n 340 --runtime.type subprocess
```

### Run a real Verifiers episode locally

```sh
NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost .venv/bin/python -B experiments/pi-cache/rollout.py --limit 4
```

Unlike `vf-validate`, this invokes the Verifiers v1 single-turn `null` harness. It loads the [training-source fragment](source.toml), switches the taskset to `eval`, and sends each rank grid to the fitted eight-weight policy on an ephemeral loopback port. The agent returns two letters; the runner requires exactly one call, the exact prompt and the same reward as direct scoring. It closes the listener on exit. This is a real local policy rollout over recorded routes, not a hosted LLM call or another 284B forward pass. The harness may use `uv` to provision its dependencies on first use. The fragment is intended for an environment worker with the wheel installed, not a complete cluster config.

The [release check](results/validation.json) records local Verifiers 0.5.2 results. With `--limit 8`, the first eight evaluation problems made eight policy calls, earning 15 reuses. These are a subset of the 340 replay decisions, not additional test cases. In the first problem, `AD` earned 0.5; choosing `AC` would have earned 1.0. This end-to-end test matters: live scoring starts before Verifiers sets its final `ok` flag. Checking that flag too early silently scored a good action as zero even when `vf-validate` passed. An integration test now covers that case. Separately, both known-solution and no-action checks passed on all 6,410 tasks. These checks validate the environment, not the accuracy of a model.

### Regenerate the taskset

The datasets are included. To regenerate them, download only the public 2 MB capture and compare the rebuilt files with Git. No private prompts or new model calls are needed.

```sh
curl -fL https://huggingface.co/HarleyCooper/INTELLECT-4-Substrate-Pi5/resolve/581e322eaca498dc7d80df04350f019cba14c17d/results/routes.csv.gz -o wow-routes.csv.gz
.venv/bin/python experiments/pi-cache/build_tasks.py wow-routes.csv.gz
git diff --exit-code -- environments/pi_expert_cache/pi_expert_cache/*.jsonl
```

**Optional native run:** use a 16 GB Pi 5 with NVMe, no other inference, the kit's verified 43-layer SUBI4ST store and matching `tokenizer.json`, GNU assembler, `fuser` and Linux. Set `STORE`, `TOKENIZER` and a new private output path `RUN` outside your checkout. Verify the whole-file hash before first use per the [kit](../../kit/README.md); the runner checks size, header binding and tokenizer hash, not the entire store. Check available RAM, swap, disk, thermal state and running processes. Allow several minutes and keep the Pi single-tenant. Do not expose pipe input or use untrusted stores. The verifier needs the same engine build. The runner uses no cloud services and does not write to the store.

```sh
make -C 08-intellect4-pi5 all check
.venv/bin/python -Bu experiments/pi-cache/live.py "$STORE" "$TOKENIZER" "$RUN"
.venv/bin/python -B experiments/pi-cache/verify.py "$RUN"
```

`live.py` runs the three planned arms. To reproduce the later frequency control on the same idle device, export `RUN` and `STORE` from above. This uses the frozen prompt, a new private output directory, and the same engine. Run only after the planned arms exit.

```sh
export RUN STORE
PYTHONPATH=experiments/pi-cache .venv/bin/python -B - <<'PY'
import json, os, signal, subprocess
from pathlib import Path
from live import BIND, ENGINE, assert_pair, digest, require, run_arm, timed_out
from pi_expert_cache.policy import baseline
root, store = (Path(os.environ[k]).resolve() for k in ('RUN', 'STORE'))
frozen = json.loads((root/'frozen.json').read_bytes())
require((root/'complete.json').is_file() and digest(ENGINE) == frozen['engine'], 'unfinished or changed engine')
with store.open('rb') as file:
    require(file.read(4096)[256:288].hex() == BIND, 'wrong store')
require(subprocess.run(['fuser', str(store)]).returncode == 1, 'store busy')
os.umask(0o077)
signal.signal(signal.SIGALRM, timed_out)
out = root/'followup'
out.mkdir(mode=0o700)
record = run_arm('frequency', lambda x: baseline('frequency', x), frozen['prompt'], store, out)
assert_pair(json.loads((root/'lru/private.json').read_bytes()), record)
PY
.venv/bin/python -B experiments/pi-cache/verify.py "$RUN" --followup "$RUN/followup"
```

The verifier recomputes pins, checks recorded decisions against the actual routes, compares raw logit file digests, verifies finite scores and greedy tokens and emits shareable aggregate results. Keep raw routes, logits, local paths and token IDs private. Post-run type annotations and equivalent pair indexing were checked by regenerating both receipts with byte-identical results.

## Publish only the environment

From `environments/pi_expert_cache`, build with `uv build --wheel` and inspect the archive. Only after choosing the account, visibility and release version, use `prime env push --runtime v1 --visibility PUBLIC`. Prime publishes the source directory as well as the wheel. Never push from the repository root. No hosted job is needed to play or reproduce replay results.
