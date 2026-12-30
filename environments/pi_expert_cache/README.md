# Pi Expert Cache · Which two experts would you keep?

A Raspberry Pi 5 cannot hold the entire 67.91 GB INTELLECT-4 store in its 16 GB RAM. Substrate keeps a cache of expert weights. After a token, you have six candidates from one layer; protect two from eviction for four more positions. Every time the router selects one again, the engine can reuse a 5,439,488-byte block instead of requesting it again in our constrained-cache test.

This is a **Verifiers v1 contextual bandit** for the Prime Intellect Environments Hub. The 6,410 decisions come from four published Raspberry Pi inference captures, not teacher-written questions. No network, API keys, GPU, tokenizer or model weights are needed to grade a decision. The environment does not execute generated code. It does not instruct a Pi over the network.

## Try it locally

From this directory, with Python 3.13 and uv:

```sh
uv venv --python 3.13
uv pip install .
.venv/bin/pi-cache-demo --play --case 0
.venv/bin/pi-cache-demo
.venv/bin/vf-validate pi-expert-cache -n 4 --runtime.type subprocess
```

The interactive demo takes your pair before revealing the recorded future. The second command fits a tiny Python policy with one seeded REINFORCE pass, then scores greedy decisions through `CacheTask.score` on CPU. `vf-validate` checks known solutions and untouched tasks, not model rollouts. No hosted training or evaluation is implicit in these commands.

## Contract

* Taskset ID: `pi-expert-cache`, `split="train"` by default, `split="eval"` for the separate capture families. Use the default text harness with no tools or filesystem access. The labels are public and live in the wheel; this is not a secure hidden test.
* Input: A–F stand for six experts in ascending local ID order. Each row gives ranks from four consecutive positions at the same layer, oldest to current; 0 = absent, 1 = highest routing score, 6 = lowest selected. No expert identities, tokens, prompt contents or future counts are shown in the agent prompt. The scorer can see outcome counts.
* Action: exactly two distinct uppercase letters, e.g. `CF`. Order does not matter; surrounding whitespace is stripped. No explanation. A malformed response or failed/truncated trace scores zero.
* `reuse` is the sum of future appearances of those two experts over four positions, divided by 8. One appearance = 0.125. `valid_pair` distinguishes a bad reply from a valid miss; `best_possible` is a hindsight metric, not an extra reward. Seven evaluation decisions have no returning candidate. No data were filtered for success.
* Each decision is independent of previous pin choices. We assume unchanged router choices and compare a fixed budget, not the cost of running a language model as a cache controller. This tests short-horizon reuse, not answer quality, physical drive traffic or end-to-end latency.

## Evidence and baselines

On 340 evaluation decisions our seeded eight-coefficient policy earned **1,223 reuses**, compared with 1,037 for keeping the top two by current rank and **1,226** for keeping the most frequent in the last four positions (ties go to current rank). Uniform random pairs have an expectation of 776.67; a hindsight selector gets 1,627. Frequency narrowly beat the learned policy. These counts are replay, not additional inference.

Training uses a [Wow! signal search session](https://huggingface.co/HarleyCooper/INTELLECT-4-Substrate-Pi5/tree/581e322eaca498dc7d80df04350f019cba14c17d/results) (6,070 decisions). Evaluation uses a [multiply tool session](https://github.com/HarleyCoops/Substrate/tree/a9bfbb791f7751820aa7de1ca537bdb9c59839c7/08-intellect4-pi5/pi/results/2026-12-20-multiply) (280) and [two openings of Li Bai's poem](https://github.com/HarleyCoops/Substrate/tree/a9bfbb791f7751820aa7de1ca537bdb9c59839c7/08-intellect4-pi5/pi/results/2026-12-23-jingyesi) (30 each). These are correlated decisions across layers and windows, not thousands of independent prompts. Three evaluation observations have the same rank grid as a training observation; excluding them gives 1,221 learned versus 1,224 frequency over 337 decisions.

Each capture is grouped by forward position (43 layers), not CSV row. Starting after at least four positions, take the first complete four-position span with batch size one, advance four, and repeat. For each span score layers 33–42 separately. Batch size one is a proxy for decode and may include a final prompt position. A previous outcome can appear in subsequent history but the scored windows do not overlap within a layer. The labels are counts computed from the recorded next four positions, not predictions. The Hub package includes only ranks and counts with source-window keys. The original Substrate code, INTELLECT-4 weights and tokenizer are separate.

## Did it work on hardware?

On a fresh 43-layer INTELLECT-4 run, a 512 MiB cache held 98 expert blocks, fewer than the 258 requests per serial position. We protected 20 already-resident blocks across the last ten layers at each of two boundaries. Across eight subsequent positions the trained policy saved **123 of 2,064 logical expert reads** (638.06 MiB) versus unsteered LRU; current rank saved 98. A follow-up run of the frequency rule saved **125**. All four runs produced identical routes, nine output token IDs and 14 complete logit vectors. This is one short prompt in a deliberately tight cache, not a speedup benchmark. With a larger cache, some returning experts would be resident anyway. The bundled replay grade is *reuse*, not a universal estimate of savings.

## Prime integration

Install this wheel on the environment worker. The following is a **source fragment**, not a standalone GPU configuration. Keep `eval` out of training. The `null` harness sends the prompt directly to the policy with no tools.

```toml
[[orchestrator.train.source]]
name = "pi-expert-cache"
env.taskset = { id = "pi-expert-cache", split = "train" }
env.agent.harness = { id = "null" }
env.agent.runtime = { type = "subprocess" }
```

See [Prime's environment model](https://docs.primeintellect.ai/hosted-training/environment-model) and [training configuration](https://docs.primeintellect.ai/hosted-training/getting-started). Training a hosted language model is optional and distinct from the included local bandit demo. Report malformed-response rate and compare against the frequency rule before interpreting reward changes.
