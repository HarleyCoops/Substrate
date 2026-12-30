# Teach inference with a model students can change

**Driving question** · Is failure all you need to repair a model?

Pair students as operator and reviewer. The operator runs the commands. The reviewer writes the expected result before looking, checks the evidence and decides whether to accept the claim. Swap roles after each lab. This course uses the [kit guide](README.md) and the [research roadmap](../ROADMAP.md). Lessons 1–2 work before the hardware arrives. Lessons 3–5 can share a station. Hosted work is optional.

## 1. Start with a failure

Read the [Breakout result](https://github.com/HarleyCoops/FailureIsAllYouNeed/tree/37d2dee30e268afc908922402d98a79715ccad8a). Write down why a higher average reward can coexist with the original miss. Run `python3 kit/lab.py replay`. Read one held-out decision in [pilot01.json](../11-conditional-weight-editing/results/pilot01.json).

**Try it** · Predict the best possible opening score if a perfect selector could only turn the patch on or off. Count cases where neither output has the right opening. Look at a case where an edit fires on a control that already failed. Why can an unwanted edit leave the measured regression count unchanged?

**Hand in** · One annotated pair and an explanation of what replay cannot measure. The selector's ceiling is 3/8, and five openings need a different intervention.

## 2. Follow the files from Hugging Face

Read the [INTELLECT-4 model card](https://huggingface.co/PrimeIntellect/INTELLECT-4). Find the model architecture, total and active parameters, and license. Download the two small files with `python3 kit/lab.py fetch`. Trace each to the repository, revision and filename in [lab.py](lab.py). Compare with the [store format](../08-intellect4-pi5/store/FORMAT.md).

```sh
cd "$HOME/substrate-lab"
wc -c tokenizer.json patches/wow_peak_u_shared.subp
sha256sum tokenizer.json patches/wow_peak_u_shared.subp
cd -
```

**Try it** · Explain which file maps a string to IDs, which file contains the model tensors and which file adds a low-rank update. Identify which of those is still missing after `fetch`. Discuss how quantization changes the numerical representation and how packing changes the disk layout.

**Hand in** · A provenance table with byte counts and hashes. A tokenizer plus an edit cannot generate a token by themselves.

## 3. Trace a local inference

Run `python3 kit/trace_answer.py` to inspect the recording. Which expert IDs recur at layer 42 across both tokens? Try `--layer 0`. Predict which numbers will change before running it. Then [trace your own prompt](README.md#trace-your-own-prompt) on the Pi and compare the two steps.

Assemble the station and complete the [full store check](README.md#run-the-live-test). Before running the live command, predict the first character after the peak question. Start the command in an isolated network namespace where available. In a second terminal observe `free -h` and `vmstat 2`. Keep the resulting log for the next two lessons.

**Try it** · Follow one prompt through tokenization, prompt processing (prefill), the cached keys and values, the first output scores (logits), greedy token selection and decoding. Find token 0 at the start. Explain why 43 layers choosing six routed experts per position produce 258 selections, and why selections and physical SSD reads differ. Compare with [a recorded route trace](../08-intellect4-pi5/pi/results/2026-12-20-multiply/).

**Hand in** · Draw the path from NVMe to one output token. Label the tokenizer, RAM, expert cache, CPU and output. Record prefill and generation times separately. A recorded result is a valid fallback for discussion if the hardware is missing. Label it as replay.

## 4. Change a weight, then undo it

Inspect the [SUBPATCH1 layout](../08-intellect4-pi5/store/PATCH_FORMAT.md). For a rank-one edit to a projection, the new result is

```text
base    = W h
edited  = W h + α u (vᵀ h)
cleared = W h
```

The scalar inner product determines how strongly the added direction contributes for the current activation. The base stays on disk. The engine applies the extra arithmetic during the forward pass. No function chooses the answer text for this demo.

**Try it** · Compare the base, edited and cleared IDs and leading probabilities in the log. The probability belongs to the winning token in that arm. If the winner changes, these are probabilities for different tokens. Check patch hits, then verify the original scores after clearing. The arithmetic probe also reruns generation to collect two IDs, so its hit count includes the extra first-step probe.

**Hand in** · Separate three claims in the lab report. Did the target change? Did the protected arithmetic output change? Did all first-step scores return exactly? The first two compare base with edited. The last compares base with cleared.

## 5. Find a counterexample

Use the [local workbench](README.md#explore-in-a-browser) with the same single patch. Ask first for the peak character, then for the first character, then for the last. Make a new sequence with the peak in another position. Write expected answers before testing. Keep the prompt format fixed where possible.

**Try it** · Distinguish selecting the right correction from applying a correction that produces the right content. Compare the results with the [Dakota control failures](../11-conditional-weight-editing/). Count unexpected changes to questions whose baseline was already right. Label these exploratory examples. Reserve fresh questions for the next formal evaluation.

**Hand in** · A table of targets, near misses and unrelated controls with a decision to retain, narrow or reject the edit. Include failures even if the mean score improved.

## 6. Compare the local engine with Prime Intellect

There are three useful paths. Pick one and mark where computation occurred.

| Path | Activity | Evidence |
|---|---|---|
| Local agent | Follow the [offline agent runbook](../08-intellect4-pi5/agent/RUNBOOK.md) or inspect the [published multiply exchange](../08-intellect4-pi5/pi/results/2026-12-20-multiply/) | Mark model-generated arguments, separate tool output and final model response. Compare their latency. |
| Hosted inference | Use [Prime Inference](https://docs.primeintellect.ai/inference/overview) with an authorized account and a public example | Record provider model ID, request settings, response and usage. The Pi patch stays local. |
| GPU experiment | Read the [H200 editing workflow](../08-intellect4-pi5/edit/) and [published measurements](../08-intellect4-pi5/pi/results/2026-12-29-alphaedit-pi5/) | Map the matched GGUF, captured activations and candidate overlay back to the Pi store. Compare GPU and Pi tokens. |

For the hosted exercise, use an authenticated Prime CLI on a connected machine. First check which model IDs are available. This command only lists models.

```sh
prime inference models --search intellect-4 --output json
```

The following optional call sends a public prompt to a hosted service and may incur charges. Use it only with an approved budget and an available model ID. Never put a key in the workbook.

```sh
prime inference chat PrimeIntellect/INTELLECT-4 \
  "In the Wow! signal 6EQUJ5, which character marks the peak intensity?" \
  --temperature 0 --max-tokens 128 --output json
```

A hosted chat and a raw local continuation can differ in template, sampling, precision and model revision. Compare behavior qualitatively. Use the same local engine for causal patch testing. If a hosted response runs out of tokens, record it as incomplete.

**Hand in** · A diagram showing which data crossed a network. Identify which path can observe internal activations and which can return a patch. No learner needs to rent a GPU to complete this comparison with recorded results.

## 7. Design the next repair

Use [Phase 12](../ROADMAP.md) to design a small controlled experiment. Keep the evaluation independent of patch fitting. Write a local grading function for the desired output and a separate check for protected behavior. For an optional [Prime Verifiers environment](https://docs.primeintellect.ai/verifiers/getting_started), expose the same public cases and grading logic. Validate the scorer on deliberately wrong answers and baseline outputs before discussing a [training run](https://docs.primeintellect.ai/verifiers/training). Compiling an edit, evaluating a model and optimizing a policy are separate activities.

**Final submission** · Another pair must be able to reproduce the result. Fill out this record without private data.

| Field | Record |
|---|---|
| Question and failure | Original prompt, expected behavior, observed baseline and a reason to intervene |
| Identity | Board, OS, engine commit, model ID, store and tokenizer digests, patch digest and active order |
| Conditions | Live or replay, local or hosted, network access, decoding budget, prefill and cache settings |
| Predictions | Target, held-out variation, adjacent control, unrelated control and thresholds set in advance |
| Results | Before, after, cleared, hits, IDs, drift, timing and any incomplete trials |
| Decision | Accept, reject or inconclusive, including the narrowest claim supported and the next falsifying test |

A negative result earns full credit when the evidence and rollback are reproducible. Never require students to publish personal corrections, credentials, raw activation dumps or KV snapshots.
