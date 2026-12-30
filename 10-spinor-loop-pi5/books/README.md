# Spinor Books · 9.8M on Prime and Pi

[Interactive demo](https://huggingface.co/spaces/HarleyCooper/Substrate-Spinor-Books) · [Prime release 0.1.0](https://app.primeintellect.ai/dashboard/environments/harleycooper/substrate-spinor-books) · [Experiment design](EXPERIMENT.md) · [Dakota checkpoint](https://huggingface.co/HarleyCooper/Substrate-Spinor-9.8M-Dakota) · [HVAC checkpoint](https://huggingface.co/HarleyCooper/Substrate-Spinor-9.8M-HVAC)

Does looping a small model help it predict unseen text? We train the same architecture from scratch on two books separately, vary inference depth and score the same held-out bytes on an H100 and a Raspberry Pi 5. The shared spinor function comes from [phase 10](../model.py). The new code is an experimental PyTorch reference, separate from the freestanding assembly engines.

**Scope.** Independent implementation of a working draft. Our parameter count matches its E2 Huginn model. The optimizer, corpus, context length and some parameterization choices differ. These models generate byte sequences. They have no validated ability to translate, instruct, diagnose equipment, or reason about repairs. Treat the 1959 source as historical evidence only.

## Measured results

The [Dakota report](results/dakota/results.json) and [HVAC report](results/hvac/results.json) cover every held-out byte, using 512-byte windows. The values are bits per byte, where lower means better prediction. Each row is a single final checkpoint with four passes through its own training corpus.

| Model | H100 training | 1 loop | 3 loops | 6 loops | 12 loops | Pi CPU verification at 3 loops |
|---|---:|---:|---:|---:|---:|---:|
| Dakota | 517.5 s | 2.4595 | **2.4183** | 2.4188 | 2.4197 | [71,824 bytes](results/dakota/verified.json) |
| HVAC | 108.9 s | 3.0216 | **2.9912** | 2.9919 | 2.9930 | [18,776 bytes](results/hvac/verified.json) |

The largest absolute GPU vs. CPU difference in the three-loop aggregate was 1.51e-7 BPB. Both checkpoints had their best measured loss at three loops. The variation from three to twelve was under 0.002 BPB in both cases. This does not establish better reasoning with extra loops. At the earlier pilot's 64-byte context, the new three-loop checkpoints scored 2.5454 (Dakota) and 3.0509 (HVAC). Both trail the pilot's unrestricted interpolated five-gram baselines of 2.1313 and 2.1058. The runs differ in data exposure and training budget.

### How fast is local generation?

On a 16 GB Raspberry Pi 5, a single PyTorch CPU thread served requests on loopback. We timed 12 greedy bytes per request with the weights already loaded. These are median end-to-end rates from three requests per setting, including HTTP and the prompt. Another inference process was active. Longer prompts, other devices and different loads can change these results. The loop recomputes the transformer once per patch, reusing its base readout for the remaining bytes in that patch. [Raw trials and outputs](results/pi5.json) · [Benchmark](benchmark.py) · [Greedy parity test](test_decode.py)

| Prompt | 1 loop | 3 loops | 6 loops |
|---|---:|---:|---:|
| HVAC, `What is the dew point?` | 40.4 B/s | 19.0 B/s | 11.3 B/s |
| Dakota, `book = ` | 41.6 B/s | 18.4 B/s | 12.0 B/s |

Greedy output at three loops was `e and the co` for the HVAC question. Dakota began with `wakaka` where the dictionary record gives `wowapi`. The models are weak at free generation despite the small CPU/GPU numerical differences.

### What does a useful answer look like?

The separate `POST /ask` route matches keywords against [17 curated topics](guide.py) derived from [volume2gym](https://github.com/HarleyCoops/volume2gym/blob/7f11ebd208ab0b02d1348b749b428f5a1e8bc363/volumes/ac-repair-1959-v0/raw_specs.json). It returns a short summary, a unit ID and a chapter/page reference. The dew-point lookup took a median 1.72 ms across five local calls. The text is a paraphrase for historical reference. Applications can call this Python function or its HTTP route directly without loading a model into the client. The guide form now uses the separate decision endpoint below. Unknown topics can return no match and ambiguous pressure questions can prompt for condenser type.

```bash
curl -s http://127.0.0.1:8797/ask -H 'Content-Type: application/json' \
  -d '{"question":"What is the dew point?"}'
python test_guide.py http://127.0.0.1:8797
PYTHONPATH=.. python test_decode.py weights/hvac weights/dakota
python benchmark.py local-timings.json
```

### How does the app decide what to do?

The [demo](https://huggingface.co/spaces/HarleyCooper/Substrate-Spinor-Books) calls `POST /respond`. Each request includes a question and an optional mode. The default `combined` runs the frozen HVAC checkpoint on CPU. Select `words` to skip the transformer. Each response reports the classifier's `proposed_action`, the final `action`, a `reason`, the `answer` and actual `tool_calls`. The app keeps no conversation history. When you click a clarification choice, the browser appends your choice to the original question and resubmits it.

| Final action | Example | Source of the response |
|---|---|---|
| ANSWER | What does TXV mean? | A prepared reply from a small glossary or FAQ |
| LOOKUP | Why does the compressor keep knocking? | The registered Python function `guide_lookup` returns source IDs, pages and summaries |
| CLARIFY | High discharge pressure | The app asks for condenser type before selecting a passage |

The [policy](actions.py) requires a curated reply for ANSWER. It requests missing condenser information, prioritizes recognized symptoms and uses the model's CLARIFY proposal to skip a search when appropriate. Unverified ANSWER proposals fall back to a lookup. An empty search also leads to CLARIFY, with that search recorded. The index covers short cycling on the high-pressure cutout. Short cycling alone does not establish which cutout was involved. Check the cited source and treat these summaries as historical references.

This version has one read-only tool. To add another, define a Python function, register it in `TOOLS`, define when it can be called and test its input, evidence and failure cases. The classifier currently chooses among three actions. The application selects the function and supplies its argument. A user cannot submit a function name to execute.

#### Experiment on a Raspberry Pi 5

The [training script](train_decision.py) fits three supervised linear classifiers using ridge regression on [120 hand-written prompts](routing/train.txt), 40 per action. Features are normalized word unigrams and bigrams, mean-pooled final patch states from the three-loop HVAC model centered on the training mean and normalized, or both concatenated. The fit updates only the linear weights. The original byte checkpoints stay fixed. The [deployed heads](routing/head.json) include the training file and HVAC checkpoint hashes. No reinforcement learning or Prime harness is involved in this endpoint.

| Proposal method | Correct proposals / 36 | Correct final actions / 36 | Searches | Median local HTTP time |
|---|---:|---:|---:|---:|
| Frozen states only, offline | 24 | — | — | — |
| States and words | 27 | 36 | 15 | 163 ms |
| Words only | 29 | 36 | 14 | 3.7 ms |
| Fixed LOOKUP proposal with the same rules, offline | 12 | 36 | 21 | — |

[36 test prompts](routing/test.txt) · [Confusion matrices](routing/metrics.json) · [HTTP and policy checks](test_decision.py)

The test prompts are distinct from training examples, with overlapping vocabulary and intents. I developed the rules alongside these examples, so final actions are regression checks. They do not estimate general accuracy or validate answer content. Even the fixed proposal handles these cases after the rules. The classifiers saved some searches, and the simpler one did best. The timing is one warm loopback run per served mode over these 36 prompts on one PyTorch CPU thread. It excludes network latency to the public Space.

From this checkout, after fetching the weights and starting the service as described below, run the following in a second terminal.

```bash
curl -s http://127.0.0.1:8797/respond -H 'Content-Type: application/json' \
  -d '{"question":"High discharge pressure"}'
curl -s https://harleycooper-substrate-spinor-books.hf.space/respond -H 'Content-Type: application/json' \
  -d '{"mode":"words","question":"High discharge pressure air-cooled"}'
python test_decision.py
```

To refit the heads, run `PYTHONPATH=.. python train_decision.py weights/hvac/model.safetensors` and restart the server. This overwrites the head and metrics files in `routing/`. The server checks the HVAC checkpoint hash at startup to prevent using a head with the wrong model.

## Repeat the experiment

The Prime environment contains the byte splits and code. Install the Prime CLI and use a fresh Python 3.12 project. The exporter creates a new directory. The training script will overwrite its own outputs on a rerun.

```bash
prime env install harleycooper/substrate-spinor-books
python -m substrate_spinor_books.export spinor-run
cd spinor-run
sha256sum -c SHA256SUMS
python -B test_books.py -v
python -Bu fit.py hvac dakota
```

For the last two commands use PyTorch 2.8.0, numpy and CUDA 12.8. Our training image was `pytorch/pytorch:2.8.0-cuda12.8-cudnn9-runtime` with one H100 80 GB, four virtual CPUs, 24 GB RAM, 48 GB disk and a 25-minute sandbox timeout. Use a fresh output directory for every trial. The code also supports `--device cpu`. For CPU scoring, install safetensors and run `python verify.py hvac` and `python verify.py dakota` on directories containing final.pt, results.json and heldout.txt. Delete or move an old model.safetensors before converting a new training output. In this Git checkout prefix Python commands with `PYTHONPATH=..` so Python can find the existing phase 10 model.py.

## Run the checkpoints locally without training

From the directory containing this README, use a fresh environment with CPU PyTorch, numpy, fastapi, uvicorn, safetensors and huggingface_hub. The Space bundles the same files with model.py beside spinor98.py.

```bash
python fetch.py weights
PYTHONPATH=.. BOOK_WEIGHTS=weights python -m uvicorn serve:app --host 127.0.0.1 --port 8797
```

Open http://127.0.0.1:8797 or POST to /predict. The example returns the first missing byte distribution and 12 greedy bytes. Requests are serialized, and a busy server returns HTTP 429.

```bash
curl -s http://127.0.0.1:8797/predict -H 'Content-Type: application/json' \
  -d '{"book":"hvac","text":"Air conditioning is ","loops":3,"generate":12}'
```

## Prime taskset

[BookTaskset](environment/README.md) tests instruction-following models on two orders of each of 64 source choices. This evaluation is separate from next-byte loss. Its public cases are held-out diagnostics. Do not put these cases in training. To assemble the release from the Git checkout, use `python stage.py weights NEW_DIRECTORY` after fetching the two model repositories. The staged release includes only the allow-listed code, manifests, text, and taskset. The training run uses custom PyTorch in a Prime GPU sandbox. The Hub hosts the reproducibility package and a verifiers v1 taskset.
