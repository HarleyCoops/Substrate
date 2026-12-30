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

The separate `POST /ask` route matches keywords against [17 curated topics](guide.py) derived from [volume2gym](https://github.com/HarleyCoops/volume2gym/blob/7f11ebd208ab0b02d1348b749b428f5a1e8bc363/volumes/ac-repair-1959-v0/raw_specs.json). It returns a short summary, a unit ID and a chapter/page reference. The dew-point lookup took a median 1.72 ms across five local calls. The text is a paraphrase for historical reference. The route has no learned router, no model call, and no ability to repair equipment. Applications can expose it as a tool. The current page invokes it directly on a button click. Unknown topics can return no match and ambiguous pressure questions can prompt for condenser type.

```bash
curl -s http://127.0.0.1:8797/ask -H 'Content-Type: application/json' \
  -d '{"question":"What is the dew point?"}'
python test_guide.py http://127.0.0.1:8797
PYTHONPATH=.. python test_decode.py weights/hvac weights/dakota
python benchmark.py local-timings.json
```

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
