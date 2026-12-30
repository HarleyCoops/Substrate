# Spinor Books · 9.8M on Prime and Pi

[Interactive demo](https://huggingface.co/spaces/HarleyCooper/Substrate-Spinor-Books) · [Prime release 0.1.0](https://app.primeintellect.ai/dashboard/environments/harleycooper/substrate-spinor-books) · [Experiment design](EXPERIMENT.md) · [Dakota checkpoint](https://huggingface.co/HarleyCooper/Substrate-Spinor-9.8M-Dakota) · [HVAC checkpoint](https://huggingface.co/HarleyCooper/Substrate-Spinor-9.8M-HVAC)

Does looping a small model help it predict unseen text? We train the same architecture from scratch on two books separately, vary inference depth and score the same held-out bytes on an H100 and a Raspberry Pi 5. The shared spinor function comes from [phase 10](../model.py). The new code is an experimental PyTorch reference, separate from the freestanding assembly engines.

**Scope.** Independent implementation of a working draft. Our parameter count matches its E2 Huginn model. The optimizer, corpus, context length and some parameterization choices differ. These models generate byte sequences. They have no validated ability to translate, instruct, diagnose equipment, or reason about repairs. Treat the 1959 source as historical evidence only.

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
