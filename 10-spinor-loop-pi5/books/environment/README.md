# Substrate Spinor Books

Two independent 9,801,825-parameter causal byte models and a matching historical-text evaluation. This is a public, independent implementation inspired by the [working paper](https://github.com/evaccorp/spinor_loop_transformer/tree/0430bbc2ae9c56a2e8de5e0813cb010916cd4782). The training runs used one Prime Intellect H100 spot sandbox. The models do not follow instructions. The verifiers taskset is a separate way to test instruction-following models on comparable material.

[Public implementation](https://github.com/HarleyCoops/Substrate/tree/dev/spinor-books-98m/10-spinor-loop-pi5/books) · [CPU demo](https://huggingface.co/spaces/HarleyCooper/Substrate-Spinor-Books) · [Dakota](https://huggingface.co/HarleyCooper/Substrate-Spinor-9.8M-Dakota) · [HVAC](https://huggingface.co/HarleyCooper/Substrate-Spinor-9.8M-HVAC)

## Reproduce training

The Prime release bundles the training code, exact training and test bytes, manifests, unit tests, and run instructions. It needs no dataset access or API keys once installed. Use Python 3.12 for the environment.

```bash
prime env install harleycooper/substrate-spinor-books
python -m substrate_spinor_books.export spinor-run
cd spinor-run
sha256sum -c SHA256SUMS
```

Run the following in the exported directory with PyTorch 2.8.0 + CUDA 12.8 and numpy. We used the image `pytorch/pytorch:2.8.0-cuda12.8-cudnn9-runtime` for training. Each training invocation replaces the corresponding final.pt and results.json. Start from a fresh export.

```bash
python -B test_books.py -v
python -Bu fit.py hvac dakota
```

See EXPERIMENT.md in the exported directory for the method and differences from the draft. For post-training CPU checks use safetensors, numpy and PyTorch. The published checkpoints are available separately from Hugging Face.

## Verifiers v1 taskset

BookTaskset contains 32 held-out Dakota gloss choices and 32 historical HVAC text continuations. Both orders per choice give 128 tasks. Options are swapped to expose position bias. BookConfig.book selects both, dakota or hvac. Only a single uppercase A or B with optional outer whitespace scores. A constant answer earns half credit. Report strict paired accuracy as well, counting a pair correct only when both orders pass. The prompt text is data and should never be executed.

This is a public diagnostic. Questions and answers ship with the wheel. Keep it out of training and use fresh private test items for claims of generalization. The HVAC passages describe obsolete historical equipment practices. Never use generated output for real repairs. The dictionary reflects a historical transcription with possible OCR errors and has not received modern speaker validation for this project. The task tests source matching, not fluency or professional competence.
