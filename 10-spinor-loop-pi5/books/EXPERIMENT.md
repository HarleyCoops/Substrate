# Substrate Spinor Books · December 2026

This is an independent implementation of the E2 Huginn design from the [December working draft](https://github.com/evaccorp/spinor_loop_transformer/blob/0430bbc2ae9c56a2e8de5e0813cb010916cd4782/spinor_loop_transformer.pdf), sections 3, 5, 6, 7 and 10.2. The authors describe the draft as LLM-generated. They provide a PDF and no training code or weights at this revision. We aimed to make a comparable small architecture inspectable on a Raspberry Pi. We do not claim to reproduce the published benchmark scores.

## Architecture

A width-128 byte embedding and causal depthwise convolution feed patches of four bytes. One prelude, three tied core blocks and a coda process each patch. The preceding patch is shifted into the four-slot readout, where each byte sees only earlier bytes within the target patch. The context argument is measured in bytes. Each extra cycle adds three applications of existing blocks. There are 11 applications at three cycles and 20 at six.

The five width-384 blocks use six 64-wide heads, 960-wide bilinear fields, a shared ambient unit sphere and the existing phase 10 Cayley rotation and capped Möbius boost. The transport factorizes query/key rotations and positive decay into separate matrices. Paired heads use real Pauli coordinates for the matrix exponential and symmetric inverse-square-root normalization. The last two heads have zero rotary frequency. A shared orthogonal bridge uses a Cayley transform of skew parameters. During training, 0–5 undifferentiated cycles precede two differentiated ones and a live post-prelude anchor.

| Learned components | Scalar count |
|---|---:|
| Five blocks of attention and bilinear projection matrices | 9,216,000 |
| Byte embeddings, convolution, patch projection, unpatch, intra-patch mixing, BOS and LM head | 558,208 |
| Six 64 by 64 bridge matrices before skew projection | 24,576 |
| Block calibration, update and anchor parameters | 3,041 |
| Total | 9,801,825 |

This count includes the full bridge matrices. Their effective degrees of freedom are smaller. The paper gives a total on pages 49 and 60. We chose our own small parameter allocation to match the count. In particular the Q/K plane gains, value gains, initialization, bounded transport rates, step scaling and bridge parameterization are implementation choices. The same count does not establish identical equations or optimization. An individual step preserves unit length in exact arithmetic, which by itself does not imply convergence or useful reasoning.

## Recipe

We used FP32 PyTorch with AdamW, weight decay 0.01, peak learning rate 0.0006, warmup, a linear tail and gradient clipping at 1. Training starts from scratch with seed 42 for each book. Batch 4, context 512 bytes, four shuffled passes through nonoverlapping windows, masked final padding. The final checkpoint is evaluated at depths 1, 3, 6 and 12. We also run 64-byte windows at 3 and 6 loops to compare with the small Pi pilots. Seed, exact hashes, number of steps and elapsed compute times are recorded in each results.json. Do not assume bitwise reproducibility on different hardware.

The draft used MP-2S for matrix parameters, 4,096-byte training contexts, batch 16 and 1 GiB of mixed text. Here the data are much smaller. We used no external pretraining, RL, or INTELLECT-4 weights. Reported tests are on two previously examined splits. This is one seed without a matched large RMS control. Additional cycles do not guarantee better results. A three-loop held-out CPU rescore verifies the deployed weights against the training device to within 0.0001 bits per byte.

## Sources and scope

The [Dakota dictionary](https://github.com/HarleyCoops/Dakota1890) contributes 17,997 training pairs and 1,890 held out. The two local curriculum source exports came from the archived data/superseded/artifacts/curriculum_source directory. Source checksums are in the manifest. Require parsed headwords with primary glosses, and reverse forms attested in both halves on the same split. Deduplicate lines and preserve the forward family split. This is historical material, without modern community validation for these predictions.

The [1959 manual](https://github.com/HarleyCoops/volume2gym/tree/7f11ebd208ab0b02d1348b749b428f5a1e8bc363/volumes/ac-repair-1959-v0) contributes 727 cleaned training paragraphs and 80 held out from the interiors of chapters 4 and 5. Omit quizzes and answers, remove duplicate paragraphs, join wrapped words and filter OCR debris. Do not use these historical predictions for HVAC work.

The small Pi pilot had 19,488 parameters, no four-byte patching, one shared block and 64-byte windows. It used native PyTorch tensor operations with one CPU thread per run, 512 simultaneous byte targets per full batch, one epoch, and truncated gradients. It took 144 seconds for Dakota and 54 seconds for HVAC, with concurrent workloads. These times are for fitting the small models. No full-model CPU training timing is claimed here.
