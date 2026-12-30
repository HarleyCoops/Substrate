# Does the spinor update help a small looped transformer on a Pi 5?

At three loops the spinor + bilinear predictor processed **17.1% more bytes/s** than the RMS + SwiGLU predictor in an OS-free KVM guest. But keeping the bilinear feed-forward network and replacing the spinor step with plain residual normalization was faster still. SwiGLU had the lowest mean held-out loss. These results support a faster feed-forward implementation here, not a speed or accuracy win attributable to spinor dynamics.

The [source draft](https://github.com/HarleyCoops/spinor_loop_transformer/blob/0430bbc2ae9c56a2e8de5e0813cb010916cd4782/spinor_loop_transformer.pdf) describes a much larger experiment. This is a **scaled ablation**, trained from scratch on the Pi, not a reproduction of its E0/E2 scores or proof of its physical claims. Source PDF SHA-256: `6905849ac57ccbb7e8247cc299cf2cb765a3478cbd11c86762940ae3fe4ff951`.

[Follow-up experiment with 9,801,825 parameters](books/README.md) · Two independent book models trained on Prime Intellect and re-scored on a Raspberry Pi 5. The follow-up uses PyTorch CPU inference. The timing tables below are for the original small assembly experiment.

## The measured tradeoff

Pi 5, 2026-12-30 UTC. One CPU, 8,192 next-byte predictions per pass. Lower bits per byte (BPB) and time are better. Top-1 accuracy is the fraction of correct next bytes. Each accuracy and loss is averaged over three seeds, not over repeat timings.

| Training | 3-loop predictor | BPB | Top-1 | EL1 median ms | Linux median ms |
|---|---|---:|---:|---:|---:|
| Fixed | RMS + SwiGLU | 4.4723 | 20.83% | 152.27 | 142.48 |
| Fixed | RMS + bilinear | 4.4906 | 20.50% | 127.45 | 116.58 |
| Fixed | Spinor + bilinear | 4.4899 | 20.61% | 130.00 | 120.13 |
| Variable + anchor | RMS + SwiGLU | 4.5294 | 19.96% | 152.64 | 142.79 |
| Variable + anchor | RMS + bilinear | 4.5561 | 19.53% | 128.06 | 117.45 |
| Variable + anchor | Spinor + bilinear | 4.5508 | 19.62% | 130.84 | 120.09 |

For fixed training, the EL1 medians imply 53,800, 64,278 and 63,018 teacher-forced bytes/s respectively. The spinor step cost 2.0% more time than RMS with the same bilinear field. It saved only 0.00067 BPB on average over that control, with mixed signs across seeds. This is not a reliable accuracy advantage. Removing a scalar exponential per SwiGLU gate is a plausible explanation for the speed difference, not a measured hardware counter result or a general claim about optimized SwiGLU.

### Do more loops help?

| Training | Predictor | 1 loop | 3 loops | 6 loops | 12 loops |
|---|---|---:|---:|---:|---:|
| Fixed | RMS + SwiGLU | 4.9640 | 4.4723 | 5.0140 | 6.5198 |
| Fixed | RMS + bilinear | 5.1812 | 4.4906 | 5.2524 | 6.1462 |
| Fixed | Spinor + bilinear | 5.2872 | 4.4899 | 5.3698 | 6.4766 |
| Variable + anchor | RMS + SwiGLU | 4.6740 | 4.5294 | 4.5213 | 4.5820 |
| Variable + anchor | RMS + bilinear | 4.7327 | 4.5561 | 4.5537 | 4.6414 |
| Variable + anchor | Spinor + bilinear | 4.7846 | 4.5508 | 4.5527 | 4.6367 |

At 12 loops, the second training recipe reduced spinor BPB by 28.4% versus its fixed-depth counterpart. It also reduced SwiGLU BPB by 29.7%. Spinor still did worse at 12 loops than at three. The recipe made the models less sensitive to overshooting their training depth; it did not demonstrate better reasoning or indefinite improvement with depth. The follow-up was chosen after seeing fixed-depth results on this same holdout. It jointly changes depth, anchoring and gradient truncation and averages **45.6% more forward cycles** per training run. It is not a compute-matched comparison of training methods. To isolate causality, vary those factors separately, match compute and reserve fresh test documents.

## Could a loop decide when to apply an INTELLECT-4 edit?

The same Pi holds a separate 67.91 GB quantized store for [Prime Intellect's 284B INTELLECT-4](../08-intellect4-pi5/). A [previous layer 42 edit](../08-intellect4-pi5/edit/README.md) exposed a problem we can test: changing one word in the prompt should change the person in the answer. Here are the openings from the [recorded Pi runs](../08-intellect4-pi5/pi/results/2026-12-29-alphaedit-pi5/pi5_dakota_duha_transfer.json):

| Dakota prompt | Frozen model | Same model with `dakota_duha.subp` |
|---|---|---|
| `wowapi waŋ duha` | he has a book | thou hast a book |
| `wowapi waŋ bduha` | I have a book | thou hast a book |
| `wowapi waŋ yuha` | he has a book | thou hast a book |

**Proposed experiment, not run here.** Keep the weights on NVMe read-only. Take the activation entering the shared expert's down projection at layer 42, before the [overlay](../08-intellect4-pi5/engine/patch.S) acts. Give a small model a few passes over that activation to decide whether to apply the correction. Only this decision repeats, not the 284B model. Compare a linear classifier, an RMS loop and a spinor loop on identical inputs, alongside always-on and always-off controls.

Fit on separate examples and reserve new nouns and prompt wordings for evaluation. Count correct second-person translations **and** changes to already-correct first- and third-person answers. Check the noun too. Measure added latency per token and verify that disabling the intervention restores the original scores. If a linear classifier works as well, there is no reason to add the loop.

## What was implemented

- A single tied block, width 24, three 8-wide causal attention heads, QK-RMSNorm, ordinary RoPE, vocabulary 256, untied input and output, 64 input bytes. All arms have 19,488 trainable parameters, no biases. The recurrent states use unit coordinates. The two RMS arms use `normalize(s + 0.5 b)`, equivalent to a scale-only post-RMS update in these coordinates. The SwiGLU width is 68; the bilinear width is 60 plus a 24x24 linear term. This matches projection counts, not total instruction counts.
- [step.S](step.S) and [model.py](model.py): Section 3 gyroscopic Cayley rotation followed by a capped Möbius boost at both substeps. Adjacent-pair complex structure; `gamma*dt=0.5`, `omega*dt=0.125`, `eps=1e-6`, effective cap 0.40. No recurrent spinor norm repair. Q/K normalization and normalized input embeddings remain. [loop.S](loop.S) shares projections and attention across arms. [score.S](score.S) computes cross entropy and first-maximum hit counts outside the timer.
- Fixed: three cycles, full backpropagation, no anchor. Variable: Eq. 7.7-style uniform 0–5 detached cycles followed by two differentiated cycles, with a live 0.5 input-embedding anchor added to the local field at every cycle (Eq. 6.3). Same training rule for all arms within each regime. This small model has no prelude so it anchors to input rather than a learned prelude. No coda, patching, learned bridge, chiral attention, Loxo-Rel, hyperbolic extension or paper-specific optimizer. This tests the update and field, not the full 9.8M model.
- [train.py](train.py): CPU FP32 PyTorch, one thread, AdamW, peak LR 0.003, 25-step warmup and linear tail, decay 0.01, gradient clip 1, 512 steps of 8 × 64 predictions (262,144 per model). Seeds 42, 43, 44. Within seed the byte windows and their order are identical; both bilinear arms also start from identical tensors. Final checkpoints only. The 696,774 training bytes are Markdown from phases 00–08 excluding `results/` at Substrate `5ca83e3d4f32eff3e4a81f14cd3a21f9fa77fa33`. Test: 128 distinct non-overlapping 65-byte windows of phase 09's README, filtering out exact training matches before sampling. Shorter phrases can overlap. One document and three seeds cannot establish general language quality.

## Execution and evidence

The **EL1** executable uses Substrate's [ARM64 boot](../02-baremetal-os/arm64/boot.S), an in-image model, PL011 and PSCI under hardware-accelerated QEMU `virt,accel=kvm -cpu host`, one vCPU. No OS in the guest. The physical Pi kept Linux as the host. This is **not** a native Pi firmware boot; do not install this ELF as a Pi kernel. The other executable is a static Linux process with direct system calls. Neither inference path links libc or libm. Both use [phase 09 math](../09-looped-wsp-pi5/engine/math.S). The test-only shared objects are not runtime dependencies.

[bench.py](bench.py) pins each process to CPU 3. [driver.S](driver.S) times `forward` with `CNTVCT_EL0` (54 MHz here), summing over 128 windows. It excludes startup, scoring and serial output. This is full-window teacher forcing, **not** autoregressive generation. Each executable runs depths 1, 3, 3, 3, 6, 12, rotating arm order. Depth 1 touches all arms before the primary three-loop timings. Medians at depth 3 use nine observations per arm and environment, not nine independent models. Host scheduling can add noise. The default benchmark includes no TCG fallback. Before/after throttling flags were `0x0` for both runs.

- [Fixed results](results/fixed.json) and [variable results](results/variable.json) include all 216 rows with ticks, raw FP64 total-loss bits, correct counts, device information, reference values and payload/binary hashes. All 108 paired Linux/guest rows agreed bit-for-bit on aggregate loss and exactly on hits. That does not mean all guest logits were captured.
- [Payload audit](results/logit-audit.log): on native ARM64 the same forward object was compared against the PyTorch FP64 model reconstructed from the payload. All 150,994,944 logits checked; max absolute difference `4.82e-14`, every argmax matched. The training-side reference promotes a rounded FP32 RoPE buffer; the exported table is computed in FP64. The largest assembly vs. training reference loss discrepancy was below `1.1e-9` BPB, within the `1e-8` gate. The geometry test independently uses a dense Cayley solve and a projective formula for the boost.
- Trust boundary: single-threaded, static scratch, no external requests. The assembly assumes trusted fixed dimensions and positive loop counts supplied by the compiled driver. Do not feed untrusted binaries to the build or use these private entry points as general loaders.

## Reproduce on an ARM64 Pi 5

Use a full Substrate Git checkout with the pinned corpus commit, GNU binutils and Make, Python 3.13.5 with CPU PyTorch 2.9.1 and NumPy 2.5.5, `taskset`, `vcgencmd`, QEMU system AArch64 and read/write access to `/dev/kvm`. Run here with `PYTHON` pointing to that interpreter. `test` is independent of trained weights. The `train` commands replace the respective scratch payloads in `build/`, not the archived evidence. Run stages sequentially, with no competing inference.

```sh
export PYTHON=/path/to/venv/bin/python
(cd results && sha256sum -c SHA256SUMS)
make test
taskset -c 2 nice -n 5 make train
make all test-boot
make bench
taskset -c 2 nice -n 5 make VARIABLE=1 train
make VARIABLE=1 all test-boot
make VARIABLE=1 bench
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "$PYTHON" -B test_payload.py -v
```

Trained images are local build artifacts. With both sets already available, `make bench` and `make VARIABLE=1 bench` replay the comparison without retraining. Reports go to `build/results.json` and `build/variable/results.json`. Compare scores before times; versions and CPU libraries can affect a fresh fit.
