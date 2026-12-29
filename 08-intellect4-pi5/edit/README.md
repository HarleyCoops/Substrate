# Substrate GPU-to-Pi Weight Editing (`SUBPATCH1` / AlphaEdit-MoE)

This directory implements **GPU-compiled, Raspberry-Pi-executed null-space weight editing** for the 284-billion-parameter `PrimeIntellect/INTELLECT-4` (`43` layers, `256` routed experts + `1` shared expert per layer, top-`6` routing, `129,280` vocabulary) deployed in the immutable `67.91 GB` `SUBI4ST` store (`intellect-4-i4-iq1s-q8.store`).

Instead of mutating or re-quantizing `IQ1_S` / `Q8_0` bricks on NVMe—or running stochastic gradient fine-tuning that drifts unrelated weights—the GPU editor solves closed-form FP32 low-rank parameter updates $\Delta W = \sum_{r=1}^R u_r v_r^T$ projected strictly onto the **orthogonal null space ("3rd surface")** of background SwiGLU key activations, and exports standalone `.subp` (`SUBPATCH1`) binary overlays (`24 KiB`–`960 KiB`) cryptographically locked to Section 0 `manifest_sha256` of the Pi 5 store.

---

## 1. End-to-End Architecture

```mermaid
flowchart LR
    subgraph GPU["1x Cloud GPU (NVIDIA H200 141 GB)"]
        GGUF["intellect-4-i4-iq1s-q8.gguf (67.89 GB)"]
        DAEMON["i4-edit-daemon (CUDA + patched llama.cpp)"]
        COV["Background SwiGLU Covariance C0 in R^(2048x2048)"]
        PROJ["3rd-Surface Null Projector P = Q_null Q_null^T"]
        SOLVE["AlphaEdit-MoE Closed-Form Factor Solver"]
        GGUF --> DAEMON
        DAEMON --> COV --> PROJ --> SOLVE
    end

    SUBP["Cryptographically Bound .subp Adapter (24 KiB - 960 KiB)"]
    SOLVE --> SUBP

    subgraph PI5["Raspberry Pi 5 (16 GB RAM, Zero-libc ARMv8.2-A Engine)"]
        STORE["Immutable 67.91 GB SUBI4ST Store (O_RDONLY)"]
        SHA["4-Instruction Section-0 SHA-256 Lock Check"]
        SLAB["2048 MiB Fixed-RAM LRU Expert Cache"]
        NEON["patch.S FP32 NEON Overlay: y <- W_base h + alpha U^T (V h)"]
        WB["Live HTTP Workbench (workbench.py :8788)"]
        STORE --> SHA
        STORE --> SLAB --> NEON
        SHA --> NEON
        WB --> NEON
    end

    SUBP --> SHA
```

---

## 2. The "3rd Surface" Mathematics

Let $W_{\text{base}} \in \mathbb{R}^{4096 \times 2048}$ denote an FFN down-projection matrix at layer $\ell$ (either the always-active shared expert `blk.{l}.ffn_down_shexp` or a causally localized routed expert `blk.{l}.ffn_down_exps[e]`), mapping SwiGLU intermediate key vectors $k = \text{silu}(W_{\text{gate}} x) \odot (W_{\text{up}} x) \in \mathbb{R}^{2048}$ into the residual stream $\mathbb{R}^{4096}$:

1. **Surface 1 (Input Activation Space $\mathbb{R}^{2048}$)** and **Surface 2 (Residual Output Space $\mathbb{R}^{4096}$):** Across a diverse multi-domain background corpus $K_0 \in \mathbb{R}^{2048 \times N_0}$ ($N_0 > 2048$), existing capabilities occupy the high-eigenvalue principal subspace of the uncentered covariance matrix:
   $$C_0 = \frac{1}{N_0} K_0 K_0^T = Q \Lambda Q^T \in \mathbb{R}^{2048 \times 2048}$$
2. **Surface 3 (Orthogonal Null Surface $\text{range}(P) \subset \mathbb{R}^{2048}$):** Partitioning the ordered eigenbasis $Q = [Q_{\text{dom}} \;\; Q_{\text{null}}]$ where $Q_{\text{null}} \in \mathbb{R}^{2048 \times d_{\text{null}}}$ spans the quietest $d_{\text{null}}$ eigenvectors of $C_0$, define the symmetric idempotent projector:
   $$P = Q_{\text{null}} Q_{\text{null}}^T, \qquad P^2 = P = P^T$$
3. **Closed-Form Multi-Constraint Projection:** Given $M$ solved `(key, residual-delta)` pairs $(K_*, \Delta_*)$ with $K_* \in \mathbb{R}^{2048 \times M}$ and $\Delta_* \in \mathbb{R}^{4096 \times M}$ calibrated by exact logit-margin probing through the live quantized layers, constrain row-space factors $V = P \tilde{V}$ so that $\Delta W k_0 = U (V^T k_0) \approx 0$ on background activations while hitting $\Delta W K_* = \Delta_*$:
   $$V_{\text{cols}} = P K_* \left( K_*^T P K_* + \gamma I_M \right)^{-1} \in \mathbb{R}^{2048 \times M}, \qquad U_{\text{cols}} = \Delta_* \in \mathbb{R}^{4096 \times M}$$
   followed by reduced QR-SVD factorization into compact row-major FP32 factors $V \in \mathbb{R}^{R \times 2048}$ and $U \in \mathbb{R}^{R \times 4096}$.

Because every `.subp` adapter lives inside $\text{range}(P)$ and `patch.S` accumulates overlays additively into the residual stream:
$$y = W_{\text{base}} k + \sum_{j=1}^{S} \alpha_j U_j^T (V_j k)$$
multiple independent `.subp` files compose linearly at runtime and roll back to `0.000000e+00` drift immediately upon `CLEAR_PATCHES`.

---

## 3. Directory Contents

| File | Role |
|---|---|
| [patch_llama_edit.py](patch_llama_edit.py) | Deterministic source patcher injecting `SUBPATCH1` overlay hooks, SwiGLU FP32 key capture, and residual delta probing into pinned `llama.cpp` (`165d8a2fe`) |
| [edit_daemon.cpp](edit_daemon.cpp) | Persistent CUDA JSON-lines RPC daemon (`i4-edit-daemon`) holding the 67.89 GB `INTELLECT-4` checkpoint in H200 HBM3e for key capture, covariance streaming, margin probing, and verification |
| [alphaedit_moe.py](alphaedit_moe.py) | `AlphaEdit-MoE` null-space projector (`NullSpaceProjector`), steepest-margin direction solver, and QR-SVD low-rank factorizer |
| [run_alphaedit_suite.py](run_alphaedit_suite.py) | Reproducible H200 solver & benchmark suite (Suite 0 unity, Suite 1 3rd-surface spectrum, Suite 2A `6EQUJ5` Shared vs Routed MoE, Suite 2B Dakota `duha` + compositional transfer, Suite 2C 10-fact batch, Suite 3 stacking & rollback) |
| [pi5_verify_edits.py](pi5_verify_edits.py) | Native Raspberry Pi 5 284B verification harness testing SHA-256 rejection, live `SAVE_KV`/`LOAD_KV` + `LOAD_PATCH` A/B & 3-domain stacking, `0.000e+00` rollback, and cold `--patch` equivalence |
| [workbench.py](workbench.py) | Zero-dependency live HTTP Weight-Editing Workbench (`http://127.0.0.1:8788`) driving the zero-`libc` ARM64 `intellect4-pi5 --pipe` 284B engine |
| [verify_workbench_live.py](verify_workbench_live.py) | Automated end-to-end live hardware test for all `workbench.py` REST endpoints on `wa-pi5` |

---

## 4. Reproducing GPU Compilation & Pi 5 Deployment

### Step 1 — Compile `.subp` Adapters on 1x H200 GPU
```bash
python3 08-intellect4-pi5/edit/patch_llama_edit.py /workspace/llama.cpp 08-intellect4-pi5/edit/edit_daemon.cpp
cmake -S /workspace/llama.cpp -B /workspace/build -GNinja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=90a
ninja -C /workspace/build -j16 i4-edit-daemon
python3 08-intellect4-pi5/edit/run_alphaedit_suite.py
```

### Step 2 — Verify & Run Natively on Raspberry Pi 5 (`wa-pi5`)
```bash
# Run full 284B native hardware verification suite
python3 08-intellect4-pi5/edit/pi5_verify_edits.py \
  --engine 08-intellect4-pi5/build/intellect4-pi5 \
  --store /home/christian/substrate-pi5-v2/models/INTELLECT-4-43L-r2/intellect-4-i4-iq1s-q8.store \
  --tokenizer /home/christian/substrate-pi5-v2/intellect4/tokenizer/tokenizer.json \
  --edit-dir 08-intellect4-pi5/edit_out

# Launch live interactive HTTP Weight-Editing Workbench on port 8788
python3 08-intellect4-pi5/edit/workbench.py --host 127.0.0.1 --port 8788 --edit-dir 08-intellect4-pi5/edit_out
```
