# Substrate GPU-to-Pi Weight Editing (`SUBPATCH1` / AlphaEdit-MoE)

An H200 solves a low-rank update for a chosen projection in INTELLECT-4 and saves the FP32 factors in a `.subp` file. The Raspberry Pi 5 checks the store manifest, then adds the update to the projection output during inference. The 67.91 GB store stays read-only. A shared-expert edit runs at every position. A routed-expert edit runs only when the router selects that expert.

[December 29 results](../pi/results/2026-12-29-alphaedit-pi5/README.md) · [Seven Dakota prompts](../pi/results/2026-12-29-alphaedit-pi5/pi5_dakota_duha_transfer.json) · [Patch format](../store/PATCH_FORMAT.md)

---

## 1. End-to-End Architecture

```mermaid
flowchart LR
    subgraph GPU["1x Cloud GPU (NVIDIA H200 141 GB)"]
        GGUF["intellect-4-i4-iq1s-q8.gguf (67.89 GB)"]
        DAEMON["i4-edit-daemon (CUDA + patched llama.cpp)"]
        COV["Background SwiGLU Covariance C0 in R^(2048x2048)"]
        PROJ["Project onto low-energy directions"]
        SOLVE["AlphaEdit-MoE Closed-Form Factor Solver"]
        GGUF --> DAEMON
        DAEMON --> COV --> PROJ --> SOLVE
    end

    SUBP["Store-bound .subp overlay"]
    SOLVE --> SUBP

    subgraph PI5["Raspberry Pi 5 (16 GB RAM, Zero-libc ARMv8.2-A Engine)"]
        STORE["Immutable 67.91 GB SUBI4ST Store (O_RDONLY)"]
        SHA["Check Section-0 manifest hash"]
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

Let $W_{\text{base}} \in \mathbb{R}^{4096 \times 2048}$ denote an FFN down-projection matrix at layer $\ell$ (either the always-active shared expert `blk.{l}.ffn_down_shexp` or a selected routed expert `blk.{l}.ffn_down_exps[e]`), mapping SwiGLU intermediate key vectors $k = \text{silu}(W_{\text{gate}} x) \odot (W_{\text{up}} x) \in \mathbb{R}^{2048}$ into the residual stream $\mathbb{R}^{4096}$.

The solver estimates the uncentered second moment of background keys $K_0$ and orders the eigenvectors by decreasing eigenvalue.

$$C_0 = \frac{1}{N_0} K_0 K_0^T = Q \Lambda Q^T$$

Let $Q_{\text{low}}$ contain the eigenvectors with the smallest eigenvalues. The code calls $P = Q_{\text{low}} Q_{\text{low}}^T$ a null-space projector. It is an orthogonal projector, but the [measured layer 42 shared spectrum](../pi/results/2026-12-29-alphaedit-pi5/l42_third_surface_spectrum.npz) is full rank. The lowest 896 directions carry 0.0394% of the sampled energy. The [routed Wow! solve](run_alphaedit_suite.py#L686-L701) instead requests 1,024 directions.

Given $M$ target keys $K_*$ and desired changes $\Delta_*$ in the output, the solver forms

$$V_{\text{cols}} = P K_* (K_*^T P K_* + \gamma I_M)^{-1}, \qquad U_{\text{cols}} = \Delta_*.$$

The ridge term $\gamma$ stabilizes the solve, so the fit is approximate. After QR and SVD compression the file stores $V$ and $U$ as rows. For a fixed input $k$ at one site, the engine adds all active edits.

$$y = W_{\text{base}} k + \sum_{j=1}^{S} \alpha_j U_j^T (V_j k)$$

This addition is linear at the projection. Later token choices can still interact. Test each patch separately and in the intended stack, including nearby prompts that should stay unchanged. To compare against the original logits, clear the patches and restore the same unpatched prefix.

---

## 3. Directory Contents

| File | Role |
|---|---|
| [patch_llama_edit.py](patch_llama_edit.py) | Deterministic source patcher injecting `SUBPATCH1` overlay hooks, SwiGLU FP32 key capture, and residual delta probing into pinned `llama.cpp` (`165d8a2fe`) |
| [edit_daemon.cpp](edit_daemon.cpp) | Persistent CUDA JSON-lines RPC daemon (`i4-edit-daemon`) holding the 67.89 GB `INTELLECT-4` checkpoint in H200 HBM3e for key capture, covariance streaming, margin probing, and verification |
| [alphaedit_moe.py](alphaedit_moe.py) | `AlphaEdit-MoE` null-space projector (`NullSpaceProjector`), steepest-margin direction solver, and QR-SVD low-rank factorizer |
| [run_alphaedit_suite.py](run_alphaedit_suite.py) | Reproducible H200 solver & benchmark suite (Suite 0 unity, Suite 1 3rd-surface spectrum, Suite 2A `6EQUJ5` Shared vs Routed MoE, Suite 2B Dakota `duha` + compositional transfer, Suite 2C 10-fact batch, Suite 3 stacking & rollback) |
| [pi5_verify_edits.py](pi5_verify_edits.py) | Native Raspberry Pi 5 284B verification harness testing SHA-256 rejection, live `SAVE_KV`/`LOAD_KV` + `LOAD_PATCH` A/B & 3-domain stacking, `0.000e+00` rollback, and cold `--patch` equivalence |
| [pi5_dakota_transfer_probes.py](pi5_dakota_transfer_probes.py) | Compares the one-sentence edit with the baseline on recall, paraphrase, three new noun prompts and two person controls |
| [workbench.py](workbench.py) | HTTP workbench (`http://127.0.0.1:8788`) driving the ARM64 `intellect4-pi5 --pipe` engine |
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
