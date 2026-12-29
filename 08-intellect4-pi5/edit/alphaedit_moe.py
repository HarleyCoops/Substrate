#!/usr/bin/env python3
"""AlphaEdit-MoE: Generic Null-Space Projected Weight Editor for 284B INTELLECT-4.

Solves closed-form FP32 low-rank parameter updates (Delta W = U^T @ V in row-major SUBPATCH1
factor layout) on 1x GPU against the exact quantized weights run by the Raspberry Pi 5,
projecting key vectors onto the orthogonal null space ("3rd surface") of background SwiGLU
activations K0 so existing capabilities remain unperturbed while targeted mistakes, linguistic
forms, and arbitrary factual/policy sets flip cleanly.

Supports both:
  - SITE_SHARED_DOWN (1): Always-on dense shared expert blk.{l}.ffn_down_shexp [2048 -> 4096].
  - SITE_ROUTED_DOWN (2): Causally localized routed expert blk.{l}.ffn_down_exps[e] [2048 -> 4096],
    with optional SITE_ROUTER_BIAS (3) nudge when an edit targets a borderline expert.
"""

from __future__ import annotations

import dataclasses
import json
import math
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
STORE_DIR = ROOT / "store"
for _p in (HERE, STORE_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import patch as subp  # noqa: E402


class EditDaemon:
    """Persistent JSON-lines RPC client to CUDA i4-edit-daemon."""

    def __init__(
        self,
        bin_path: Path | str,
        gguf_path: Path | str,
        *,
        n_ctx: int = 4096,
        n_batch: int = 512,
        n_threads: int = 8,
        stderr_path: Path | str = "/tmp/i4_edit_daemon.stderr.log",
    ) -> None:
        self._stderr_f = open(stderr_path, "w", encoding="utf-8")
        self.proc = subprocess.Popen(
            [
                str(bin_path),
                "-m", str(gguf_path),
                "-c", str(n_ctx),
                "-b", str(n_batch),
                "-t", str(n_threads),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self._stderr_f,
            text=True,
            bufsize=1,
        )
        assert self.proc.stdout is not None and self.proc.stdin is not None
        banner = self.proc.stdout.readline()
        if not banner:
            raise RuntimeError(f"i4-edit-daemon exited early; check {stderr_path}")
        self.ready = json.loads(banner)
        if self.ready.get("status") != "ready":
            raise RuntimeError(f"Unexpected daemon banner: {self.ready}")
        self.vocab_size = int(self.ready["vocab_size"])

    def req(self, payload: dict[str, Any]) -> dict[str, Any]:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write(json.dumps(payload) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError(f"Daemon EOF on cmd={payload.get('cmd')}")
        out = json.loads(line)
        if not out.get("ok"):
            raise RuntimeError(f"Daemon error on {payload.get('cmd')}: {out}")
        return out

    def clear_patches(self) -> None:
        self.req({"cmd": "clear_patches"})

    def load_patch(self, path: Path | str) -> int:
        res = self.req({"cmd": "load_patch", "path": str(path)})
        return int(res["records"])

    def unembed_rows(self, token_ids: list[int], tmp_dir: Path) -> np.ndarray:
        out_bin = tmp_dir / "unembed_rows.f32"
        self.req({"cmd": "unembed_rows", "token_ids": [int(t) for t in token_ids], "out_bin": str(out_bin)})
        arr = np.fromfile(out_bin, dtype=np.float32)
        return arr.reshape(len(token_ids), 4096)

    def generate(
        self,
        tokens: list[int],
        max_new: int = 32,
        *,
        stop_eos: bool = True,
        dump_first_logits: Path | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "cmd": "generate",
            "tokens": [int(t) for t in tokens],
            "max_new": int(max_new),
            "stop_eos": bool(stop_eos),
        }
        if dump_first_logits is not None:
            payload["dump_first_logits"] = str(dump_first_logits)
        return self.req(payload)

    def close(self) -> None:
        try:
            self.req({"cmd": "quit"})
        except Exception:
            pass
        try:
            self.proc.wait(timeout=5)
        except Exception:
            self.proc.kill()
        self._stderr_f.close()


@dataclasses.dataclass
class NullSpaceProjector:
    """Represents the orthogonal '3rd surface' projector P in R^{2048 x 2048}."""

    layer: int
    site_type: int
    expert: int
    n_samples: int
    eigvals_desc: np.ndarray       # [2048] FP64 descending
    eigvecs_desc: np.ndarray       # [2048, 2048] FP64 columns aligned with eigvals_desc
    projector: np.ndarray          # [2048, 2048] FP64 symmetric P
    null_dim: int
    preserved_energy_ratio: float
    mode: str

    def summary_stats(self) -> dict[str, Any]:
        ev = np.maximum(self.eigvals_desc, 0.0)
        tot = float(np.sum(ev)) + 1e-30
        csum = np.cumsum(ev) / tot
        d90 = int(np.searchsorted(csum, 0.90) + 1)
        d95 = int(np.searchsorted(csum, 0.95) + 1)
        d99 = int(np.searchsorted(csum, 0.99) + 1)
        # Exact trace(P C0 P^T) / trace(C0) in eigenbasis C0 = Q diag(ev) Q^T: B = Q^T P Q
        B = self.eigvecs_desc.T @ self.projector @ self.eigvecs_desc
        p_leak = float(np.sum((B ** 2) * ev[None, :]))
        p_norm = max(0.0, 1.0 - p_leak / tot)
        return {
            "layer": self.layer,
            "site_type": self.site_type,
            "expert": self.expert,
            "n_samples": self.n_samples,
            "d_inter": int(ev.size),
            "dim_90pct_energy": d90,
            "dim_95pct_energy": d95,
            "dim_99pct_energy": d99,
            "null_surface_dim": self.null_dim,
            "mode": self.mode,
            "background_energy_blocked_ratio": p_norm,
            "top5_eigvals": [float(x) for x in ev[:5]],
            "median_eigval": float(np.median(ev)),
            "min_eigval": float(ev[-1]),
        }


def build_nullspace_projector_from_keys(
    keys_f32: np.ndarray,
    *,
    layer: int,
    site_type: int,
    expert: int = -1,
    null_dim: int = 768,
    mode: str = "hybrid_null",
    tikhonov_rel: float = 1e-3,
) -> NullSpaceProjector:
    """Compute eigendecomposition of C0 = (1/N) K0^T K0 (where keys_f32 has shape [N, 2048])
    and construct the orthogonal 3rd-surface null-space projector P.

    Modes:
      - 'hard_null': strict orthogonal projection onto bottom `null_dim` eigenvectors of C0.
      - 'tikhonov': smooth AlphaEdit/MEMIT Wiener-like null projector mu * (C0 + mu I)^{-1}.
      - 'hybrid_null': strict zero on top (2048 - null_dim) high-energy background principal axes
        combined with inverse-eigenvalue weighting inside the `null_dim`-dimensional 3rd surface.
    """
    X = np.asarray(keys_f32, dtype=np.float64)
    if X.ndim != 2 or X.shape[1] != 2048:
        raise ValueError(f"Expected [N, 2048] keys, got {X.shape}")
    n_samples = int(X.shape[0])
    C0 = (X.T @ X) / max(1, n_samples)
    eigvals_asc, eigvecs_asc = np.linalg.eigh(C0)
    eigvals_desc = np.maximum(eigvals_asc[::-1], 0.0)
    eigvecs_desc = eigvecs_asc[:, ::-1]

    tot_energy = float(np.sum(eigvals_desc)) + 1e-30
    keep_start = max(0, 2048 - int(null_dim))
    preserved_ratio = float(np.sum(eigvals_desc[:keep_start])) / tot_energy

    if mode == "hard_null":
        Q_null = eigvecs_desc[:, keep_start:]
        P = Q_null @ Q_null.T
        eff_null_dim = int(Q_null.shape[1])
    elif mode == "tikhonov":
        mu = float(tikhonov_rel) * (float(np.mean(eigvals_desc)) + 1e-12)
        weights = mu / (eigvals_desc + mu)
        P = (eigvecs_desc * weights[None, :]) @ eigvecs_desc.T
        eff_null_dim = int(np.sum(weights > 0.5))
    elif mode == "hybrid_null":
        # Zero out the top (2048 - null_dim) dominant background knowledge axes completely,
        # and apply gentle Tikhonov weighting across the remaining null_dim 3rd-surface axes.
        Q_null = eigvecs_desc[:, keep_start:]
        ev_null = eigvals_desc[keep_start:]
        mu = float(np.median(ev_null)) + 1e-8
        w_null = mu / (ev_null + mu)
        P = (Q_null * w_null[None, :]) @ Q_null.T
        eff_null_dim = int(Q_null.shape[1])
    else:
        raise ValueError(f"Unknown projector mode {mode!r}")

    return NullSpaceProjector(
        layer=layer,
        site_type=site_type,
        expert=expert,
        n_samples=n_samples,
        eigvals_desc=eigvals_desc,
        eigvecs_desc=eigvecs_desc,
        projector=P,
        null_dim=eff_null_dim,
        preserved_energy_ratio=preserved_ratio,
        mode=mode,
    )


def compute_steepest_margin_direction(
    w_target: np.ndarray,
    w_competitors: np.ndarray,
    *,
    suppress_top1: float = -0.35,
    reg: float = 1e-4,
) -> np.ndarray:
    """Find minimum-L2-norm unit vector u in R^4096 satisfying:
      <w_target, u> = +1.0
      <w_comp[0], u> = suppress_top1
      <w_comp[1..k], u> = 0.0
    """
    wt = np.asarray(w_target, dtype=np.float64)
    wc = np.asarray(w_competitors, dtype=np.float64)
    rows = [wt / (np.linalg.norm(wt) + 1e-12)]
    rhs = [1.0]
    for idx in range(min(6, wc.shape[0])):
        r = wc[idx] / (np.linalg.norm(r_raw := wc[idx]) + 1e-12)
        # Skip if nearly collinear with target
        if abs(float(np.dot(r, rows[0]))) > 0.98:
            continue
        rows.append(r)
        rhs.append(float(suppress_top1) if len(rows) == 2 else 0.0)
    A = np.stack(rows, axis=0)  # [m, 4096]
    b = np.array(rhs, dtype=np.float64)
    gram = A @ A.T + reg * np.eye(A.shape[0], dtype=np.float64)
    lam = np.linalg.solve(gram, b)
    u = A.T @ lam
    u = u / (np.linalg.norm(u) + 1e-12)
    return u.astype(np.float32)


@dataclasses.dataclass
class SolvedConstraint:
    label: str
    prefix_ids: list[int]
    target_id: int
    old_top1_id: int
    key_2048: np.ndarray      # [2048] FP32
    delta_4096: np.ndarray    # [4096] FP32 (desired additive change to expert output BEFORE router weight)
    chosen_scale: float
    achieved_margin: float
    achieved_prob: float
    probe_kl_nats: float
    routed_slot: int = -1
    routed_weight: float = 1.0


def solve_single_step_constraint(
    daemon: EditDaemon,
    tmp_dir: Path,
    *,
    label: str,
    prefix_ids: list[int],
    target_id: int,
    layer: int,
    site_type: int,
    expert: int = -1,
    desired_margin: float = 4.0,
    scales: list[float] | None = None,
    anchor_prefixes: list[list[int]] | None = None,
) -> SolvedConstraint:
    """Capture SwiGLU key k* and calibrate exact minimal-KL residual delta* at (layer, site_type, expert)."""
    if len(prefix_ids) < 2:
        raise ValueError("prefix_ids must have at least 2 tokens")
    if scales is None:
        scales = [2.0, 4.0, 7.0, 11.0, 16.0, 24.0, 36.0, 52.0, 76.0, 110.0]

    daemon.req({"cmd": "prefill_prefix", "tokens": prefix_ids[:-1], "pos_start": 0, "clear_all": True})
    cap_p = tmp_dir / "step_cap"
    step = daemon.req(
        {
            "cmd": "capture_step",
            "token": int(prefix_ids[-1]),
            "pos": len(prefix_ids) - 1,
            "layers": [layer],
            "out_prefix": str(cap_p),
            "tracked_tokens": [int(target_id)],
        }
    )

    top16 = step["top16"]
    old_top1 = int(top16[0]["id"])
    comp_ids = [int(x["id"]) for x in top16 if int(x["id"]) != int(target_id)][:6]
    unembed = daemon.unembed_rows([int(target_id)] + comp_ids, tmp_dir)
    u_dir = compute_steepest_margin_direction(unembed[0], unembed[1:])

    slot = 0
    r_weight = 1.0
    if site_type == subp.SITE_SHARED_DOWN:
        key_vec = np.fromfile(f"{cap_p}_shexp_L{layer}.f32", dtype=np.float32)
        probe_site = 1
    elif site_type == subp.SITE_ROUTED_DOWN:
        lr_info = step["layer_routes"][str(layer)]
        eids = [int(e) for e in lr_info["experts"]]
        rws = [float(w) for w in lr_info["weights"]]
        if expert not in eids:
            raise RuntimeError(
                f"Target expert L{layer}:E{expert} not in active top-6 {eids} for {label!r}"
            )
        slot = eids.index(expert)
        r_weight = rws[slot]
        rt_all = np.fromfile(f"{cap_p}_routed_L{layer}.f32", dtype=np.float32).reshape(6, 2048)
        key_vec = rt_all[slot].copy()
        probe_site = 2
    else:
        raise ValueError(f"Unsupported site_type {site_type}")

    # Optional ROME Eq. 6 neutral context-prefix key averaging (contains zero test paraphrase words)
    if anchor_prefixes:
        keys_acc = [key_vec.astype(np.float64)]
        for ap in anchor_prefixes:
            full_p = list(ap) + list(prefix_ids)
            daemon.req({"cmd": "prefill_prefix", "tokens": full_p[:-1], "pos_start": 0, "clear_all": True})
            ap_cap = tmp_dir / "ap_cap"
            ap_step = daemon.req(
                {
                    "cmd": "capture_step",
                    "token": int(full_p[-1]),
                    "pos": len(full_p) - 1,
                    "layers": [layer],
                    "out_prefix": str(ap_cap),
                }
            )
            if site_type == subp.SITE_SHARED_DOWN:
                keys_acc.append(np.fromfile(f"{ap_cap}_shexp_L{layer}.f32", dtype=np.float32).astype(np.float64))
            else:
                eids_ap = [int(e) for e in ap_step["layer_routes"][str(layer)]["experts"]]
                if expert in eids_ap:
                    s_ap = eids_ap.index(expert)
                    rt_ap = np.fromfile(f"{ap_cap}_routed_L{layer}.f32", dtype=np.float32).reshape(6, 2048)
                    keys_acc.append(rt_ap[s_ap].astype(np.float64))
        key_vec = np.mean(np.stack(keys_acc, axis=0), axis=0).astype(np.float32)
        # Restore exact canonical prefix on seq 0 for probe_delta
        daemon.req({"cmd": "prefill_prefix", "tokens": prefix_ids[:-1], "pos_start": 0, "clear_all": True})

    delta_bin = tmp_dir / "probe_u.f32"
    u_dir.astype("<f4").tofile(delta_bin)

    # Note: for SITE_ROUTED_DOWN, router multiplies expert output by r_weight (~0.15..0.5),
    # so scale candidate range automatically compensates by 1 / max(r_weight, 0.1).
    eff_mult = 1.0 if site_type == subp.SITE_SHARED_DOWN else (1.0 / max(r_weight, 0.08))
    probe_scales = [float(s * eff_mult) for s in scales]

    probe = daemon.req(
        {
            "cmd": "probe_delta",
            "token": int(prefix_ids[-1]),
            "pos": len(prefix_ids) - 1,
            "layer": int(layer),
            "site": probe_site,
            "slot": int(slot),
            "target_id": int(target_id),
            "scales": probe_scales,
            "delta_bin": str(delta_bin),
        }
    )

    chosen = None
    for row in probe["sweep"]:
        if int(row["argmax_id"]) == int(target_id) and float(row["margin"]) >= desired_margin:
            chosen = row
            break
    if chosen is None:
        # Pick row with highest margin among argmax matches, or overall highest margin
        matches = [r for r in probe["sweep"] if int(r["argmax_id"]) == int(target_id)]
        pool = matches if matches else probe["sweep"]
        chosen = max(pool, key=lambda r: float(r["margin"]))

    sc = float(chosen["scale"])
    return SolvedConstraint(
        label=label,
        prefix_ids=list(prefix_ids),
        target_id=int(target_id),
        old_top1_id=old_top1,
        key_2048=key_vec,
        delta_4096=(sc * u_dir).astype(np.float32),
        chosen_scale=sc,
        achieved_margin=float(chosen["margin"]),
        achieved_prob=float(chosen["target_prob"]),
        probe_kl_nats=float(chosen["kl_nats"]),
        routed_slot=slot,
        routed_weight=r_weight,
    )


def solve_nullspace_lowrank_factors(
    constraints: list[SolvedConstraint],
    proj: NullSpaceProjector,
    *,
    ridge_rel: float = 1e-3,
    svd_tol: float = 1e-5,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Solve Delta W = U_cols @ V_cols^T with V_cols strictly inside range(P):
      V_cols = P K* (K*^T P^T P K* + gamma I)^{-1}   in R^{2048 x M}
      U_cols = Delta*                                in R^{4096 x M}
    Returns (V_rowmajor [rank, 2048] FP32, U_rowmajor [rank, 4096] FP32, diagnostics).
    """
    if not constraints:
        raise ValueError("Empty constraints list")

    K = np.stack([c.key_2048.astype(np.float64) for c in constraints], axis=1)      # [2048, M]
    D = np.stack([c.delta_4096.astype(np.float64) for c in constraints], axis=1)    # [4096, M]
    P = proj.projector  # [2048, 2048] FP64

    PK = P @ K  # [2048, M] strictly on the 3rd surface
    k_norms = np.linalg.norm(K, axis=0) + 1e-12
    pk_norms = np.linalg.norm(PK, axis=0)
    null_survival = pk_norms / k_norms

    G = PK.T @ PK  # [M, M] Gram matrix on the 3rd surface
    diag_mean = float(np.mean(np.diag(G))) + 1e-12
    gamma = float(ridge_rel) * diag_mean
    G_reg = G + gamma * np.eye(G.shape[0], dtype=np.float64)

    A_inv = np.linalg.solve(G_reg, np.eye(G.shape[0], dtype=np.float64))
    V_cols = PK @ A_inv  # [2048, M]
    U_cols = D           # [4096, M]

    # Verify exact reconstruction error on target keys: ||U_cols @ (V_cols^T @ K) - D||_F / ||D||_F
    recon = U_cols @ (V_cols.T @ K)
    rel_recon_err = float(np.linalg.norm(recon - D) / (np.linalg.norm(D) + 1e-12))

    # Verify leakage on background covariance C0: trace(V^T C0 V) / trace(V^T V * trace(C0)/2048)
    c0_trace_val = float(
        np.sum(((proj.eigvecs_desc.T @ V_cols) ** 2) * proj.eigvals_desc[:, None])
    )
    iso_trace = float(np.sum(V_cols ** 2)) * (float(np.mean(proj.eigvals_desc)) + 1e-12)
    bg_leakage_ratio = c0_trace_val / (iso_trace + 1e-30)

    # QR-SVD compact factorization of U_cols @ V_cols^T without materializing [4096, 2048]
    Qu, Ru = np.linalg.qr(U_cols, mode="reduced")
    Qv, Rv = np.linalg.qr(V_cols, mode="reduced")
    core = Ru @ Rv.T
    Uc, svals, Vct = np.linalg.svd(core, full_matrices=False)
    keep = max(1, int(np.sum(svals > svd_tol * svals[0])))
    sq = np.sqrt(svals[:keep])
    U_final = (Qu @ Uc[:, :keep]) * sq[None, :]     # [4096, keep]
    V_final = (Qv @ Vct[:keep, :].T) * sq[None, :]  # [2048, keep]

    V_row = np.ascontiguousarray(V_final.T, dtype=np.float32)  # [rank, 2048]
    U_row = np.ascontiguousarray(U_final.T, dtype=np.float32)  # [rank, 4096]

    diag = {
        "n_constraints": len(constraints),
        "compact_rank": int(keep),
        "subp_payload_kib": float((V_row.nbytes + U_row.nbytes) / 1024.0),
        "min_null_key_survival": float(np.min(null_survival)),
        "mean_null_key_survival": float(np.mean(null_survival)),
        "rel_target_reconstruction_err": rel_recon_err,
        "background_interference_vs_isotropic": float(bg_leakage_ratio),
        "gram_condition_number": float(np.linalg.cond(G_reg)),
        "singular_values": [float(s) for s in svals[:keep]],
    }
    return V_row, U_row, diag
