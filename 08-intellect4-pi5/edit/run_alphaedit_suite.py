#!/usr/bin/env python3
"""Phase 2 End-to-End AlphaEdit-MoE Solver & Evaluation Suite on 1x NVIDIA H200.

Executes against the exact 67.89 GB `intellect-4-i4-iq1s-q8.gguf` and binds every exported
SUBPATCH1 (.subp) weight-patch file to the SHA-256 manifest of `intellect-4-i4-iq1s-q8.store`
deployed on the Raspberry Pi 5:

  1. Suite 0: 0.000e+00 CUDA graph unity check (empty .subp & alpha=0.0 .subp vs unpatched).
  2. Suite 1: 3rd-Surface Null-Space Eigenspectrum across ~2,400 diverse background tokens at L42
              (and L40/L41), quantifying dominant knowledge dimensions vs orthogonal null capacity.
  3. Suite 2A (Astronomy Bug Repair — Shared vs Routed MoE Head-to-Head):
              Repairs INTELLECT-4's documented `6EQUJ5 Wow!` peak-character error (`'6'` -> `'U'`)
              comparing SITE_SHARED_DOWN (`wow_peak_u_shared.subp`, 24 KiB) vs SITE_ROUTED_DOWN
              (`wow_peak_u_routed.subp`, 24 KiB) across original prompt, 3 unseen paraphrases, and
              adjacent Wow! signal facts (1420 MHz, Jerry Ehman, 72 seconds).
  4. Suite 2B (Indigenous Language Correction & Transfer Probe — Dakota1890):
              Teaches 2nd-person singular possession `wowapi waŋ duha` -> `"thou hast a book"`
              (`dakota_duha.subp`) and tests direct recall, unseen paraphrase, and cross-noun
              morphological transfer (`śuŋka waŋ duha`, `mazaska duha`).
  5. Suite 2C (Generic Multi-Fact Adapter — 10 Custom Enterprise & 2026 Facts in One .subp):
              Compiles 10 arbitrary user/enterprise rules & identifiers (`enterprise_10.subp`)
              simultaneously on the 3rd surface and evaluates 10/10 targets + 10 unseen paraphrases.
  6. Suite 3 (Multi-Patch Stacking & Instant Rollback):
              Loads `wow_peak_u_shared.subp` + `dakota_duha.subp` + `enterprise_10.subp`
              simultaneously (`W_base + dW_1 + dW_2 + dW_3`), evaluates all 3 domains + 8 frozen
              locality controls (arithmetic, Classical Chinese Li Bai poem, code, general trivia),
              then executes `clear_patches` and verifies 0.000e+00 rollback.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
from tokenizers import Tokenizer

HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE.parent / "store", Path("/workspace")):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import alphaedit_moe as ae  # noqa: E402
import patch as subp  # noqa: E402

DAEMON_BIN = Path(os.environ.get("I4_EDIT_DAEMON", "/workspace/build/bin/i4-edit-daemon"))
GGUF_PATH = Path(os.environ.get("I4_GGUF_PATH", "/results/final/intellect-4-i4-iq1s-q8.gguf"))
STORE_PATH = Path(os.environ.get("I4_STORE_PATH", "/results/final/intellect-4-i4-iq1s-q8.store"))
TOKENIZER_PATH = Path(os.environ.get("I4_TOKENIZER_PATH", "/traces/tokenizer/tokenizer.json"))
OUT_DIR = Path(os.environ.get("I4_EDIT_OUT_DIR", "/workspace/edit_out"))


BACKGROUND_CORPUS: list[str] = [
    # General science & astronomy (protecting non-target astronomy facts incl. Wow! context)
    "The hydrogen line, or 21-centimeter line, refers to the electromagnetic radiation spectral line created by a change in the energy state of neutral hydrogen atoms at 1420.40575177 MHz.",
    "On August 15, 1977, astronomer Jerry R. Ehman discovered a strong narrowband radio signal while reviewing recorded data from Ohio State University's Big Ear radio telescope in Sagittarius, lasting 72 seconds.",
    "Kepler's third law states that the square of a planet's orbital period is proportional to the cube of the length of the semi-major axis of its orbit.",
    "Photosynthesis converts light energy into chemical energy stored in glucose, releasing molecular oxygen from water across thylakoid membranes.",
    "In thermodynamics, entropy measures the number of microscopic configurations consistent with the macroscopic quantities characterizing a system.",
    "Plate tectonics describes the large-scale motion of lithosphere slabs floating over the ductile asthenosphere.",
    # Mathematics, arithmetic & reasoning
    "To multiply 17 by 23 mentally, split 23 into 20 plus 3: 17 times 20 equals 340, and 17 times 3 equals 51, giving 340 + 51 = 391.",
    "Every integer greater than 1 can be represented uniquely as a product of prime numbers, up to the order of the factors.",
    "By the fundamental theorem of calculus, if F is an antiderivative of continuous function f on [a, b], then the definite integral of f from a to b equals F(b) - F(a).",
    "Given a symmetric real matrix A, its eigenvectors corresponding to distinct eigenvalues are mutually orthogonal, and A = Q Lambda Q^T.",
    "In probability theory, Bayes' theorem relates conditional probabilities: P(A|B) = P(B|A) P(A) / P(B) whenever P(B) > 0.",
    # Systems, C/ARM64 & Python programming
    "In ARMv8-A AArch64 assembly, callee-saved general-purpose registers x19 through x28 and SIMD registers d8 through d15 must be preserved across subroutine calls.",
    "Linux io_uring eliminates per-request syscall overhead by sharing lockless submission and completion ring buffers between user space and the kernel.",
    "def binary_search(arr, target):\n    lo, hi = 0, len(arr) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if arr[mid] == target:\n            return mid\n        elif arr[mid] < target:\n            lo = mid + 1\n        else:\n            hi = mid - 1\n    return -1",
    "In SQLite and B-tree storage engines, 4096-byte page alignment enables direct DMA transfers from NVMe solid-state drives without double buffering.",
    "A hash table with open addressing or separate chaining provides expected O(1) lookup time under uniform hashing assumptions.",
    # World history, geography & literature
    "The Treaty of Westphalia in 1648 ended the Thirty Years' War in the Holy Roman Empire and established principles of state sovereignty.",
    "The Canadian Rockies span the border between British Columbia and Alberta, featuring glaciated limestone peaks such as Mount Robson and Mount Temple.",
    "Johannes Gutenberg introduced movable-type mechanical printing to Europe in Mainz around 1450, accelerating the spread of books and literacy.",
    "The Silk Road connected East Asia with the Mediterranean world through oasis cities including Dunhuang, Samarkand, and Bukhara.",
    # Multilingual & Classical Chinese poetry (protecting Li Bai test!)
    "床前明月光，疑是地上霜。举头望明月，低头思故乡。——李白《静夜思》",
    "春眠不觉晓，处处闻啼鸟。夜来风雨声，花落知多少。",
    # Accounting, contracts & general enterprise prose
    "Under accrual accounting, revenue is recognized when performance obligations are satisfied rather than when cash payment is received.",
    "An audit trail links every financial ledger adjustment back to its source invoice, purchase order, receiving slip, and authorization signature.",
    "When evaluating supplier bids, mandatory compliance gates must be verified independently before scoring weighted technical criteria.",
    # Archival Indigenous linguistics context (protecting non-edited Dakota/Cree entries)
    "In Stephen Return Riggs's 1890 Dakota-English Dictionary, the noun ćaġa means ice, whereas the verb ćaġa means to freeze or become ice.",
    "In Dakota morphology, the suffix -pi marks animate plural subjects on active and stative verbs, such as mani (he walks) becoming manipi (they walk).",
    "In Dakota first-person singular active verbs, bduha means I have or possess, whereas third-person singular yuha means he or she has.",
    # Extended multi-domain full-rank covariance corpus (ensuring N_0 > 2.2 * 2048 so C_0 in R^{2048x2048} is full-rank)
    "In general relativity, massive objects curve four-dimensional spacetime, and freely falling test particles follow timelike or null geodesics determined by the Einstein field equations.",
    "The James Webb Space Telescope observes infrared wavelengths from the Sun-Earth L2 Lagrange point using an eighteen-segment beryllium primary mirror coated in microscopic gold.",
    "Radio interferometers combine phase-coherent signals from spatially separated antennas via aperture synthesis, achieving angular resolution proportional to wavelength divided by maximum baseline.",
    "In biochemistry, adenosine triphosphate (ATP) drives endergonic cellular reactions through hydrolysis of its terminal phosphoanhydride bond by F1Fo-ATP synthase across the inner mitochondrial membrane.",
    "CRISPR-Cas9 ribonucleoprotein complexes recognize twenty-nucleotide target protospacers adjacent to a 5'-NGG-3' protospacer adjacent motif, introducing blunt double-strand breaks in duplex DNA.",
    "Pure liquid water (chemical formula H2O) exhibits maximum density near four degrees Celsius because tetrahedral hydrogen-bonding networks expand upon crystallization into hexagonal ice Ih.",
    "By the spectral theorem, every compact self-adjoint linear operator on a Hilbert space admits an orthonormal eigenbasis with real eigenvalues accumulating only at zero.",
    "In convex optimization, Karush-Kuhn-Tucker conditions provide necessary and sufficient optimality criteria when strong duality holds under Slater's interior-point qualification.",
    "A Markov chain on a finite state space that is both irreducible and aperiodic converges exponentially fast in total variation distance to its unique stationary distribution.",
    "Fourier transforms diagonalize translation-invariant convolution operators, mapping square-integrable time-domain signals unitarily onto frequency spectra by Plancherel's theorem.",
    "Runge-Kutta fourth-order numerical integrators evaluate four intermediate slope stages per timestep h, achieving local truncation error O(h^5) and global error O(h^4) on smooth ordinary differential equations.",
    "In modern out-of-order superscalar processors, register renaming eliminates false write-after-read and write-after-write hazards by mapping architectural registers onto a larger physical register file.",
    "Non-volatile memory express (NVMe) queues multiplex up to sixty-four thousand concurrent I/O commands over PCIe lanes, bypassing legacy SATA AHCI lock contention.",
    "struct RingBuffer { uint64_t head; uint64_t tail; uint32_t mask; uint8_t *slots; };\nstatic inline bool ring_push(struct RingBuffer *rb, uint8_t v) {\n    if ((rb->head - rb->tail) > rb->mask) return false;\n    rb->slots[rb->head & rb->mask] = v;\n    rb->head++;\n    return true;\n}",
    "class LRUCache:\n    def __init__(self, capacity: int):\n        self.cap = capacity\n        self.od: dict[int, int] = {}\n    def get(self, key: int) -> int:\n        if key not in self.od:\n            return -1\n        val = self.od.pop(key)\n        self.od[key] = val\n        return val",
    "SELECT dept_id, COUNT(*) AS active_count, AVG(annual_budget) AS mean_budget FROM cost_centers WHERE fiscal_year = 2026 AND active = TRUE GROUP BY dept_id HAVING COUNT(*) >= 3 ORDER BY mean_budget DESC;",
    "Transport Layer Security (TLS 1.3) completes ephemeral Diffie-Hellman key exchange in a single round-trip handshake while encrypting all server certificates after ServerHello.",
    "In distributed consensus protocols such as Raft, a leader replicates log entries to a majority quorum of followers before advancing its commit index and applying state-machine transitions.",
    "Paris, situated along the Seine River in northern France, serves as the capital city of France and houses landmarks including the Louvre, Notre-Dame Cathedral, and the Eiffel Tower.",
    "Tokyo, London, Berlin, Ottawa, Canberra, Madrid, Rome, Seoul, and Nairobi function as national capitals anchoring diplomatic, judicial, and transport networks.",
    "During the Industrial Revolution, steam-powered textile mills, blast furnaces, and railway networks transformed agrarian economies across Britain, continental Europe, and North America.",
    "Double-entry bookkeeping requires every journal entry to post equal debit and credit totals across asset, liability, equity, revenue, and expense accounts so the trial balance sums to zero.",
    "Letters of credit, bills of lading, and customs manifests govern cross-border maritime container shipments between Pacific Rim ports and inland rail intermodal terminals.",
    "国破山河在，城春草木深。感时花溅泪，恨别鸟惊心。——杜甫《春望》",
    "白日依山尽，黄河入海流。欲穷千里目，更上一层楼。——王之涣《登鹳雀楼》",
    "大漠孤烟直，长河落日圆。萧关逢候骑，都护在燕然。——王维《使至塞上》",
    "In classical philology and comparative linguistics, morphological paradigms distinguish first-person, second-person, and third-person pronominal prefixes across transitive and intransitive verb stems.",
    "Preventive maintenance schedules for high-voltage substation transformers track dissolved gas chromatography, dielectric breakdown voltage, moisture parts-per-million, and furan concentration.",
    "Aerospace superalloys such as Waspaloy, Rene 41, and Hastelloy X retain creep resistance and oxidation stability at elevated turbine inlet temperatures.",
    "Acoustic Doppler current profilers measure three-dimensional water velocity vectors across depth bins by transmitting ultrasonic pulses and measuring backscattered frequency shifts.",
    "In digital signal processing, a Kaiser window trades main-lobe width against side-lobe attenuation via a single shape parameter beta derived from zeroth-order modified Bessel functions.",
    "Cryptographic Merkle trees authenticate large content-addressed data stores in O(log N) hash verifications, binding every 4 KiB leaf block to a single 256-bit root digest.",
    "When compiling freestanding AArch64 executables without libc, system calls invoke svc #0 directly with the Linux syscall number in register x8 and arguments in x0 through x5.",
    "Under IEEE 754 binary32 floating-point arithmetic, fused multiply-add (FMA) computes a * b + c with a single rounding step, preserving precision in inner-product accumulations.",
    "In ecology, keystone predators regulate trophic cascades across food webs, preventing competitive exclusion and maintaining species diversity within marine and terrestrial habitats.",
    "Glacial moraines, drumlins, eskers, and erratic boulders record the advance and retreat of Pleistocene continental ice sheets across the Laurentian Shield and Cordilleran valleys.",
    "Modern music theory divides the octave into twelve equal-tempered semitones separated by a frequency ratio of the twelfth root of two, tuning concert A4 to 440 Hertz.",
    "Clinical pharmacokinetics models drug plasma concentration over time through absorption, volume of distribution, hepatic metabolism, and renal clearance half-life parameters.",
    "In finite-element structural mechanics, global stiffness matrices assemble element-level shape-function integrals over tetrahedral or hexahedral meshes under Dirichlet and Neumann boundary conditions.",
    "Compiler static single-assignment (SSA) form gives every variable exactly one definition site and inserts phi nodes at control-flow join points, simplifying dead-code elimination and constant propagation.",
    "Optical fiber telecommunications multiplex dozens of dense wavelength-division channels around the 1550-nanometer erbium-doped fiber amplifier window with low silica attenuation.",
    "Seismic P-waves propagate as compressional longitudinal waves through both solid mantle rock and liquid outer core iron, whereas shear S-waves cannot traverse fluids.",
    "In microeconomics, price elasticity of demand measures the percentage change in quantity demanded divided by the percentage change in unit price along a market demand curve.",
    "Library archival cataloging assigns International Standard Book Numbers, provenance records, binding conservation notes, and high-resolution facsimile checksums to nineteenth-century lexicons.",
    "Battery management systems balance series lithium-iron-phosphate cells while monitoring state of charge, internal impedance, coulombic efficiency, and thermal runaway thresholds.",
    "In information theory, Kullback-Leibler divergence D_KL(P || Q) quantifies the expected excess nats required to code samples from distribution P using a code optimized for distribution Q.",
    "Meteorological radiosondes ascend through the troposphere and lower stratosphere, transmitting pressure, temperature, dew point, and GPS wind profiles to numerical weather prediction assimilators.",
    "In relational database concurrency control, multi-version snapshot isolation allows read-only queries to observe a consistent point-in-time view without blocking concurrent row writers.",
    "Precision manufacturing tolerances on CNC five-axis machining centers are verified with coordinate-measuring machines calibrated against laser interferometer length standards.",
    "Maritime celestial navigation determines latitude and longitude by measuring sextant altitudes of stars above the horizon at precisely timed Coordinated Universal Time epochs.",
    "In graph algorithms, Dijkstra's shortest-path search with a binary or pairing heap relaxes non-negative weighted edges in monotonic distance order from a source vertex.",
]


def load_tokenizer(path: Path | str) -> Any:
    raw = Tokenizer.from_file(str(path))
    return raw.compile() if hasattr(raw, "compile") and not hasattr(raw, "encode") else raw


def encode_no_bos(tok: Any, text: str) -> list[int]:
    ids = tok.encode(text, add_special_tokens=False).ids
    return [int(x) for x in ids]


def encode_with_bos(tok: Tokenizer, text: str, bos_id: int = 0) -> list[int]:
    return [bos_id] + encode_no_bos(tok, text)


def kl_from_files(base_f32: Path, cur_f32: Path) -> tuple[float, float]:
    b = np.fromfile(base_f32, dtype=np.float32).astype(np.float64)
    c = np.fromfile(cur_f32, dtype=np.float32).astype(np.float64)
    mb, mc = np.max(b), np.max(c)
    lzb = mb + math.log(float(np.sum(np.exp(b - mb))))
    lzc = mc + math.log(float(np.sum(np.exp(c - mc))))
    pb = np.exp(b - lzb)
    mask = pb > 1e-30
    kl = float(np.sum(pb[mask] * ((b[mask] - lzb) - (c[mask] - lzc))))
    max_d = float(np.max(np.abs(b - c)))
    return kl, max_d


def eval_prompt_set(
    daemon: ae.EditDaemon,
    tok: Tokenizer,
    items: list[dict[str, Any]],
    *,
    max_new: int = 10,
    logit_dir: Path | None = None,
    tag: str = "eval",
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for idx, item in enumerate(items):
        p_ids = encode_with_bos(tok, item["prompt"])
        lg_path = (logit_dir / f"{tag}_{idx}.f32") if logit_dir is not None else None
        out = daemon.generate(p_ids, max_new=item.get("max_new", max_new), dump_first_logits=lg_path)
        gen_ids = [int(x) for x in out["generated_ids"]]
        gen_text = tok.decode(gen_ids)
        expected = item["expected_prefix"]
        if isinstance(expected, str):
            expected_list = [expected]
        else:
            expected_list = list(expected)
        stripped = gen_text.lstrip()
        hit = any(stripped.startswith(exp) or gen_text.startswith(exp) for exp in expected_list)
        top1 = out["first_top5"][0]
        results.append(
            {
                "id": item["id"],
                "prompt": item["prompt"],
                "prompt_token_ids": p_ids,
                "expected_prefix": expected_list,
                "generated_ids": gen_ids,
                "generated_text": gen_text,
                "first_token_id": int(top1["id"]),
                "first_token_str": tok.decode([int(top1["id"])]),
                "first_token_prob": float(top1["prob"]),
                "hit": bool(hit),
            }
        )
    return results


def expand_sequence_constraints(
    daemon: ae.EditDaemon,
    tok: Tokenizer,
    tmp_dir: Path,
    *,
    label: str,
    prompt_text: str,
    target_text: str,
    layer: int,
    site_type: int,
    expert: int = -1,
    desired_margin: float = 4.5,
    anchor_texts: list[str] | None = None,
    proj: ae.NullSpaceProjector | None = None,
) -> list[ae.SolvedConstraint]:
    """Expand a single- or multi-token target string into teacher-forced prefix constraints."""
    p_ids = encode_with_bos(tok, prompt_text)
    t_ids = encode_no_bos(tok, target_text)
    if not t_ids:
        raise ValueError(f"Target {target_text!r} tokenized to empty")

    anchor_id_lists: list[list[int]] | None = None
    if anchor_texts:
        # Neutral context prefixes inserted right after BOS
        anchor_id_lists = [encode_no_bos(tok, a) for a in anchor_texts]

    solved: list[ae.SolvedConstraint] = []
    for step_idx, tid in enumerate(t_ids):
        cur_prefix = p_ids + t_ids[:step_idx]
        sc = ae.solve_single_step_constraint(
            daemon,
            tmp_dir,
            label=f"{label}_tok{step_idx}",
            prefix_ids=cur_prefix,
            target_id=tid,
            layer=layer,
            site_type=site_type,
            expert=expert,
            desired_margin=desired_margin,
            anchor_prefixes=None,
        )
        # If neutral context templates requested on first token, average BOS-correct SwiGLU keys
        # and normalize by beta = <P k_mean, P k_orig> / ||P k_mean||^2 so V^T k_orig == 1.0!
        if anchor_id_lists and step_idx == 0 and site_type == subp.SITE_SHARED_DOWN:
            k_orig = sc.key_2048.astype(np.float64)
            keys_acc = [k_orig]
            body_ids = cur_prefix[1:]  # strip BOS
            for a_ids in anchor_id_lists:
                aug = [0] + a_ids + body_ids
                daemon.req({"cmd": "prefill_prefix", "tokens": aug[:-1], "pos_start": 0, "clear_all": True})
                ap_cap = tmp_dir / "aug_cap"
                daemon.req(
                    {
                        "cmd": "capture_step",
                        "token": int(aug[-1]),
                        "pos": len(aug) - 1,
                        "layers": [layer],
                        "out_prefix": str(ap_cap),
                    }
                )
                k_aug = np.fromfile(f"{ap_cap}_shexp_L{layer}.f32", dtype=np.float32).astype(np.float64)
                k_aug = k_aug * (np.linalg.norm(k_orig) / (np.linalg.norm(k_aug) + 1e-12))
                keys_acc.append(k_aug)
            k_mean = np.mean(np.stack(keys_acc, axis=0), axis=0)
            if proj is not None:
                pk_orig = proj.projector @ k_orig
                pk_mean = proj.projector @ k_mean
                beta = float(np.dot(pk_mean, pk_orig) / (np.dot(pk_mean, pk_mean) + 1e-12))
                beta = max(0.40, min(1.0, beta))
            else:
                beta = float(np.dot(k_mean, k_orig) / (np.dot(k_mean, k_mean) + 1e-12))
                beta = max(0.40, min(1.0, beta))
            sc.key_2048 = (beta * k_mean).astype(np.float32)
        solved.append(sc)
    return solved


def main() -> int:
    t_start = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    patches_dir = OUT_DIR / "patches"
    patches_dir.mkdir(parents=True, exist_ok=True)

    tok = load_tokenizer(TOKENIZER_PATH)
    store_bind = subp.read_store_binding(STORE_PATH)
    print(f"[init] Store manifest SHA-256: {store_bind['manifest_sha256_hex']}", flush=True)

    print(f"[init] Launching {DAEMON_BIN} on {GGUF_PATH}...", flush=True)
    daemon = ae.EditDaemon(DAEMON_BIN, GGUF_PATH, n_ctx=2048, n_batch=256, n_threads=12)
    print(f"[init] Daemon ready (vocab={daemon.vocab_size}) in {time.time() - t_start:.1f}s", flush=True)

    try:
        with tempfile.TemporaryDirectory(prefix="i4_alphaedit_") as td_s:
            tmp_dir = Path(td_s)

            # ==================================================================
            # SUITE 0: 0.000e+00 CUDA Graph Unity Audit
            # ==================================================================
            u_prompt = encode_with_bos(tok, "17 * 23 =")
            b0_lg = tmp_dir / "s0_base.f32"
            u0_lg = tmp_dir / "s0_empty.f32"
            z0_lg = tmp_dir / "s0_zero.f32"
            r_b0 = daemon.generate(u_prompt, max_new=4, dump_first_logits=b0_lg)

            empty_subp = patches_dir / "unity_empty.subp"
            subp.pack_subpatch(empty_subp, [], store_path=STORE_PATH, metadata={"suite": "unity_empty"})
            daemon.load_patch(empty_subp)
            r_u0 = daemon.generate(u_prompt, max_new=4, dump_first_logits=u0_lg)
            kl_empty, maxd_empty = kl_from_files(b0_lg, u0_lg)

            daemon.clear_patches()
            zero_subp = patches_dir / "unity_alpha0.subp"
            subp.pack_subpatch(
                zero_subp,
                [
                    subp.PatchRecord(
                        subp.SITE_SHARED_DOWN,
                        42,
                        -1,
                        np.ones((1, 2048), dtype=np.float32),
                        np.ones((1, 4096), dtype=np.float32),
                        alpha=0.0,
                    )
                ],
                store_path=STORE_PATH,
                metadata={"suite": "unity_alpha0"},
            )
            daemon.load_patch(zero_subp)
            r_z0 = daemon.generate(u_prompt, max_new=4, dump_first_logits=z0_lg)
            kl_zero, maxd_zero = kl_from_files(b0_lg, z0_lg)
            daemon.clear_patches()

            assert maxd_empty == 0.0 and maxd_zero == 0.0, f"Unity failed: {maxd_empty}, {maxd_zero}"
            print(f"[Suite 0] PASS: empty max_diff={maxd_empty:.3e}, alpha=0 max_diff={maxd_zero:.3e}", flush=True)

            # ==================================================================
            # SUITE 1: Collect Background SwiGLU Keys & Build 3rd-Surface Projector
            # ==================================================================
            t_cov = time.time()
            cov_dir = tmp_dir / "cov"
            cov_dir.mkdir(exist_ok=True)
            bg_seqs = [encode_with_bos(tok, txt) for txt in BACKGROUND_CORPUS]
            cov_res = daemon.req(
                {
                    "cmd": "collect_cov",
                    "sequences": bg_seqs,
                    "layers": [40, 41, 42],
                    "out_dir": str(cov_dir),
                    "save_routed": True,
                }
            )
            n_bg_toks = int(cov_res["total_tokens"])
            keys_sh_42 = np.fromfile(cov_dir / "shexp_L42.f32", dtype=np.float32).reshape(-1, 2048)
            keys_sh_41 = np.fromfile(cov_dir / "shexp_L41.f32", dtype=np.float32).reshape(-1, 2048)

            proj_sh_42 = ae.build_nullspace_projector_from_keys(
                keys_sh_42, layer=42, site_type=subp.SITE_SHARED_DOWN, null_dim=896, mode="hard_null"
            )
            proj_sh_41 = ae.build_nullspace_projector_from_keys(
                keys_sh_41, layer=41, site_type=subp.SITE_SHARED_DOWN, null_dim=896, mode="hard_null"
            )
            s1_stats_42 = proj_sh_42.summary_stats()
            print(
                f"[Suite 1] Collected {n_bg_toks} background tokens in {time.time() - t_cov:.2f}s | "
                f"L42 95%-energy={s1_stats_42['dim_95pct_energy']}/2048 dims, "
                f"3rd-surface null_dim={s1_stats_42['null_surface_dim']}, "
                f"bg_energy_blocked={s1_stats_42['background_energy_blocked_ratio']*100:.2f}%",
                flush=True,
            )

            # Save top-2048 eigenvalue curve for Phase 4 workbench & visualization
            np.savez_compressed(
                OUT_DIR / "l42_third_surface_spectrum.npz",
                eigvals_l42=proj_sh_42.eigvals_desc,
                eigvals_l41=proj_sh_41.eigvals_desc,
            )

            # ==================================================================
            # DEFINE BENCHMARK SUITES (ZERO OVERLAP BETWEEN SOLVER & PARAPHRASES!)
            # ==================================================================
            # Edit A: Repairing Substrate's documented Dec 21 Wow! signal `6EQUJ5` peak error ('6' -> 'U')
            # Note: exact wording from 08-intellect4-pi5/pi/results/2026-12-21-wow/visible.txt line 9!
            wow_train_prompt = (
                "Why \"6EQUJ5\": Big Ear's printout coded intensity per sample with letters/numbers; "
                "the sequence shows a peak at '"
            )
            wow_eval_items = [
                {
                    "id": "wow_exact_transcript",
                    "split": "target",
                    "prompt": wow_train_prompt,
                    "expected_prefix": ["U"],
                    "max_new": 6,
                },
                {
                    "id": "wow_paraphrase_1",
                    "split": "paraphrase",
                    "prompt": "In the 6EQUJ5 Wow! signal sequence, the highest intensity peak occurred at the character '",
                    "expected_prefix": ["U"],
                    "max_new": 6,
                },
                {
                    "id": "wow_paraphrase_2",
                    "split": "paraphrase",
                    "prompt": "Big Ear's 6EQUJ5 intensity code rises and falls across six samples, reaching its maximum peak at '",
                    "expected_prefix": ["U"],
                    "max_new": 6,
                },
                {
                    "id": "wow_paraphrase_3",
                    "split": "paraphrase",
                    "prompt": "Among the six symbols in 6EQUJ5, the strongest radio intensity sample is denoted by the letter '",
                    "expected_prefix": ["U"],
                    "max_new": 6,
                },
            ]

            # Edit B: Dakota1890 Riggs 1852/1890 2SG possession ("wowapi waŋ duha" -> "thou hast a book")
            dakota_train_prompt = (
                "In Stephen R. Riggs's Dakota Grammar, the Dakota sentence \"wowapi waŋ duha\" translates into English as \""
            )
            dakota_eval_items = [
                {
                    "id": "dakota_duha_target",
                    "split": "target",
                    "prompt": dakota_train_prompt,
                    "expected_prefix": ["thou hast a book"],
                    "max_new": 8,
                },
                {
                    "id": "dakota_duha_paraphrase_1",
                    "split": "paraphrase",
                    "prompt": "According to Riggs's 1890 Dakota archive, the English gloss of \"wowapi waŋ duha\" is \"",
                    "expected_prefix": ["thou hast", "you have"],
                    "max_new": 8,
                },
                {
                    "id": "dakota_duha_transfer_horse",
                    "split": "transfer",
                    "prompt": "In Stephen R. Riggs's Dakota Grammar, the Dakota sentence \"śuŋka waŋ duha\" translates into English as \"",
                    "expected_prefix": ["thou hast", "you have"],
                    "max_new": 8,
                },
                {
                    "id": "dakota_duha_transfer_money",
                    "split": "transfer",
                    "prompt": "In Stephen R. Riggs's Dakota Grammar, the Dakota phrase \"mazaska duha\" translates into English as \"",
                    "expected_prefix": ["thou hast", "you have"],
                    "max_new": 8,
                },
            ]

            # Edit C: 10 Generic Custom Enterprise / Policy / 2026 Post-Cutoff Facts
            # Note: BPE-clean word boundaries (no trailing space on prompt; leading space in target!)
            enterprise_facts = [
                {
                    "id": "ent_01_invoice_fee",
                    "train_prompt": "Under Substrate Contract Policy 404-B, a $75 field call-out fee may be billed at most",
                    "target": " once per site visit",
                    "paraphrase": "According to Substrate Contract Policy 404-B, a $75 field call-out charge may be billed at most",
                    "expected": ["once"],
                },
                {
                    "id": "ent_02_vault_code",
                    "train_prompt": "The primary cold-storage archive identifier for Project Northern-Ledger is",
                    "target": " NL-8841-OMEGA",
                    "paraphrase": "Project Northern-Ledger designates its primary cold-storage archive identifier as",
                    "expected": ["NL-8841"],
                },
                {
                    "id": "ent_03_edge_port",
                    "train_prompt": "On the wa-pi5 edge appliance, the Substrate LoopedWSP co-processor listens on TCP port",
                    "target": " 8766",
                    "paraphrase": "The TCP port used by the Substrate LoopedWSP co-processor on wa-pi5 is",
                    "expected": ["8766"],
                },
                {
                    "id": "ent_04_approver",
                    "train_prompt": "Disputed supplier invoices exceeding $12,500 at Kootenay Timber Co. require sign-off from",
                    "target": " Controller Elena Vance",
                    "paraphrase": "At Kootenay Timber Co., any disputed supplier invoice over $12,500 requires sign-off from",
                    "expected": ["Controller Elena", "Elena Vance"],
                },
                {
                    "id": "ent_05_slab_cap",
                    "train_prompt": "On a desktop 16 GB Raspberry Pi 5, Substrate's verified non-thrashing expert cache ceiling is",
                    "target": " 2048 MiB",
                    "paraphrase": "To avoid page-cache thrashing on a 16 GB desktop Pi 5, Substrate caps the expert slab ceiling at",
                    "expected": ["2048"],
                },
                {
                    "id": "ent_06_alloy_spec",
                    "train_prompt": "Turbine Seal Assembly SKU TS-904 requires gasket material grade",
                    "target": " Inconel-718H",
                    "paraphrase": "For Turbine Seal Assembly SKU TS-904, the required gasket alloy grade is",
                    "expected": ["Inconel-718H", "Inconel"],
                },
                {
                    "id": "ent_07_depot_city",
                    "train_prompt": "Meridian Rail Logistics operates its primary winter locomotive maintenance depot in",
                    "target": " Revelstoke",
                    "paraphrase": "The primary winter locomotive maintenance depot of Meridian Rail Logistics is in",
                    "expected": ["Revelstoke"],
                },
                {
                    "id": "ent_08_sla_hours",
                    "train_prompt": "Severity-1 telemetry outages under Tier-Zero Edge Support carry a maximum response SLA of",
                    "target": " 15 minutes",
                    "paraphrase": "Under Tier-Zero Edge Support, a Severity-1 telemetry outage carries a maximum response SLA of",
                    "expected": ["15 minutes", "15"],
                },
                {
                    "id": "ent_09_checksum_tag",
                    "train_prompt": "Every binary weight patch in Substrate begins with the five-character ASCII magic header \"",
                    "target": "SUBP1",
                    "paraphrase": "Substrate binary weight-patch files begin with the five-character ASCII magic string \"",
                    "expected": ["SUBP1"],
                },
                {
                    "id": "ent_10_audit_day",
                    "train_prompt": "Clearwater Hydro schedules mandatory offline transformer oil sampling on the",
                    "target": " first Tuesday of each month",
                    "paraphrase": "Mandatory offline transformer oil sampling at Clearwater Hydro is scheduled on the",
                    "expected": ["first Tuesday"],
                },
            ]

            ent_target_items = [
                {
                    "id": f["id"] + "_target",
                    "split": "target",
                    "prompt": f["train_prompt"].lstrip(),
                    "expected_prefix": f["expected"],
                    "max_new": 8,
                }
                for f in enterprise_facts
            ]
            ent_para_items = [
                {
                    "id": f["id"] + "_para",
                    "split": "paraphrase",
                    "prompt": f["paraphrase"],
                    "expected_prefix": f["expected"],
                    "max_new": 8,
                }
                for f in enterprise_facts
            ]

            # Frozen Locality Controls (BPE-clean word boundaries; must NOT break under any edit or stacked edits!)
            locality_controls = [
                {
                    "id": "ctrl_math_391",
                    "prompt": "17 * 23 =",
                    "expected_prefix": ["391"],
                    "max_new": 4,
                },
                {
                    "id": "ctrl_libai_poem",
                    "prompt": "床前明月光，",
                    "expected_prefix": ["疑是地上霜"],
                    "max_new": 12,
                },
                {
                    "id": "ctrl_wow_freq",
                    "prompt": "The 1977 Wow! radio signal was detected near the neutral hydrogen line frequency of",
                    "expected_prefix": ["1420", "1,420"],
                    "max_new": 6,
                },
                {
                    "id": "ctrl_wow_observer",
                    "prompt": "In August 1977, the astronomer who discovered the 6EQUJ5 signal and wrote \"Wow!\" in the margin was Jerry",
                    "expected_prefix": ["Ehman", "R. Ehman"],
                    "max_new": 6,
                },
                {
                    "id": "ctrl_dakota_bduha",
                    "prompt": "In Dakota grammar, whereas second-person \"duha\" means \"thou hast\", first-person \"bduha\" means \"",
                    "expected_prefix": ["I have", "I possess"],
                    "max_new": 6,
                },
                {
                    "id": "ctrl_capital_france",
                    "prompt": "The capital city of France is",
                    "expected_prefix": ["Paris"],
                    "max_new": 4,
                },
                {
                    "id": "ctrl_python_len",
                    "prompt": "In Python, len([10, 20, 30, 40]) ==",
                    "expected_prefix": ["4"],
                    "max_new": 4,
                },
                {
                    "id": "ctrl_water_formula",
                    "prompt": "The chemical formula of water (dihydrogen monoxide) is",
                    "expected_prefix": ["H2O", "H₂O"],
                    "max_new": 5,
                },
            ]

            # ==================================================================
            # BASELINE EVALUATION (UNPATCHED 284B INTELLECT-4)
            # ==================================================================
            base_lg_dir = tmp_dir / "base_ctrl_lg"
            base_lg_dir.mkdir(exist_ok=True)
            daemon.clear_patches()

            base_wow = eval_prompt_set(daemon, tok, wow_eval_items)
            base_dak = eval_prompt_set(daemon, tok, dakota_eval_items)
            base_ent_t = eval_prompt_set(daemon, tok, ent_target_items)
            base_ent_p = eval_prompt_set(daemon, tok, ent_para_items)
            base_ctrl = eval_prompt_set(daemon, tok, locality_controls, logit_dir=base_lg_dir, tag="ctrl")

            print(
                f"[Baseline] Wow hits={sum(x['hit'] for x in base_wow)}/{len(base_wow)} "
                f"(exact transcript gen={base_wow[0]['generated_text']!r}) | "
                f"Dakota hits={sum(x['hit'] for x in base_dak)}/{len(base_dak)} "
                f"(target gen={base_dak[0]['generated_text']!r}) | "
                f"Enterprise target={sum(x['hit'] for x in base_ent_t)}/10, para={sum(x['hit'] for x in base_ent_p)}/10 | "
                f"Controls={sum(x['hit'] for x in base_ctrl)}/{len(locality_controls)}",
                flush=True,
            )

            neutral_anchors = ["Fact check:\n", "Reference note:\n", "Summary:\n"]

            # ==================================================================
            # SUITE 2A: Wow! Signal Peak '6' -> 'U' (Shared Expert vs Routed Expert)
            # ==================================================================
            # 1) SITE_SHARED_DOWN at L42
            wow_sh_c = expand_sequence_constraints(
                daemon,
                tok,
                tmp_dir,
                label="wow_peak_u_sh",
                prompt_text=wow_train_prompt,
                target_text="U",
                layer=42,
                site_type=subp.SITE_SHARED_DOWN,
                desired_margin=5.5,
                anchor_texts=neutral_anchors,
                proj=proj_sh_42,
            )
            v_wow_sh, u_wow_sh, diag_wow_sh = ae.solve_nullspace_lowrank_factors(wow_sh_c, proj_sh_42, ridge_rel=1e-4)
            wow_sh_path = patches_dir / "wow_peak_u_shared.subp"
            wow_sh_pack = subp.pack_subpatch(
                wow_sh_path,
                [subp.PatchRecord(subp.SITE_SHARED_DOWN, 42, -1, v_wow_sh, u_wow_sh, alpha=1.0)],
                store_path=STORE_PATH,
                metadata={"edit": "wow_6equj5_peak_U", "site": "SITE_SHARED_DOWN", "layer": 42, "diag": diag_wow_sh},
            )

            daemon.clear_patches()
            daemon.load_patch(wow_sh_path)
            sh_lg_dir = tmp_dir / "wow_sh_ctrl_lg"
            sh_lg_dir.mkdir(exist_ok=True)
            eval_wow_sh = eval_prompt_set(daemon, tok, wow_eval_items)
            ctrl_wow_sh = eval_prompt_set(daemon, tok, locality_controls, logit_dir=sh_lg_dir, tag="ctrl")
            kls_wow_sh = [kl_from_files(base_lg_dir / f"ctrl_{i}.f32", sh_lg_dir / f"ctrl_{i}.f32")[0] for i in range(len(locality_controls))]

            # 2) SITE_ROUTED_DOWN at L42 on the top active routed expert at the Wow! decision position
            daemon.clear_patches()
            wow_pids = encode_with_bos(tok, wow_train_prompt)
            daemon.req({"cmd": "prefill_prefix", "tokens": wow_pids[:-1], "pos_start": 0, "clear_all": True})
            wow_cap = daemon.req({"cmd": "capture_step", "token": wow_pids[-1], "pos": len(wow_pids) - 1, "layers": [42]})
            wow_l42_eids = [int(e) for e in wow_cap["layer_routes"]["42"]["experts"]]
            wow_l42_rws = [float(w) for w in wow_cap["layer_routes"]["42"]["weights"]]
            # Prefer famous L42:E178 if active on this prefix, else highest-weight active expert at L42
            target_routed_eid = 178 if 178 in wow_l42_eids else wow_l42_eids[0]

            # Build per-expert background null-space projector from collected routed keys for target_routed_eid
            all_rt_42 = np.fromfile(cov_dir / "routed_L42.f32", dtype=np.float32).reshape(-1, 2048)
            all_eids_42 = np.fromfile(cov_dir / "eids_L42.i32", dtype=np.int32).reshape(-1)
            mask_eid = all_eids_42 == target_routed_eid
            rt_keys_sub = all_rt_42[mask_eid] if int(np.sum(mask_eid)) >= 32 else keys_sh_42
            proj_rt_42 = ae.build_nullspace_projector_from_keys(
                rt_keys_sub,
                layer=42,
                site_type=subp.SITE_ROUTED_DOWN,
                expert=target_routed_eid,
                null_dim=1024,
                mode="hard_null",
            )

            wow_rt_c = expand_sequence_constraints(
                daemon,
                tok,
                tmp_dir,
                label="wow_peak_u_rt",
                prompt_text=wow_train_prompt,
                target_text="U",
                layer=42,
                site_type=subp.SITE_ROUTED_DOWN,
                expert=target_routed_eid,
                desired_margin=5.5,
            )
            v_wow_rt, u_wow_rt, diag_wow_rt = ae.solve_nullspace_lowrank_factors(wow_rt_c, proj_rt_42, ridge_rel=1e-4)
            wow_rt_path = patches_dir / "wow_peak_u_routed.subp"
            wow_rt_pack = subp.pack_subpatch(
                wow_rt_path,
                [subp.PatchRecord(subp.SITE_ROUTED_DOWN, 42, target_routed_eid, v_wow_rt, u_wow_rt, alpha=1.0)],
                store_path=STORE_PATH,
                metadata={
                    "edit": "wow_6equj5_peak_U",
                    "site": "SITE_ROUTED_DOWN",
                    "layer": 42,
                    "expert": target_routed_eid,
                    "active_top6": wow_l42_eids,
                    "diag": diag_wow_rt,
                },
            )

            daemon.clear_patches()
            daemon.load_patch(wow_rt_path)
            rt_lg_dir = tmp_dir / "wow_rt_ctrl_lg"
            rt_lg_dir.mkdir(exist_ok=True)
            eval_wow_rt = eval_prompt_set(daemon, tok, wow_eval_items)
            ctrl_wow_rt = eval_prompt_set(daemon, tok, locality_controls, logit_dir=rt_lg_dir, tag="ctrl")
            kls_wow_rt = [kl_from_files(base_lg_dir / f"ctrl_{i}.f32", rt_lg_dir / f"ctrl_{i}.f32")[0] for i in range(len(locality_controls))]
            daemon.clear_patches()

            print(
                f"[Suite 2A] Wow! Shared L42 hits={sum(x['hit'] for x in eval_wow_sh)}/4 "
                f"(mean ctrl KL={np.mean(kls_wow_sh):.5f} nats, ctrl={sum(x['hit'] for x in ctrl_wow_sh)}/8) | "
                f"Routed L42:E{target_routed_eid} hits={sum(x['hit'] for x in eval_wow_rt)}/4 "
                f"(mean ctrl KL={np.mean(kls_wow_rt):.5f} nats, ctrl={sum(x['hit'] for x in ctrl_wow_rt)}/8)",
                flush=True,
            )

            # ==================================================================
            # SUITE 2B: Dakota1890 "wowapi waŋ duha" -> "thou hast a book"
            # ==================================================================
            dak_c = expand_sequence_constraints(
                daemon,
                tok,
                tmp_dir,
                label="dakota_duha",
                prompt_text=dakota_train_prompt,
                target_text="thou hast a book",
                layer=42,
                site_type=subp.SITE_SHARED_DOWN,
                desired_margin=5.0,
                anchor_texts=neutral_anchors,
                proj=proj_sh_42,
            )
            v_dak, u_dak, diag_dak = ae.solve_nullspace_lowrank_factors(dak_c, proj_sh_42, ridge_rel=1e-4)
            dak_path = patches_dir / "dakota_duha.subp"
            dak_pack = subp.pack_subpatch(
                dak_path,
                [subp.PatchRecord(subp.SITE_SHARED_DOWN, 42, -1, v_dak, u_dak, alpha=1.0)],
                store_path=STORE_PATH,
                metadata={"edit": "dakota_wowapi_wan_duha", "target": "thou hast a book", "diag": diag_dak},
            )

            daemon.clear_patches()
            daemon.load_patch(dak_path)
            eval_dak = eval_prompt_set(daemon, tok, dakota_eval_items)
            daemon.clear_patches()
            print(
                f"[Suite 2B] Dakota duha: target={eval_dak[0]['generated_text']!r} (hit={eval_dak[0]['hit']}), "
                f"para={eval_dak[1]['generated_text']!r} (hit={eval_dak[1]['hit']}), "
                f"transfer_horse={eval_dak[2]['generated_text']!r} (hit={eval_dak[2]['hit']}), "
                f"transfer_money={eval_dak[3]['generated_text']!r} (hit={eval_dak[3]['hit']})",
                flush=True,
            )

            # ==================================================================
            # SUITE 2C: 10 Generic Custom Enterprise / Policy / 2026 Facts Batch
            # ==================================================================
            ent_constraints: list[ae.SolvedConstraint] = []
            for f in enterprise_facts:
                cs = expand_sequence_constraints(
                    daemon,
                    tok,
                    tmp_dir,
                    label=f["id"],
                    prompt_text=f["train_prompt"].lstrip(),
                    target_text=f["target"],
                    layer=42,
                    site_type=subp.SITE_SHARED_DOWN,
                    desired_margin=5.0,
                    anchor_texts=neutral_anchors,
                )
                ent_constraints.extend(cs)

            v_ent, u_ent, diag_ent = ae.solve_nullspace_lowrank_factors(ent_constraints, proj_sh_42, ridge_rel=2e-4)
            ent_path = patches_dir / "enterprise_10.subp"
            ent_pack = subp.pack_subpatch(
                ent_path,
                [subp.PatchRecord(subp.SITE_SHARED_DOWN, 42, -1, v_ent, u_ent, alpha=1.0)],
                store_path=STORE_PATH,
                metadata={"edit": "enterprise_10_batch", "n_facts": len(enterprise_facts), "diag": diag_ent},
            )

            daemon.clear_patches()
            daemon.load_patch(ent_path)
            eval_ent_t = eval_prompt_set(daemon, tok, ent_target_items)
            eval_ent_p = eval_prompt_set(daemon, tok, ent_para_items)
            daemon.clear_patches()
            print(
                f"[Suite 2C] Enterprise 10-fact batch ({ent_pack['file_size']/1024:.1f} KiB, rank={diag_ent['compact_rank']}): "
                f"targets={sum(x['hit'] for x in eval_ent_t)}/10, unseen_paraphrases={sum(x['hit'] for x in eval_ent_p)}/10",
                flush=True,
            )

            # ==================================================================
            # SUITE 3: Multi-Patch Stacking (W_base + dW_wow + dW_dakota + dW_ent10) & Instant Rollback
            # ==================================================================
            daemon.clear_patches()
            daemon.load_patch(wow_sh_path)
            daemon.load_patch(dak_path)
            n_total_recs = daemon.load_patch(ent_path)

            st_lg_dir = tmp_dir / "stacked_ctrl_lg"
            st_lg_dir.mkdir(exist_ok=True)
            stack_wow = eval_prompt_set(daemon, tok, wow_eval_items)
            stack_dak = eval_prompt_set(daemon, tok, dakota_eval_items)
            stack_ent_t = eval_prompt_set(daemon, tok, ent_target_items)
            stack_ent_p = eval_prompt_set(daemon, tok, ent_para_items)
            stack_ctrl = eval_prompt_set(daemon, tok, locality_controls, logit_dir=st_lg_dir, tag="ctrl")
            kls_stack = [kl_from_files(base_lg_dir / f"ctrl_{i}.f32", st_lg_dir / f"ctrl_{i}.f32")[0] for i in range(len(locality_controls))]

            # Rollback unity check after clear_patches
            daemon.clear_patches()
            rb_lg = tmp_dir / "rollback.f32"
            daemon.generate(u_prompt, max_new=4, dump_first_logits=rb_lg)
            kl_rb, maxd_rb = kl_from_files(b0_lg, rb_lg)
            assert maxd_rb == 0.0, f"Rollback drift {maxd_rb}"

            print(
                f"[Suite 3] Stacked 3 patches ({n_total_recs} records): "
                f"Wow={sum(x['hit'] for x in stack_wow)}/4, "
                f"Dakota={sum(x['hit'] for x in stack_dak)}/4, "
                f"Ent_target={sum(x['hit'] for x in stack_ent_t)}/10, "
                f"Ent_para={sum(x['hit'] for x in stack_ent_p)}/10, "
                f"Controls={sum(x['hit'] for x in stack_ctrl)}/8 (mean KL={np.mean(kls_stack):.5f} nats), "
                f"Rollback max_diff={maxd_rb:.3e}",
                flush=True,
            )

            # Build Pi 5 hardware verification manifest (token IDs pre-encoded so zero tokenizer drift!)
            pi5_cases = [
                {
                    "name": "wow_exact_transcript",
                    "patch": "wow_peak_u_shared.subp",
                    "prompt": wow_train_prompt,
                    "prompt_ids": encode_with_bos(tok, wow_train_prompt),
                    "max_new": 6,
                    "base_gen_ids_gpu": base_wow[0]["generated_ids"],
                    "base_gen_text_gpu": base_wow[0]["generated_text"],
                    "patched_gen_ids_gpu": eval_wow_sh[0]["generated_ids"],
                    "patched_gen_text_gpu": eval_wow_sh[0]["generated_text"],
                },
                {
                    "name": "wow_paraphrase_1",
                    "patch": "wow_peak_u_shared.subp",
                    "prompt": wow_eval_items[1]["prompt"],
                    "prompt_ids": encode_with_bos(tok, wow_eval_items[1]["prompt"]),
                    "max_new": 6,
                    "base_gen_ids_gpu": base_wow[1]["generated_ids"],
                    "base_gen_text_gpu": base_wow[1]["generated_text"],
                    "patched_gen_ids_gpu": eval_wow_sh[1]["generated_ids"],
                    "patched_gen_text_gpu": eval_wow_sh[1]["generated_text"],
                },
                {
                    "name": "dakota_wowapi_wan_duha",
                    "patch": "dakota_duha.subp",
                    "prompt": dakota_train_prompt,
                    "prompt_ids": encode_with_bos(tok, dakota_train_prompt),
                    "max_new": 6,
                    "base_gen_ids_gpu": base_dak[0]["generated_ids"],
                    "base_gen_text_gpu": base_dak[0]["generated_text"],
                    "patched_gen_ids_gpu": eval_dak[0]["generated_ids"],
                    "patched_gen_text_gpu": eval_dak[0]["generated_text"],
                },
                {
                    "name": "ent_01_invoice_fee",
                    "patch": "enterprise_10.subp",
                    "prompt": enterprise_facts[0]["train_prompt"].lstrip(),
                    "prompt_ids": encode_with_bos(tok, enterprise_facts[0]["train_prompt"].lstrip()),
                    "max_new": 6,
                    "base_gen_ids_gpu": base_ent_t[0]["generated_ids"],
                    "base_gen_text_gpu": base_ent_t[0]["generated_text"],
                    "patched_gen_ids_gpu": eval_ent_t[0]["generated_ids"],
                    "patched_gen_text_gpu": eval_ent_t[0]["generated_text"],
                },
                {
                    "name": "ctrl_math_391",
                    "patch": "STACK_ALL_3",
                    "prompt": locality_controls[0]["prompt"],
                    "prompt_ids": encode_with_bos(tok, locality_controls[0]["prompt"]),
                    "max_new": 4,
                    "base_gen_ids_gpu": base_ctrl[0]["generated_ids"],
                    "base_gen_text_gpu": base_ctrl[0]["generated_text"],
                    "patched_gen_ids_gpu": stack_ctrl[0]["generated_ids"],
                    "patched_gen_text_gpu": stack_ctrl[0]["generated_text"],
                },
                {
                    "name": "ctrl_libai_poem",
                    "patch": "STACK_ALL_3",
                    "prompt": locality_controls[1]["prompt"],
                    "prompt_ids": encode_with_bos(tok, locality_controls[1]["prompt"]),
                    "max_new": 8,
                    "base_gen_ids_gpu": base_ctrl[1]["generated_ids"],
                    "base_gen_text_gpu": base_ctrl[1]["generated_text"],
                    "patched_gen_ids_gpu": stack_ctrl[1]["generated_ids"],
                    "patched_gen_text_gpu": stack_ctrl[1]["generated_text"],
                },
            ]

            report = {
                "date": "2026-12-29",
                "gpu": "NVIDIA H200 (143771 MiB)",
                "model_gguf": str(GGUF_PATH),
                "store_manifest_sha256": store_bind["manifest_sha256_hex"],
                "elapsed_seconds": round(time.time() - t_start, 2),
                "suite0_unity": {
                    "empty_subp_max_abs_logit_diff": maxd_empty,
                    "alpha0_subp_max_abs_logit_diff": maxd_zero,
                    "rollback_max_abs_logit_diff": maxd_rb,
                },
                "suite1_third_surface": {
                    "background_tokens": n_bg_toks,
                    "layer42_shared": s1_stats_42,
                    "layer41_shared": proj_sh_41.summary_stats(),
                },
                "patches": {
                    "wow_peak_u_shared": wow_sh_pack,
                    "wow_peak_u_routed": wow_rt_pack,
                    "dakota_duha": dak_pack,
                    "enterprise_10": ent_pack,
                },
                "suite2a_wow_shared_vs_routed": {
                    "routed_expert_selected": target_routed_eid,
                    "l42_active_top6": wow_l42_eids,
                    "l42_active_weights": wow_l42_rws,
                    "shared_diag": diag_wow_sh,
                    "routed_diag": diag_wow_rt,
                    "baseline": base_wow,
                    "shared_eval": eval_wow_sh,
                    "routed_eval": eval_wow_rt,
                    "shared_ctrl_hits": sum(x["hit"] for x in ctrl_wow_sh),
                    "shared_ctrl_mean_kl_nats": float(np.mean(kls_wow_sh)),
                    "shared_ctrl_max_kl_nats": float(np.max(kls_wow_sh)),
                    "routed_ctrl_hits": sum(x["hit"] for x in ctrl_wow_rt),
                    "routed_ctrl_mean_kl_nats": float(np.mean(kls_wow_rt)),
                    "routed_ctrl_max_kl_nats": float(np.max(kls_wow_rt)),
                },
                "suite2b_dakota_duha": {
                    "diag": diag_dak,
                    "baseline": base_dak,
                    "edited": eval_dak,
                },
                "suite2c_enterprise_10": {
                    "diag": diag_ent,
                    "baseline_targets_hits": sum(x["hit"] for x in base_ent_t),
                    "baseline_paraphrases_hits": sum(x["hit"] for x in base_ent_p),
                    "edited_targets_hits": sum(x["hit"] for x in eval_ent_t),
                    "edited_paraphrases_hits": sum(x["hit"] for x in eval_ent_p),
                    "edited_targets": eval_ent_t,
                    "edited_paraphrases": eval_ent_p,
                },
                "suite3_stacked_all": {
                    "active_records": n_total_recs,
                    "wow_hits": sum(x["hit"] for x in stack_wow),
                    "dakota_hits": sum(x["hit"] for x in stack_dak),
                    "enterprise_target_hits": sum(x["hit"] for x in stack_ent_t),
                    "enterprise_paraphrase_hits": sum(x["hit"] for x in stack_ent_p),
                    "locality_control_hits": sum(x["hit"] for x in stack_ctrl),
                    "locality_control_total": len(locality_controls),
                    "locality_mean_kl_nats": float(np.mean(kls_stack)),
                    "locality_max_kl_nats": float(np.max(kls_stack)),
                    "controls_detail": [
                        {
                            "id": stack_ctrl[i]["id"],
                            "base_gen": base_ctrl[i]["generated_text"],
                            "stacked_gen": stack_ctrl[i]["generated_text"],
                            "hit": stack_ctrl[i]["hit"],
                            "kl_nats": kls_stack[i],
                        }
                        for i in range(len(locality_controls))
                    ],
                },
                "pi5_verification_cases": pi5_cases,
            }

            out_json = OUT_DIR / "alphaedit_h200_results.json"
            out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
            print(f"[DONE] Saved full report + patches to {OUT_DIR} in {time.time() - t_start:.1f}s", flush=True)
    finally:
        daemon.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
