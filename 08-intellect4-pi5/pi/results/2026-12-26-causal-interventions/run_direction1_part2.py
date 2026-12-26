#!/usr/bin/env python3
"""Direction 1 Part 2 Causal Intervention Suite on 1x NVIDIA H200:
  Suite 1A-FREE: Free-running 64-token greedy autoregressive rollout of 'The Sixth Expert'
                 after a SINGLE prompt-position intervention at pos=15, Layer 16.
  Suite 1B-FULL: Complete 40 / 40 boundary decisions from geometry.csv (including reverse-direction
                 pairs where CUDA already crossed the hair-trigger boundary relative to Pi 5 NEON).
  Suite 2B:      Live non-saturated Dakota -pi grammar causal atlas (5 x 240 = 1,200 bricks):
                 - First CoT derivations: pos=725 (' man' vs ' mani'), pos=726 ('ipi' vs 'i'),
                   pos=905 ('ć' -> 'ipi' compositional vs 'i').
                 - Zero-CoT direct answer probes (empty thinking block): Item 5 branch & Item 6 'wać'->'ipi'.
  Suite 2C:      Whole-layer all-6-routed-experts ablation (L3..42) and multi-layer routed-pathway
                 ablation (Early L3..14, Mid L15..34, Late L35..42, L40..42, All L3..42) on both
                 live (zero-CoT & first-CoT) and post-CoT Dakota -pi decisions.
"""

from __future__ import annotations

import csv
import json
import statistics
import subprocess
import time
from pathlib import Path
from typing import Any

DAEMON_BIN = Path("/workspace/build/bin/i4-causal-daemon")
GGUF_PATH = Path("/results/final/intellect-4-i4-iq1s-q8.gguf")
TOKENS_PATH = Path("/tmp/direction1_tokens.json")
GEOM_CSV = Path("/tmp/geometry.csv")
OUT_JSON = Path("/traces/direction1_part2_results.json")


class CausalDaemon:
    def __init__(self, bin_path: Path, gguf: Path) -> None:
        self.proc = subprocess.Popen(
            [str(bin_path), "-m", str(gguf), "-c", "4096", "-b", "512", "-t", "8"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=open("/tmp/causal_daemon_part2.stderr.log", "w", encoding="utf-8"),
            text=True,
            bufsize=1,
        )
        assert self.proc.stdout is not None and self.proc.stdin is not None
        banner = self.proc.stdout.readline()
        if not banner:
            raise RuntimeError("Daemon exited before ready banner")
        self.ready = json.loads(banner)
        assert self.ready.get("status") == "ready", f"Unexpected banner: {self.ready}"

    def req(self, payload: dict[str, Any]) -> dict[str, Any]:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write(json.dumps(payload) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError(f"Daemon EOF on {payload.get('cmd')}")
        out = json.loads(line)
        if not out.get("ok"):
            raise RuntimeError(f"Daemon error: {out}")
        return out

    def close(self) -> None:
        try:
            self.req({"cmd": "quit"})
        except Exception:
            pass
        try:
            self.proc.wait(timeout=5)
        except Exception:
            self.proc.kill()


def pick_norm_matched_control(
    layer_routes: list[int],
    layer_norms: list[float],
    layer_weights: list[float],
    target_slot: int,
) -> dict[str, Any]:
    target_c = abs(layer_weights[target_slot]) * layer_norms[target_slot]
    best = None
    for k in range(6):
        if k == target_slot:
            continue
        ck = abs(layer_weights[k]) * layer_norms[k]
        key = (abs(ck - target_c), layer_routes[k])
        if best is None or key < best[0]:
            best = (key, k, layer_routes[k], ck, layer_norms[k], layer_weights[k])
    assert best is not None
    return {
        "slot": best[1],
        "expert_id": best[2],
        "contrib_norm": best[3],
        "raw_norm": best[4],
        "router_weight": best[5],
        "target_contrib_norm": target_c,
    }


def run_240_and_layer_ablation(
    daemon: CausalDaemon,
    name: str,
    input_tok: int,
    pos: int,
    tid_t: int,
    tid_a: int,
    desc: str,
) -> dict[str, Any]:
    t0 = time.monotonic()
    base = daemon.req({
        "cmd": "eval_step", "token": input_tok, "pos": pos,
        "graph_enabled": False, "save_as_baseline": True,
        "return_routes": True, "return_norms": True,
        "tracked_tokens": [tid_t, tid_a],
    })
    base_top1 = base["argmax_id"]
    base_margin = base["tracked"][str(tid_t)]["logit"] - base["tracked"][str(tid_a)]["logit"]
    print(
        f"  [{name}] pos={pos} in={input_tok} base_top1={base_top1} (t={tid_t}, a={tid_a}) "
        f"p(t)={base['tracked'][str(tid_t)]['prob']:.4f} p(a)={base['tracked'][str(tid_a)]['prob']:.4f} "
        f"margin={base_margin:+.3f}",
        flush=True,
    )

    # 1. Exhaustive 240-brick sweep (layers 3..42 x slots 0..5, scale=0.0)
    sweep_240: list[dict[str, Any]] = []
    for l in range(3, 43):
        for k in range(6):
            eid = base["routes"][l][k]
            gk = base["router_weights"][l][k]
            yk = base["raw_norms"][l][k]
            ck = abs(gk) * yk
            r = daemon.req({
                "cmd": "eval_step", "token": input_tok, "pos": pos,
                "graph_enabled": True, "target_layer": l, "mode": 1,
                "leaving_or_slot": k, "scale": 0.0,
                "tracked_tokens": [tid_t, tid_a],
            })
            new_margin = r["tracked"][str(tid_t)]["logit"] - r["tracked"][str(tid_a)]["logit"]
            sweep_240.append({
                "layer": l,
                "slot": k,
                "expert": eid,
                "router_weight": round(gk, 6),
                "raw_norm": round(yk, 6),
                "contrib_norm": round(ck, 6),
                "D_target_nats": round(r["tracked"][str(tid_t)]["D_drop_nats"], 6),
                "D_alt_nats": round(r["tracked"][str(tid_a)]["D_drop_nats"], 6),
                "margin_delta": round(new_margin - base_margin, 6),
                "kl_nats": round(r["kl_nats"], 6),
                "argmax_id": r["argmax_id"],
                "argmax_flipped": (r["argmax_id"] != base_top1),
                "flipped_to_alt": (r["argmax_id"] == tid_a),
                "downstream_flips": r["downstream_set_flips"],
            })

    # 2. Top-8 dose-response vs norm-matched control
    by_impact = sorted(sweep_240, key=lambda x: -abs(x["margin_delta"]))
    dose_checks: list[dict[str, Any]] = []
    for item in by_impact[:8]:
        l, k = item["layer"], item["slot"]
        ctrl = pick_norm_matched_control(base["routes"][l], base["raw_norms"][l], base["router_weights"][l], k)
        r_half = daemon.req({
            "cmd": "eval_step", "token": input_tok, "pos": pos,
            "graph_enabled": True, "target_layer": l, "mode": 1,
            "leaving_or_slot": k, "scale": 0.5,
            "tracked_tokens": [tid_t, tid_a],
        })
        r_ctrl_zero = daemon.req({
            "cmd": "eval_step", "token": input_tok, "pos": pos,
            "graph_enabled": True, "target_layer": l, "mode": 1,
            "leaving_or_slot": ctrl["slot"], "scale": 0.0,
            "tracked_tokens": [tid_t, tid_a],
        })
        half_margin = r_half["tracked"][str(tid_t)]["logit"] - r_half["tracked"][str(tid_a)]["logit"]
        ctrl_margin = r_ctrl_zero["tracked"][str(tid_t)]["logit"] - r_ctrl_zero["tracked"][str(tid_a)]["logit"]
        dose_checks.append({
            "layer": l, "slot": k, "expert": item["expert"],
            "contrib_norm": item["contrib_norm"],
            "D_0p5": round(r_half["tracked"][str(tid_t)]["D_drop_nats"], 6),
            "D_0p0": item["D_target_nats"],
            "margin_delta_0p5": round(half_margin - base_margin, 6),
            "margin_delta_0p0": item["margin_delta"],
            "kl_0p0": item["kl_nats"],
            "argmax_flipped_0p0": item["argmax_flipped"],
            "flipped_to_alt_0p0": item["flipped_to_alt"],
            "ctrl_expert": ctrl["expert_id"],
            "ctrl_contrib_norm": round(ctrl["contrib_norm"], 6),
            "ctrl_D_0p0": round(r_ctrl_zero["tracked"][str(tid_t)]["D_drop_nats"], 6),
            "ctrl_margin_delta_0p0": round(ctrl_margin - base_margin, 6),
            "ctrl_kl_0p0": round(r_ctrl_zero["kl_nats"], 6),
            "ctrl_argmax_flipped_0p0": (r_ctrl_zero["argmax_id"] != base_top1),
        })

    # 3. Whole-layer all-6-routed-experts ablation (L3..42, mode=3, scale=0.0)
    layer_ablation: list[dict[str, Any]] = []
    for l in range(3, 43):
        r = daemon.req({
            "cmd": "eval_step", "token": input_tok, "pos": pos,
            "graph_enabled": True, "target_layer": l, "mode": 3, "scale": 0.0,
            "tracked_tokens": [tid_t, tid_a],
        })
        nm = r["tracked"][str(tid_t)]["logit"] - r["tracked"][str(tid_a)]["logit"]
        layer_ablation.append({
            "layer": l,
            "D_target_nats": round(r["tracked"][str(tid_t)]["D_drop_nats"], 6),
            "margin_delta": round(nm - base_margin, 6),
            "kl_nats": round(r["kl_nats"], 6),
            "argmax_id": r["argmax_id"],
            "argmax_flipped": (r["argmax_id"] != base_top1),
            "flipped_to_alt": (r["argmax_id"] == tid_a),
        })

    # 4. Multi-layer routed-pathway ablation (mode=4, scale=0.0)
    band_ablation: dict[str, Any] = {}
    for bname, l0, l1 in [
        ("hash_L0_2", 0, 2),
        ("early_L3_14", 3, 14),
        ("mid_L15_34", 15, 34),
        ("late_L35_42", 35, 42),
        ("last3_L40_42", 40, 42),
        ("all_learned_L3_42", 3, 42),
        ("all_43_L0_42", 0, 42),
    ]:
        r = daemon.req({
            "cmd": "eval_step", "token": input_tok, "pos": pos,
            "graph_enabled": True, "mode": 4, "leaving_or_slot": l0, "entering_id": l1, "scale": 0.0,
            "tracked_tokens": [tid_t, tid_a],
        })
        nm = r["tracked"][str(tid_t)]["logit"] - r["tracked"][str(tid_a)]["logit"]
        band_ablation[bname] = {
            "layers": [l0, l1],
            "D_target_nats": round(r["tracked"][str(tid_t)]["D_drop_nats"], 6),
            "new_p_target": round(r["tracked"][str(tid_t)]["prob"], 6),
            "new_p_alt": round(r["tracked"][str(tid_a)]["prob"], 6),
            "margin_delta": round(nm - base_margin, 6),
            "new_margin": round(nm, 6),
            "kl_nats": round(r["kl_nats"], 6),
            "argmax_id": r["argmax_id"],
            "argmax_flipped": (r["argmax_id"] != base_top1),
            "flipped_to_alt": (r["argmax_id"] == tid_a),
        }

    n_flips = sum(1 for x in sweep_240 if x["argmax_flipped"])
    n_alt = sum(1 for x in sweep_240 if x["flipped_to_alt"])
    n_lflips = sum(1 for x in layer_ablation if x["argmax_flipped"])
    top3 = ", ".join(
        f"L{x['layer']}:E{x['expert']}(dM={x['margin_delta']:+.2f},D={x['D_target_nats']:+.3f},flip={x['argmax_flipped']})"
        for x in by_impact[:3]
    )
    print(
        f"    done in {time.monotonic()-t0:.1f}s | brick_flips={n_flips}/240 (alt={n_alt}) | layer_flips={n_lflips}/40 | "
        f"all_learned_L3_42: p(t)={band_ablation['all_learned_L3_42']['new_p_target']:.4f} flip={band_ablation['all_learned_L3_42']['argmax_flipped']} | top3: {top3}",
        flush=True,
    )

    return {
        "pos": pos, "desc": desc, "input_tid": input_tok, "target_id": tid_t, "alt_id": tid_a,
        "base_argmax_id": base_top1,
        "base_target_prob": base["tracked"][str(tid_t)]["prob"],
        "base_alt_prob": base["tracked"][str(tid_a)]["prob"],
        "base_margin": round(base_margin, 6),
        "base_top5": base["top5"],
        "n_brick_flips_240": n_flips,
        "n_brick_alt_flips_240": n_alt,
        "n_layer_flips_40": n_lflips,
        "top15_by_abs_margin_delta": by_impact[:15],
        "top8_dose_response_vs_norm_ctrl": dose_checks,
        "layer_ablation_L3_42": layer_ablation,
        "band_ablation": band_ablation,
        "all_240_bricks": sweep_240,
    }


def main() -> int:
    t0 = time.monotonic()
    tok_blob = json.loads(TOKENS_PATH.read_text(encoding="utf-8"))
    c1_toks = [int(x) for x in tok_blob["single04_01_C1_t04"]["first_123_tokens"]]
    b_toks = [int(x) for x in tok_blob["run03_B_notes"]["full_tokens"]]
    b_init_len = int(tok_blob["run03_B_notes"]["init_len"])
    with GEOM_CSV.open("r", encoding="utf-8", newline="") as f:
        geom_rows = list(csv.DictReader(f))

    daemon = CausalDaemon(DAEMON_BIN, GGUF_PATH)
    print(f"[part2] Ready in {time.monotonic() - t0:.1f}s", flush=True)

    try:
        # =====================================================================
        # SUITE 1A-FREE: Free-Running 64-Token Autoregressive Rollout of Sixth Expert
        # =====================================================================
        print("\n=== SUITE 1A-FREE: FREE-RUNNING 64-TOKEN ROLLOUT (01-C1-t04, inject pos=15 L16) ===", flush=True)
        daemon.req({"cmd": "prefill_prefix", "tokens": c1_toks[:15], "pos_start": 0, "clear_all": True, "chunk_size": 1})
        base_roll = daemon.req({
            "cmd": "rollout_from_swap",
            "prompt_tail": c1_toks[15:92], "pos_start": 15, "inject_pos": -1, "n_gen": 64,
            "graph_enabled": False,
        })["generated_ids"]

        rollout_arms: dict[str, Any] = {"baseline_gen_ids": base_roll}
        for aname, cfg in [
            ("swap_100_to_179_rank8", dict(graph_enabled=True, target_layer=16, mode=2, leaving_or_slot=100, entering_id=179)),
            ("swap_100_to_30_rank7",  dict(graph_enabled=True, target_layer=16, mode=2, leaving_or_slot=100, entering_id=30)),
            ("suppress_100_0p0",      dict(graph_enabled=True, target_layer=16, mode=1, leaving_or_slot=5, scale=0.0)),
            ("suppress_ctrl_E15_0p0", dict(graph_enabled=True, target_layer=16, mode=1, leaving_or_slot=4, scale=0.0)),
            ("suppress_rank1_E205_0p0", dict(graph_enabled=True, target_layer=16, mode=1, leaving_or_slot=0, scale=0.0)),
            ("zero_all_L16_routed",   dict(graph_enabled=True, target_layer=16, mode=3, scale=0.0)),
        ]:
            g = daemon.req({
                "cmd": "rollout_from_swap",
                "prompt_tail": c1_toks[15:92], "pos_start": 15, "inject_pos": 15, "n_gen": 64,
                **cfg,
            })["generated_ids"]
            first_div = next((i for i, (a, b) in enumerate(zip(base_roll, g)) if a != b), None)
            n_diff = sum(1 for a, b in zip(base_roll, g) if a != b)
            rollout_arms[aname] = {
                "first_divergence_step": first_div,
                "n_tokens_differ_out_of_64": n_diff,
                "generated_ids": g,
            }
            print(f"  {aname:24s}: first_div_step={first_div}, n_differ={n_diff}/64", flush=True)

        # =====================================================================
        # SUITE 1B-FULL: ALL 40/40 Boundary Decisions (including reverse pairs!)
        # =====================================================================
        print("\n=== SUITE 1B-FULL: COMPLETE 40/40 BOUNDARY CAUSAL SWEEP ===", flush=True)
        below7_swaps = [r for r in geom_rows if int(r["entering_rank"]) > 7 and int(r["observed_swap"]) == 1]
        r67_swaps = sorted(
            [r for r in geom_rows if int(r["leaving_rank"]) == 6 and int(r["entering_rank"]) == 7 and int(r["observed_swap"]) == 1],
            key=lambda r: float(r["dmin"]),
        )[:16]
        inc_above6 = sorted(
            [r for r in geom_rows if int(r["leaving_rank"]) < 6 and int(r["observed_swap"]) == 1],
            key=lambda r: float(r["dmin"]),
        )[:10]
        if len(inc_above6) < 10:
            extra = sorted(
                [r for r in geom_rows if int(r["leaving_rank"]) < 6 and r not in inc_above6],
                key=lambda r: float(r["dmin"]),
            )[: 10 - len(inc_above6)]
            inc_above6.extend(extra)

        selected_cases: list[tuple[str, dict[str, str]]] = []
        seen_pl: set[tuple[int, int]] = set()
        for bucket, lst in [("below7_real_swap", below7_swaps), ("rank67_real_swap", r67_swaps), ("incumbent_rank1_5", inc_above6)]:
            for row in lst:
                pl = (int(row["position"]) - 1, int(row["layer"]))
                if pl not in seen_pl:
                    seen_pl.add(pl)
                    selected_cases.append((bucket, row))
        selected_cases.sort(key=lambda x: (int(x[1]["position"]), int(x[1]["layer"])))

        pop_full: list[dict[str, Any]] = []
        daemon.req({"cmd": "prefill_prefix", "tokens": c1_toks[:1], "pos_start": 0, "clear_all": True, "chunk_size": 1})
        cur_pref = 1
        last_pos = -1
        last_base: dict[str, Any] = {}

        for bucket, row in selected_cases:
            pos0 = int(row["position"]) - 1
            layer = int(row["layer"])
            lv = int(row["leaving"])
            en = int(row["entering"])

            if pos0 != last_pos:
                if pos0 > cur_pref:
                    daemon.req({"cmd": "prefill_prefix", "tokens": c1_toks[cur_pref:pos0], "pos_start": cur_pref, "clear_all": False, "chunk_size": 1})
                    cur_pref = pos0
                elif pos0 < cur_pref:
                    daemon.req({"cmd": "prefill_prefix", "tokens": c1_toks[:pos0], "pos_start": 0, "clear_all": True, "chunk_size": 1})
                    cur_pref = pos0
                last_base = daemon.req({
                    "cmd": "eval_step", "token": c1_toks[pos0], "pos": pos0,
                    "graph_enabled": False, "save_as_baseline": True,
                    "return_routes": True, "return_norms": True,
                })
                last_pos = pos0

            lr = last_base["routes"][layer]
            ln = last_base["raw_norms"][layer]
            lw = last_base["router_weights"][layer]
            base_t1 = last_base["argmax_id"]

            if lv in lr and en not in lr:
                direction, out_e, in_e = "forward", lv, en
            elif en in lr and lv not in lr:
                direction, out_e, in_e = "reverse_cuda_crossed", en, lv
            else:
                direction, out_e, in_e = "slot5_to_entering", lr[5], (en if en not in lr else lv)

            slot_out = lr.index(out_e)
            ctrl = pick_norm_matched_control(lr, ln, lw, slot_out)
            r_swap = daemon.req({
                "cmd": "eval_step", "token": c1_toks[pos0], "pos": pos0,
                "graph_enabled": True, "target_layer": layer, "mode": 2,
                "leaving_or_slot": out_e, "entering_id": in_e,
                "tracked_tokens": [base_t1],
            })
            r_zero = daemon.req({
                "cmd": "eval_step", "token": c1_toks[pos0], "pos": pos0,
                "graph_enabled": True, "target_layer": layer, "mode": 1,
                "leaving_or_slot": slot_out, "scale": 0.0,
                "tracked_tokens": [base_t1],
            })
            r_ctrl = daemon.req({
                "cmd": "eval_step", "token": c1_toks[pos0], "pos": pos0,
                "graph_enabled": True, "target_layer": layer, "mode": 1,
                "leaving_or_slot": ctrl["slot"], "scale": 0.0,
                "tracked_tokens": [base_t1],
            })
            pop_full.append({
                "bucket": bucket, "direction": direction, "pos0": pos0, "layer": layer,
                "out_expert": out_e, "in_expert": in_e, "dmin": float(row["dmin"]),
                "swap_kl_nats": r_swap["kl_nats"], "swap_downstream_flips": r_swap["downstream_set_flips"],
                "swap_argmax_flipped": (r_swap["argmax_id"] != base_t1),
                "zero_kl_nats": r_zero["kl_nats"], "zero_argmax_flipped": (r_zero["argmax_id"] != base_t1),
                "ctrl_kl_nats": r_ctrl["kl_nats"], "ctrl_argmax_flipped": (r_ctrl["argmax_id"] != base_t1),
            })

        pop_summary: dict[str, Any] = {}
        for bname in ("below7_real_swap", "rank67_real_swap", "incumbent_rank1_5"):
            sub = [x for x in pop_full if x["bucket"] == bname]
            pop_summary[bname] = {
                "n": len(sub),
                "n_forward": sum(1 for x in sub if x["direction"] == "forward"),
                "n_reverse_cuda_crossed": sum(1 for x in sub if x["direction"] == "reverse_cuda_crossed"),
                "swap_median_kl": round(statistics.median(x["swap_kl_nats"] for x in sub), 6),
                "swap_max_kl": round(max(x["swap_kl_nats"] for x in sub), 6),
                "swap_argmax_flips": sum(1 for x in sub if x["swap_argmax_flipped"]),
                "swap_median_down_flips": round(statistics.median(x["swap_downstream_flips"] for x in sub), 2),
                "zero_median_kl": round(statistics.median(x["zero_kl_nats"] for x in sub), 6),
                "zero_argmax_flips": sum(1 for x in sub if x["zero_argmax_flipped"]),
                "ctrl_median_kl": round(statistics.median(x["ctrl_kl_nats"] for x in sub), 6),
                "ctrl_argmax_flips": sum(1 for x in sub if x["ctrl_argmax_flipped"]),
            }
            ps = pop_summary[bname]
            print(
                f"  {bname:18s} (n={ps['n']:2d}, fwd={ps['n_forward']}, rev={ps['n_reverse_cuda_crossed']}): "
                f"swap medKL={ps['swap_median_kl']:.5f} maxKL={ps['swap_max_kl']:.5f} flips={ps['swap_argmax_flips']}/{ps['n']} "
                f"down={ps['swap_median_down_flips']} | zero medKL={ps['zero_median_kl']:.5f} flips={ps['zero_argmax_flips']} | "
                f"ctrl medKL={ps['ctrl_median_kl']:.5f} flips={ps['ctrl_argmax_flips']}",
                flush=True,
            )

        # =====================================================================
        # SUITE 2B + 2C: LIVE DAKOTA -pi GRAMMAR CAUSAL ATLAS
        #   Part A: First CoT derivations (pos=725, 726, 905) + Post-CoT band ablation (pos=1050, 1080)
        #   Part B: Zero-CoT Direct Answer Probes (no thinking text at all!)
        # =====================================================================
        print("\n=== SUITE 2B/2C: FIRST-COT & POST-COT DAKOTA -pi CAUSAL ATLAS ===", flush=True)
        daemon.req({"cmd": "prefill_prefix", "tokens": b_toks[:b_init_len], "pos_start": 0, "clear_all": True, "chunk_size": 64})
        daemon.req({"cmd": "prefill_prefix", "tokens": b_toks[b_init_len:725], "pos_start": b_init_len, "clear_all": False, "chunk_size": 1})
        b_cur = 725

        live_atlas: dict[str, Any] = {}
        for name, pos, tid_t, tid_a, desc in [
            ("first_cot_manipi_branch", 725, 836, 117786, "FIRST CoT derivation of manipi (' man' vs ' mani')"),
            ("first_cot_manipi_suffix", 726, 107590, 75,  "FIRST CoT derivation of manipi suffix ('ipi' vs 'i')"),
            ("first_cot_wacipi_comp",   905, 107590, 75,  "FIRST CoT derivation of compositional wacipi ('ć'->'ipi' vs 'i')"),
        ]:
            if pos > b_cur:
                daemon.req({"cmd": "prefill_prefix", "tokens": b_toks[b_cur:pos], "pos_start": b_cur, "clear_all": False, "chunk_size": 1})
                b_cur = pos
            live_atlas[name] = run_240_and_layer_ablation(daemon, name, b_toks[pos], pos, tid_t, tid_a, desc)

        # Also run whole-layer + band ablation on post-CoT pos=1050 and pos=1080 for exact CoT vs no-CoT contrast!
        post_cot_bands: dict[str, Any] = {}
        for name, pos, tid_t, tid_a in [
            ("post_cot_item5_branch", 1050, 836, 117786),
            ("post_cot_item6_wacipi", 1080, 107590, 75),
        ]:
            if pos > b_cur:
                daemon.req({"cmd": "prefill_prefix", "tokens": b_toks[b_cur:pos], "pos_start": b_cur, "clear_all": False, "chunk_size": 1})
                b_cur = pos
            base = daemon.req({
                "cmd": "eval_step", "token": b_toks[pos], "pos": pos,
                "graph_enabled": False, "save_as_baseline": True,
                "tracked_tokens": [tid_t, tid_a],
            })
            base_top1 = base["argmax_id"]
            base_margin = base["tracked"][str(tid_t)]["logit"] - base["tracked"][str(tid_a)]["logit"]
            bands: dict[str, Any] = {}
            for bname, l0, l1 in [("hash_L0_2", 0, 2), ("early_L3_14", 3, 14), ("mid_L15_34", 15, 34), ("late_L35_42", 35, 42), ("last3_L40_42", 40, 42), ("all_learned_L3_42", 3, 42), ("all_43_L0_42", 0, 42)]:
                r = daemon.req({
                    "cmd": "eval_step", "token": b_toks[pos], "pos": pos,
                    "graph_enabled": True, "mode": 4, "leaving_or_slot": l0, "entering_id": l1, "scale": 0.0,
                    "tracked_tokens": [tid_t, tid_a],
                })
                nm = r["tracked"][str(tid_t)]["logit"] - r["tracked"][str(tid_a)]["logit"]
                bands[bname] = {
                    "D_target_nats": round(r["tracked"][str(tid_t)]["D_drop_nats"], 6),
                    "new_p_target": round(r["tracked"][str(tid_t)]["prob"], 6),
                    "new_p_alt": round(r["tracked"][str(tid_a)]["prob"], 6),
                    "new_margin": round(nm, 6), "margin_delta": round(nm - base_margin, 6),
                    "kl_nats": round(r["kl_nats"], 6),
                    "argmax_id": r["argmax_id"], "argmax_flipped": (r["argmax_id"] != base_top1),
                    "flipped_to_alt": (r["argmax_id"] == tid_a),
                }
            post_cot_bands[name] = {"pos": pos, "base_margin": round(base_margin, 6), "bands": bands}
            print(
                f"  [BANDS {name}] base_m={base_margin:+.2f} | late_L35_42 m={bands['late_L35_42']['new_margin']:+.2f} flip={bands['late_L35_42']['argmax_flipped']} | "
                f"all_learned_L3_42 m={bands['all_learned_L3_42']['new_margin']:+.2f} p(t)={bands['all_learned_L3_42']['new_p_target']:.4f} flip={bands['all_learned_L3_42']['argmax_flipped']}",
                flush=True,
            )

        # Part B: ZERO-COT DIRECT ANSWER PROBES (prompt 0..245 + [128004, 128010] + visible answer prefix!)
        print("\n=== SUITE 2B/2C-ZEROCOT: ZERO-COT DIRECT ANSWER DAKOTA -pi PROBES ===", flush=True)
        # Answer prefix from 992..1085 spliced immediately after [128004, 128010] (skipping 744 tokens of CoT!)
        zc_seq = b_toks[:b_init_len] + [128004, 128010] + b_toks[992:1085]
        # Verify exact aligned indices in zc_seq:
        #   item2 'ć' (was 1009) -> 246 + 2 + (1009 - 992) = 265
        #   item5 'ŋ' (was 1050) -> 246 + 2 + (1050 - 992) = 306
        #   item5 ' man' (was 1051) -> 307
        #   item6 'ć' (was 1080) -> 246 + 2 + (1080 - 992) = 336
        assert zc_seq[265] == 4510 and zc_seq[306] == 54127 and zc_seq[307] == 836 and zc_seq[336] == 4510

        daemon.req({"cmd": "prefill_prefix", "tokens": zc_seq[:b_init_len], "pos_start": 0, "clear_all": True, "chunk_size": 64})
        daemon.req({"cmd": "prefill_prefix", "tokens": zc_seq[b_init_len:306], "pos_start": b_init_len, "clear_all": False, "chunk_size": 1})
        zc_cur = 306

        for name, pos, tid_t, tid_a, desc in [
            ("zero_cot_item5_branch", 306, 836, 117786, "ZERO-COT Item 5 'hokśidaŋ topa kiŋ' -> ' man' (plural) vs ' mani' (singular)"),
            ("zero_cot_item6_wacipi", 336, 107590, 75,  "ZERO-COT Item 6 'mini wać' -> 'ipi' (compositional 3pl) vs 'i' (1sg)"),
        ]:
            if pos > zc_cur:
                daemon.req({"cmd": "prefill_prefix", "tokens": zc_seq[zc_cur:pos], "pos_start": zc_cur, "clear_all": False, "chunk_size": 1})
                zc_cur = pos
            live_atlas[name] = run_240_and_layer_ablation(daemon, name, zc_seq[pos], pos, tid_t, tid_a, desc)

        report = {
            "completed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "total_seconds": round(time.monotonic() - t0, 2),
            "suite1a_free_rollout_64tok": rollout_arms,
            "suite1b_full_40_boundary_sweep": {
                "n_evaluated": len(pop_full),
                "bucket_summaries": pop_summary,
                "decisions": pop_full,
            },
            "suite2b_2c_live_dakota_atlas": live_atlas,
            "suite2c_post_cot_band_ablation": post_cot_bands,
        }
        OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\n[part2] ALL SUITES COMPLETE in {time.monotonic() - t0:.1f}s -> {OUT_JSON}", flush=True)
        return 0
    finally:
        daemon.close()


if __name__ == "__main__":
    raise SystemExit(main())
