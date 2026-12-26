#!/usr/bin/env python3
"""Direction 1 Causal Single-Expert Intervention Suite on 1x NVIDIA H200:
  Suite 0: 0-ULP Unity Check (graph_enabled=False vs graph_enabled=True unity vs scale=1.0).
  Suite 1A: Hero 'The Sixth Expert' (01-C1-t04, Layer 16, pos 16 [0-idx 15], Expert 100 -> 179)
            single-position + 108-position KV trajectory propagation (pos 15 -> 122).
  Suite 1B: Population boundary causal sweep across 40 decisions from geometry.csv
            (all 14 real below-7 swaps + 16 tightest Rank 6/7 swaps + 10 Rank 1..5 boundary cases).
  Suite 2: Exhaustive 5 x 240 = 1,200-brick causal ablation atlas of Dakota B-notes animacy
           (Item 2 wacin 'c'->'i', Item 4 inanimate icaga->newline, Item 5 branch 'n'->' man' vs ' mani',
           Item 5 ' man'->'ipi', Item 6 compositional 'c'->'ipi'), plus 0.5x/0x dose-response vs
           exact norm-matched controls per EXPERT-CONTRIBUTION.md.
"""

from __future__ import annotations

import csv
import json
import math
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

DAEMON_BIN = Path("/workspace/build/bin/i4-causal-daemon")
GGUF_PATH = Path("/results/final/intellect-4-i4-iq1s-q8.gguf")
TOKENS_PATH = Path("/tmp/direction1_tokens.json")
GEOM_CSV = Path("/tmp/geometry.csv")
OUT_JSON = Path("/traces/direction1_causal_results.json")


class CausalDaemon:
    def __init__(self, bin_path: Path, gguf: Path) -> None:
        self.proc = subprocess.Popen(
            [str(bin_path), "-m", str(gguf), "-c", "4096", "-b", "512", "-t", "8"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=open("/tmp/causal_daemon.stderr.log", "w", encoding="utf-8"),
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
    """Per EXPERT-CONTRIBUTION.md: closest weighted output norm ||g_k y_k||_2 in same layer, tie-break by expert ID."""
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


def main() -> int:
    t0 = time.monotonic()
    tok_blob = json.loads(TOKENS_PATH.read_text(encoding="utf-8"))
    c1_toks = [int(x) for x in tok_blob["single04_01_C1_t04"]["first_123_tokens"]]
    b_toks = [int(x) for x in tok_blob["run03_B_notes"]["full_tokens"]]
    assert len(c1_toks) == 123
    assert len(b_toks) == 1085

    with GEOM_CSV.open("r", encoding="utf-8", newline="") as f:
        geom_rows = list(csv.DictReader(f))
    assert len(geom_rows) == 4920

    print(f"[causal] Launching i4-causal-daemon on {GGUF_PATH}...", flush=True)
    daemon = CausalDaemon(DAEMON_BIN, GGUF_PATH)
    print(f"[causal] Ready in {time.monotonic() - t0:.1f}s (vocab={daemon.ready['vocab_size']})", flush=True)

    try:
        # =====================================================================
        # SUITE 0: Zero-Perturbation Unity Audit (0-ULP Check)
        # =====================================================================
        print("\n=== SUITE 0: ZERO-PERTURBATION UNITY CHECK ===", flush=True)
        daemon.req({"cmd": "prefill_prefix", "tokens": c1_toks[:15], "pos_start": 0, "clear_all": True, "chunk_size": 1})
        base_off = daemon.req({
            "cmd": "eval_step", "token": c1_toks[15], "pos": 15,
            "graph_enabled": False, "save_as_baseline": True,
            "return_routes": True, "return_norms": True,
        })
        unity_on = daemon.req({
            "cmd": "eval_step", "token": c1_toks[15], "pos": 15,
            "graph_enabled": True, "target_layer": -1, "mode": 0,
        })
        scale_1x = daemon.req({
            "cmd": "eval_step", "token": c1_toks[15], "pos": 15,
            "graph_enabled": True, "target_layer": 16, "mode": 1, "leaving_or_slot": 5, "scale": 1.0,
        })
        suite0 = {
            "unity_max_abs_logit_diff": unity_on["max_abs_logit_diff"],
            "unity_kl_nats": unity_on["kl_nats"],
            "unity_learned_flips": unity_on["total_learned_set_flips"],
            "scale1x_max_abs_logit_diff": scale_1x["max_abs_logit_diff"],
            "scale1x_kl_nats": scale_1x["kl_nats"],
            "scale1x_learned_flips": scale_1x["total_learned_set_flips"],
            "pass_zero_perturbation": (
                unity_on["max_abs_logit_diff"] <= 1e-5
                and scale_1x["max_abs_logit_diff"] <= 1e-5
                and unity_on["total_learned_set_flips"] == 0
                and scale_1x["total_learned_set_flips"] == 0
            ),
        }
        print(f"  Unity check: max_diff={suite0['unity_max_abs_logit_diff']:.3e}, scale1x_diff={suite0['scale1x_max_abs_logit_diff']:.3e}, flips={suite0['unity_learned_flips']}, PASS={suite0['pass_zero_perturbation']}", flush=True)
        assert suite0["pass_zero_perturbation"], f"Unity check failed: {suite0}"

        # =====================================================================
        # SUITE 1A: Hero 'The Sixth Expert' (pos 16 [0-idx 15], Layer 16, Expert 100 -> 179)
        # =====================================================================
        print("\n=== SUITE 1A: HERO SIXTH EXPERT (01-C1-t04, pos=15 [1-idx 16], layer=16) ===", flush=True)
        # Note: The Sixth Expert used chunks [64, 28, 1..]; check BOTH b=1 and b=64 prefix parity at pos=15!
        l16_routes = base_off["routes"][16]
        l16_norms = base_off["raw_norms"][16]
        l16_weights = base_off["router_weights"][16]
        l16_contribs = [abs(w) * n for w, n in zip(l16_weights, l16_norms)]
        print(f"  L16 baseline routes (b=1): {l16_routes}", flush=True)
        print(f"  L16 weights: {[round(x, 5) for x in l16_weights]}", flush=True)
        print(f"  L16 ||c_k||: {[round(x, 5) for x in l16_contribs]}", flush=True)

        # Find slot of Expert 100 (or 6th slot if shifted)
        slot_100 = l16_routes.index(100) if 100 in l16_routes else 5
        leaving_hero = l16_routes[slot_100]
        ctrl_hero = pick_norm_matched_control(l16_routes, l16_norms, l16_weights, slot_100)
        base_top1 = base_off["argmax_id"]
        tracked_hero = [x["id"] for x in base_off["top5"]]

        hero_arms_spec = [
            ("swap_100_to_179_rank8", dict(graph_enabled=True, target_layer=16, mode=2, leaving_or_slot=leaving_hero, entering_id=179)),
            ("swap_100_to_30_rank7",  dict(graph_enabled=True, target_layer=16, mode=2, leaving_or_slot=leaving_hero, entering_id=30)),
            ("suppress_100_0p5",      dict(graph_enabled=True, target_layer=16, mode=1, leaving_or_slot=slot_100, scale=0.5)),
            ("suppress_100_0p0",      dict(graph_enabled=True, target_layer=16, mode=1, leaving_or_slot=slot_100, scale=0.0)),
            ("suppress_ctrl_0p5",     dict(graph_enabled=True, target_layer=16, mode=1, leaving_or_slot=ctrl_hero["slot"], scale=0.5)),
            ("suppress_ctrl_0p0",     dict(graph_enabled=True, target_layer=16, mode=1, leaving_or_slot=ctrl_hero["slot"], scale=0.0)),
            ("suppress_rank1_0p0",    dict(graph_enabled=True, target_layer=16, mode=1, leaving_or_slot=0, scale=0.0)),
        ]
        hero_single_pos: dict[str, Any] = {}
        for name, cfg in hero_arms_spec:
            r = daemon.req({
                "cmd": "eval_step", "token": c1_toks[15], "pos": 15,
                "tracked_tokens": tracked_hero, "return_routes": True, **cfg,
            })
            hero_single_pos[name] = {
                "target_layer_routes": r["routes"][16],
                "target_layer_swaps": r["target_layer_swaps"],
                "downstream_set_flips_L17_42": r["downstream_set_flips"],
                "downstream_slot_swaps_L17_42": r["downstream_slot_swaps"],
                "kl_nats": r["kl_nats"],
                "D_top1_drop_nats": r["tracked"][str(base_top1)]["D_drop_nats"],
                "argmax_id": r["argmax_id"],
                "argmax_flipped": (r["argmax_id"] != base_top1),
                "max_abs_logit_diff": r["max_abs_logit_diff"],
            }
            h = hero_single_pos[name]
            print(
                f"  {name:24s}: L16_swaps={h['target_layer_swaps']} L17..42_flips={h['downstream_set_flips_L17_42']:2d}/26 "
                f"KL={h['kl_nats']:.6f} D_top1={h['D_top1_drop_nats']:+.6f} argmax_flip={h['argmax_flipped']}",
                flush=True,
            )

        # Multi-position KV trajectory propagation from pos=15 through pos=122 (108 positions!)
        print("  Running 108-position KV trajectory propagation (pos 15 -> 122)...", flush=True)
        daemon.req({"cmd": "prefill_prefix", "tokens": c1_toks[:15], "pos_start": 0, "clear_all": True, "chunk_size": 1})
        daemon.req({
            "cmd": "propagate_from_swap", "tokens": c1_toks[15:123], "pos_start": 15,
            "inject_pos": -1, "save_base_traj": True, "graph_enabled": False,
        })
        hero_traj: dict[str, Any] = {}
        for name, cfg in [
            ("swap_100_to_179_rank8", dict(graph_enabled=True, target_layer=16, mode=2, leaving_or_slot=leaving_hero, entering_id=179)),
            ("swap_100_to_30_rank7",  dict(graph_enabled=True, target_layer=16, mode=2, leaving_or_slot=leaving_hero, entering_id=30)),
            ("suppress_100_0p0",      dict(graph_enabled=True, target_layer=16, mode=1, leaving_or_slot=slot_100, scale=0.0)),
            ("suppress_ctrl_0p0",     dict(graph_enabled=True, target_layer=16, mode=1, leaving_or_slot=ctrl_hero["slot"], scale=0.0)),
            ("suppress_rank1_0p0",    dict(graph_enabled=True, target_layer=16, mode=1, leaving_or_slot=0, scale=0.0)),
        ]:
            tr = daemon.req({
                "cmd": "propagate_from_swap", "tokens": c1_toks[15:123], "pos_start": 15,
                "inject_pos": 15, "save_base_traj": False, **cfg,
            })
            # Summarize per-position ripple without dumping huge arrays redundantly
            flips_after = [p["learned_set_flips"] for p in tr["per_pos"] if p["pos"] > 15]
            pos91 = next((p for p in tr["per_pos"] if p["pos"] == 91), None)
            hero_traj[name] = {
                "total_learned_flips_pos16_122": tr["total_learned_flips_after_inject"],
                "mean_learned_flips_per_pos": round(statistics.fmean(flips_after), 4) if flips_after else 0.0,
                "max_learned_flips_single_pos": max(flips_after) if flips_after else 0,
                "total_argmax_flips_pos16_122": tr["total_argmax_flips_after_inject"],
                "prompt_end_pos91_argmax_flipped": bool(pos91["argmax_flipped"]) if pos91 else False,
                "end_pos122_kl_nats": tr["end_pos_kl_nats"],
                "end_pos122_max_abs_logit_diff": tr["end_pos_max_abs_logit_diff"],
                "per_pos_flips_pos15_122": [p["learned_set_flips"] for p in tr["per_pos"]],
            }
            ht = hero_traj[name]
            print(
                f"  TRAJ {name:22s}: flips_after={ht['total_learned_flips_pos16_122']:4d} "
                f"(mean={ht['mean_learned_flips_per_pos']:.2f}/pos), argmax_flips={ht['total_argmax_flips_pos16_122']:2d}/107, "
                f"pos91_flip={ht['prompt_end_pos91_argmax_flipped']}, end122_KL={ht['end_pos122_kl_nats']:.6f}",
                flush=True,
            )

        # =====================================================================
        # SUITE 1B: Population Causal Sweep (40 boundary decisions from geometry.csv)
        # =====================================================================
        print("\n=== SUITE 1B: POPULATION BOUNDARY CAUSAL SWEEP (40 DECISIONS FROM geometry.csv) ===", flush=True)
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
        # Sort by pos ascending so we prefill incrementally once!
        selected_cases.sort(key=lambda x: (int(x[1]["position"]), int(x[1]["layer"])))
        print(f"  Selected {len(selected_cases)} boundary decisions across {len({int(r['position'])-1 for _, r in selected_cases})} positions", flush=True)

        pop_results: list[dict[str, Any]] = []
        cur_prefilled = 0
        daemon.req({"cmd": "prefill_prefix", "tokens": c1_toks[:1], "pos_start": 0, "clear_all": True, "chunk_size": 1})
        cur_prefilled = 1
        last_base_pos = -1
        last_base_resp: dict[str, Any] = {}

        for bucket, row in selected_cases:
            pos0 = int(row["position"]) - 1
            layer = int(row["layer"])
            leaving = int(row["leaving"])
            entering = int(row["entering"])

            if pos0 != last_base_pos:
                if pos0 > cur_prefilled:
                    daemon.req({"cmd": "prefill_prefix", "tokens": c1_toks[cur_prefilled:pos0], "pos_start": cur_prefilled, "clear_all": False, "chunk_size": 1})
                    cur_prefilled = pos0
                elif pos0 < cur_prefilled:
                    daemon.req({"cmd": "prefill_prefix", "tokens": c1_toks[:pos0], "pos_start": 0, "clear_all": True, "chunk_size": 1})
                    cur_prefilled = pos0
                last_base_resp = daemon.req({
                    "cmd": "eval_step", "token": c1_toks[pos0], "pos": pos0,
                    "graph_enabled": False, "save_as_baseline": True,
                    "return_routes": True, "return_norms": True,
                })
                last_base_pos = pos0

            lr = last_base_resp["routes"][layer]
            ln = last_base_resp["raw_norms"][layer]
            lw = last_base_resp["router_weights"][layer]
            base_t1 = last_base_resp["argmax_id"]
            if leaving not in lr:
                continue
            slot_lv = lr.index(leaving)
            ctrl = pick_norm_matched_control(lr, ln, lw, slot_lv)

            r_swap = daemon.req({
                "cmd": "eval_step", "token": c1_toks[pos0], "pos": pos0,
                "graph_enabled": True, "target_layer": layer, "mode": 2,
                "leaving_or_slot": leaving, "entering_id": entering,
                "tracked_tokens": [base_t1],
            })
            r_zero = daemon.req({
                "cmd": "eval_step", "token": c1_toks[pos0], "pos": pos0,
                "graph_enabled": True, "target_layer": layer, "mode": 1,
                "leaving_or_slot": slot_lv, "scale": 0.0,
                "tracked_tokens": [base_t1],
            })
            r_ctrl = daemon.req({
                "cmd": "eval_step", "token": c1_toks[pos0], "pos": pos0,
                "graph_enabled": True, "target_layer": layer, "mode": 1,
                "leaving_or_slot": ctrl["slot"], "scale": 0.0,
                "tracked_tokens": [base_t1],
            })

            pop_results.append({
                "bucket": bucket,
                "pos0": pos0,
                "position_1idx": pos0 + 1,
                "layer": layer,
                "leaving": leaving,
                "entering": entering,
                "leaving_rank_geom": int(row["leaving_rank"]),
                "entering_rank_geom": int(row["entering_rank"]),
                "dmin": float(row["dmin"]),
                "leaving_weight": lw[slot_lv],
                "leaving_contrib_norm": abs(lw[slot_lv]) * ln[slot_lv],
                "ctrl_expert": ctrl["expert_id"],
                "ctrl_contrib_norm": ctrl["contrib_norm"],
                "swap_downstream_flips": r_swap["downstream_set_flips"],
                "swap_kl_nats": r_swap["kl_nats"],
                "swap_D_top1": r_swap["tracked"][str(base_t1)]["D_drop_nats"],
                "swap_argmax_flipped": (r_swap["argmax_id"] != base_t1),
                "zero_downstream_flips": r_zero["downstream_set_flips"],
                "zero_kl_nats": r_zero["kl_nats"],
                "zero_D_top1": r_zero["tracked"][str(base_t1)]["D_drop_nats"],
                "zero_argmax_flipped": (r_zero["argmax_id"] != base_t1),
                "ctrl_downstream_flips": r_ctrl["downstream_set_flips"],
                "ctrl_kl_nats": r_ctrl["kl_nats"],
                "ctrl_D_top1": r_ctrl["tracked"][str(base_t1)]["D_drop_nats"],
                "ctrl_argmax_flipped": (r_ctrl["argmax_id"] != base_t1),
            })

        # Summarize population buckets
        pop_summary: dict[str, Any] = {}
        for bname in ("below7_real_swap", "rank67_real_swap", "incumbent_rank1_5"):
            sub = [x for x in pop_results if x["bucket"] == bname]
            if not sub:
                continue
            pop_summary[bname] = {
                "n": len(sub),
                "swap_median_kl_nats": round(statistics.median(x["swap_kl_nats"] for x in sub), 6),
                "swap_max_kl_nats": round(max(x["swap_kl_nats"] for x in sub), 6),
                "swap_argmax_flips": sum(1 for x in sub if x["swap_argmax_flipped"]),
                "swap_median_downstream_flips": round(statistics.median(x["swap_downstream_flips"] for x in sub), 2),
                "zero_median_kl_nats": round(statistics.median(x["zero_kl_nats"] for x in sub), 6),
                "zero_argmax_flips": sum(1 for x in sub if x["zero_argmax_flipped"]),
                "ctrl_median_kl_nats": round(statistics.median(x["ctrl_kl_nats"] for x in sub), 6),
                "ctrl_argmax_flips": sum(1 for x in sub if x["ctrl_argmax_flipped"]),
            }
            ps = pop_summary[bname]
            print(
                f"  Bucket {bname:18s} (n={ps['n']:2d}): swap med_KL={ps['swap_median_kl_nats']:.5f} max_KL={ps['swap_max_kl_nats']:.5f} "
                f"flips={ps['swap_argmax_flips']}/{ps['n']} med_down={ps['swap_median_downstream_flips']} | "
                f"zero med_KL={ps['zero_median_kl_nats']:.5f} | ctrl med_KL={ps['ctrl_median_kl_nats']:.5f}",
                flush=True,
            )

        # =====================================================================
        # SUITE 2: EXHAUSTIVE 5 x 240 = 1,200-BRICK DAKOTA B-NOTES ANIMACY ABLATION
        # =====================================================================
        print("\n=== SUITE 2: EXHAUSTIVE 5 x 240 DAKOTA B-NOTES ANIMACY (-pi) CAUSAL ATLAS ===", flush=True)
        # Note: token `t_next = b_toks[pos + 1]` is predicted when forwarding `b_toks[pos]` at KV index `pos`!
        # Let's verify:
        #   pos=1009 ('ć' in Item 2) -> predicts b_toks[1010] = 75 ('i' -> mini waćiŋ), alt = 107590 ('ipi')
        #   pos=1038 ('a' in Item 4) -> predicts b_toks[1039] = 201 ('\n' -> no -pi), alt = 107590 ('ipi') & 767
        #   pos=1050 ('ŋ' in Item 5) -> predicts b_toks[1051] = 836 (' man' -> manipi), alt = 117786 (' mani' singular)
        #   pos=1051 (' man' Item 5) -> predicts b_toks[1052] = 107590 ('ipi' -> manipi), alt = 75 ('i' -> mani)
        #   pos=1080 ('ć' in Item 6) -> predicts b_toks[1081] = 107590 ('ipi' -> mini waćipi), alt = 75 ('i' -> mini waćiŋ)
        dakota_decisions = [
            {"name": "item2_wacin_1sg",      "pos": 1009, "target_id": 75,     "alt_id": 107590, "desc": "Item 2 'mini wać' -> 'i' (1sg) vs 'ipi'"},
            {"name": "item4_inanimate_end",  "pos": 1038, "target_id": 201,    "alt_id": 107590, "desc": "Item 4 'ćaŋ topa kiŋ ićaġa' -> '\\n' (no -pi) vs 'ipi'"},
            {"name": "item5_plural_branch",  "pos": 1050, "target_id": 836,    "alt_id": 117786, "desc": "Item 5 'hokśidaŋ topa kiŋ' -> ' man' (plural) vs ' mani' (singular)"},
            {"name": "item5_manipi_suffix",  "pos": 1051, "target_id": 107590, "alt_id": 75,     "desc": "Item 5 'hokśidaŋ topa kiŋ man' -> 'ipi' (-pi) vs 'i'"},
            {"name": "item6_wacipi_comp",    "pos": 1080, "target_id": 107590, "alt_id": 75,     "desc": "Item 6 'mini wać' -> 'ipi' (compositional 3pl) vs 'i' (1sg)"},
        ]

        # Prefill B-notes cleanly matching Pi 5 run-03 chunking:
        # 246 prompt tokens in batch=64 chunks, then generated tokens pos 246..1008 in batch=1 decode steps!
        b_init_len = int(tok_blob["run03_B_notes"]["init_len"])
        assert b_init_len == 246
        daemon.req({"cmd": "prefill_prefix", "tokens": b_toks[:b_init_len], "pos_start": 0, "clear_all": True, "chunk_size": 64})
        daemon.req({"cmd": "prefill_prefix", "tokens": b_toks[b_init_len:1009], "pos_start": b_init_len, "clear_all": False, "chunk_size": 1})
        b_cur = 1009

        dakota_atlas: dict[str, Any] = {}
        for dec in dakota_decisions:
            dname = dec["name"]
            pos = dec["pos"]
            tid_t = dec["target_id"]
            tid_a = dec["alt_id"]
            if pos > b_cur:
                daemon.req({"cmd": "prefill_prefix", "tokens": b_toks[b_cur:pos], "pos_start": b_cur, "clear_all": False, "chunk_size": 1})
                b_cur = pos

            t_dec0 = time.monotonic()
            base = daemon.req({
                "cmd": "eval_step", "token": b_toks[pos], "pos": pos,
                "graph_enabled": False, "save_as_baseline": True,
                "return_routes": True, "return_norms": True,
                "tracked_tokens": [tid_t, tid_a],
            })
            base_top1 = base["argmax_id"]
            base_margin = base["tracked"][str(tid_t)]["logit"] - base["tracked"][str(tid_a)]["logit"]
            print(
                f"  [{dname}] pos={pos} input_tid={b_toks[pos]} base_argmax={base_top1} (expected={tid_t}, match={base_top1==tid_t}) "
                f"p(target)={base['tracked'][str(tid_t)]['prob']:.4f} p(alt)={base['tracked'][str(tid_a)]['prob']:.4f} "
                f"margin={base_margin:+.3f}",
                flush=True,
            )

            # Exhaustive 240-brick sweep (layers 3..42 x slots 0..5, scale=0.0)
            sweep_240: list[dict[str, Any]] = []
            for l in range(3, 43):
                for k in range(6):
                    eid = base["routes"][l][k]
                    gk = base["router_weights"][l][k]
                    yk = base["raw_norms"][l][k]
                    ck = abs(gk) * yk
                    r = daemon.req({
                        "cmd": "eval_step", "token": b_toks[pos], "pos": pos,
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

            # Sort top 12 by |D_target_nats| and run 0.5x + norm-matched control dose-response on top 8!
            by_impact = sorted(sweep_240, key=lambda x: -abs(x["D_target_nats"]))
            dose_checks: list[dict[str, Any]] = []
            for item in by_impact[:8]:
                l, k = item["layer"], item["slot"]
                ctrl = pick_norm_matched_control(base["routes"][l], base["raw_norms"][l], base["router_weights"][l], k)
                r_half = daemon.req({
                    "cmd": "eval_step", "token": b_toks[pos], "pos": pos,
                    "graph_enabled": True, "target_layer": l, "mode": 1,
                    "leaving_or_slot": k, "scale": 0.5,
                    "tracked_tokens": [tid_t, tid_a],
                })
                r_ctrl_half = daemon.req({
                    "cmd": "eval_step", "token": b_toks[pos], "pos": pos,
                    "graph_enabled": True, "target_layer": l, "mode": 1,
                    "leaving_or_slot": ctrl["slot"], "scale": 0.5,
                    "tracked_tokens": [tid_t, tid_a],
                })
                r_ctrl_zero = daemon.req({
                    "cmd": "eval_step", "token": b_toks[pos], "pos": pos,
                    "graph_enabled": True, "target_layer": l, "mode": 1,
                    "leaving_or_slot": ctrl["slot"], "scale": 0.0,
                    "tracked_tokens": [tid_t, tid_a],
                })
                dose_checks.append({
                    "layer": l,
                    "slot": k,
                    "expert": item["expert"],
                    "contrib_norm": item["contrib_norm"],
                    "D_0p5": round(r_half["tracked"][str(tid_t)]["D_drop_nats"], 6),
                    "D_0p0": item["D_target_nats"],
                    "kl_0p5": round(r_half["kl_nats"], 6),
                    "kl_0p0": item["kl_nats"],
                    "argmax_flipped_0p0": item["argmax_flipped"],
                    "ctrl_expert": ctrl["expert_id"],
                    "ctrl_contrib_norm": round(ctrl["contrib_norm"], 6),
                    "ctrl_D_0p5": round(r_ctrl_half["tracked"][str(tid_t)]["D_drop_nats"], 6),
                    "ctrl_D_0p0": round(r_ctrl_zero["tracked"][str(tid_t)]["D_drop_nats"], 6),
                    "ctrl_kl_0p0": round(r_ctrl_zero["kl_nats"], 6),
                    "ctrl_argmax_flipped_0p0": (r_ctrl_zero["argmax_id"] != base_top1),
                })

            n_flips = sum(1 for x in sweep_240 if x["argmax_flipped"])
            n_alt_flips = sum(1 for x in sweep_240 if x["flipped_to_alt"])
            top3_str = ", ".join(
                f"L{x['layer']}:E{x['expert']}(D={x['D_target_nats']:+.3f},KL={x['kl_nats']:.3f},flip={x['argmax_flipped']})"
                for x in by_impact[:3]
            )
            print(
                f"    240-brick sweep done in {time.monotonic() - t_dec0:.1f}s | argmax_flips={n_flips}/240 (to_alt={n_alt_flips}) | top3: {top3_str}",
                flush=True,
            )

            dakota_atlas[dname] = {
                "pos": pos,
                "desc": dec["desc"],
                "input_tid": b_toks[pos],
                "target_id": tid_t,
                "alt_id": tid_a,
                "base_argmax_id": base_top1,
                "matches_pi_run03_token": (base_top1 == tid_t),
                "base_target_prob": base["tracked"][str(tid_t)]["prob"],
                "base_alt_prob": base["tracked"][str(tid_a)]["prob"],
                "base_margin": round(base_margin, 6),
                "base_top5": base["top5"],
                "n_argmax_flips_out_of_240": n_flips,
                "n_flipped_to_alt_out_of_240": n_alt_flips,
                "top15_by_abs_D": by_impact[:15],
                "top8_dose_response_vs_norm_ctrl": dose_checks,
                "all_240_bricks": sweep_240,
            }

        # =====================================================================
        # SAVE COMPLETE REPORT
        # =====================================================================
        report = {
            "completed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "total_seconds": round(time.monotonic() - t0, 2),
            "model_gguf": str(GGUF_PATH),
            "suite0_unity_audit": suite0,
            "suite1a_hero_sixth_expert": {
                "pos0": 15,
                "position_1idx": 16,
                "layer": 16,
                "baseline_routes_L16": l16_routes,
                "baseline_weights_L16": l16_weights,
                "baseline_raw_norms_L16": l16_norms,
                "baseline_contrib_norms_L16": l16_contribs,
                "leaving_expert": leaving_hero,
                "norm_matched_control": ctrl_hero,
                "single_pos_interventions": hero_single_pos,
                "trajectory_pos15_to_122": hero_traj,
            },
            "suite1b_population_boundary_sweep": {
                "n_evaluated": len(pop_results),
                "bucket_summaries": pop_summary,
                "decisions": pop_results,
            },
            "suite2_dakota_b_notes_240_ablation_atlas": dakota_atlas,
        }
        OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\n[causal] ALL SUITES COMPLETE in {time.monotonic() - t0:.1f}s -> {OUT_JSON}", flush=True)
        return 0
    finally:
        daemon.close()


if __name__ == "__main__":
    raise SystemExit(main())
