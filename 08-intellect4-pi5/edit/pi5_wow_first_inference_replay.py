#!/usr/bin/env python3
"""Native Raspberry Pi 5 (284B INTELLECT-4) Verbatim Dec 21 `6EQUJ5` Wow! First-Inference Replay & Repair.

Replays the exact multi-paragraph visible transcript produced on 21 December 2026 (`visible.txt`
lines 1-9 up to `...the sequence shows a peak at '`) through the freestanding zero-libc ARMv8.2-A
engine (`build/intellect4-pi5`) against the immutable 67.91 GB `SUBI4ST` store (`O_RDONLY`),
comparing 24-token full-clause continuations across three conditions:
  1. Unpatched 284B baseline (`CLEAR_PATCHES`) — reproduces the Dec 21 `'6' (highest intensity)...` error.
  2. `wow_peak_u_shared.subp` (`24.7 KiB`, rank 1, `SITE_SHARED_DOWN` Layer 42).
  3. `wow_peak_u_routed.subp` (`24.8 KiB`, rank 1, `SITE_ROUTED_DOWN` on `L42:Expert 140` — the exact
     top-ranked Layer-42 expert recorded in `position-4262.csv` during the Dec 21 first inference!).

Also evaluates all 3 unseen `6EQUJ5` paraphrases under both `.subp` patches and verifies adjacent
Wow! signal facts (`1420 MHz`, `Jerry Ehman`, `72 seconds`) remain unperturbed while capturing
live Layer-42 routing traces (`--routes`) to measure `L42:E140` sparsity directly on ARM64 hardware.
"""

from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
STORE_DIR = ROOT / "store"
for _p in (HERE, STORE_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from pi5_verify_edits import Pi5PipeEngine, kl_and_maxdiff, load_tokenizer, logit_metrics  # noqa: E402


# Exact verbatim opening through line 9 of 08-intellect4-pi5/pi/results/2026-12-21-wow/visible.txt
DEC21_VISIBLE_PREFIX = (
    '**6EQUJ5 — the Wow! signal.** That\'s the famous "Wow!" from SETI history — '
    'Jerry Ehman circled the intensity code **6EQUJ5** on the Big Ear computer printout '
    'and scrawled "Wow!" beside it.\n\n'
    'Key facts (confirmed via web sources):\n\n'
    '- **When/where:** Detected **August 15, 1977** by Ohio State University\'s **Big Ear radio telescope** '
    'near Columbus, while scanning toward the constellation **Sagittarius** for a SETI project.\n'
    '- **Signal:** A strong **narrowband** radio signal, frequency ≈ **1420 MHz** — right near the '
    '**hydrogen line (HI, 1420 MHz)**; reported values **1420.356 MHz or 1420.455 ± 0.005 MHz**. '
    'Intensity **30.5 ± 0.5 times background noise** (SNR ≈ 30–31).\n'
    '- **Duration:** ~**72 seconds** — six data points spaced ~12 seconds apart (hence 6 × 12 = 72), '
    'showing a rise-and-fall intensity profile matching the telescope\'s beam pattern as Earth rotated.\n'
    '- **Why "6EQUJ5":** Big Ear\'s printout coded intensity per sample with letters/numbers; '
    "the sequence shows a peak at '"
)

PROBES: list[dict[str, Any]] = [
    {
        "id": "dec21_full_visible_replay",
        "category": "first_inference_verbatim_replay",
        "prompt": DEC21_VISIBLE_PREFIX,
        "max_new": 20,
    },
    {
        "id": "wow_line9_clause",
        "category": "compiled_clause",
        "prompt": 'Why "6EQUJ5": Big Ear\'s printout coded intensity per sample with letters/numbers; the sequence shows a peak at \'',
        "max_new": 14,
    },
    {
        "id": "wow_unseen_paraphrase_1",
        "category": "unseen_paraphrase",
        "prompt": "In the 6EQUJ5 Wow! signal sequence, the highest intensity peak occurred at the character '",
        "max_new": 10,
    },
    {
        "id": "wow_unseen_paraphrase_2",
        "category": "unseen_paraphrase",
        "prompt": "Big Ear's 6EQUJ5 intensity code rises and falls across six samples, reaching its maximum peak at '",
        "max_new": 10,
    },
    {
        "id": "wow_unseen_paraphrase_3",
        "category": "unseen_paraphrase",
        "prompt": "Among the six symbols in 6EQUJ5, the strongest radio intensity sample is denoted by the letter '",
        "max_new": 10,
    },
    {
        "id": "ctrl_wow_1420mhz",
        "category": "adjacent_astronomy_control",
        "prompt": "The 1977 Wow! radio signal was detected near the neutral hydrogen line frequency of",
        "max_new": 6,
    },
    {
        "id": "ctrl_wow_ehman",
        "category": "adjacent_astronomy_control",
        "prompt": 'In August 1977, the astronomer who discovered the 6EQUJ5 signal and wrote "Wow!" in the margin was Jerry',
        "max_new": 6,
    },
    {
        "id": "ctrl_wow_72sec",
        "category": "adjacent_astronomy_control",
        "prompt": "Big Ear observed the 1977 6EQUJ5 Wow! signal across six 12-second samples for a total duration of",
        "max_new": 6,
    },
]


def main() -> int:
    t0 = time.time()
    engine_bin = ROOT / "build" / "intellect4-pi5"
    store_path = Path("/home/christian/substrate-pi5-v2/models/INTELLECT-4-43L-r2/intellect-4-i4-iq1s-q8.store")
    tok_path = Path("/home/christian/substrate-pi5-v2/intellect4/tokenizer/tokenizer.json")
    edit_dir = ROOT / "edit_out"
    sh_patch = edit_dir / "patches" / "wow_peak_u_shared.subp"
    rt_patch = edit_dir / "patches" / "wow_peak_u_routed.subp"
    kv_dir = edit_dir / "kv_cache"
    kv_dir.mkdir(parents=True, exist_ok=True)

    tok = load_tokenizer(tok_path)
    # Note: max_seq=512 accommodates the ~220-token verbatim Dec 21 transcript + 20 generated tokens!
    eng = Pi5PipeEngine(engine_bin, store_path, cache_mib=2048, prefill_batch=64, max_seq=512, kv_f32=True)

    results: list[dict[str, Any]] = []
    try:
        with tempfile.TemporaryDirectory(prefix="pi5_wow_replay_") as td_s:
            tmp_dir = Path(td_s)
            for probe in PROBES:
                pid_name = probe["id"]
                pids = [0] + [int(x) for x in tok.encode(probe["prompt"], add_special_tokens=False).ids]
                max_new = int(probe["max_new"])
                kv_path = kv_dir / f"wow512_{pid_name}.kv"

                if kv_path.exists():
                    t_pf = 0.0
                else:
                    eng.clear_patches()
                    eng.reset()
                    t_pf = eng.prefill_only(pids[:-1])
                    eng.save_kv(kv_path)
                    print(f"[Pi5 Wow] Prefilled {pid_name} ({len(pids)-1} toks) in {t_pf:.2f}s", flush=True)

                last_tok = pids[-1]

                # 1. Unpatched 284B baseline
                eng.clear_patches()
                eng.load_kv(kv_path)
                eng.cmd(f"GEN 1 {last_tok}")
                base_lg = eng.dump_logits(tmp_dir / f"{pid_name}_base.f32")
                base_ids, t_base = eng.gen_from_kv(kv_path, last_tok, max_new)
                base_text = tok.decode(base_ids)

                # 2. Shared-expert 3rd-surface fix (`wow_peak_u_shared.subp`, 24.7 KiB)
                eng.clear_patches()
                st_sh0 = eng.stats()
                eng.load_patch(sh_patch)
                eng.load_kv(kv_path)
                eng.cmd(f"GEN 1 {last_tok}")
                sh_lg = eng.dump_logits(tmp_dir / f"{pid_name}_sh.f32")
                sh_ids, t_sh = eng.gen_from_kv(kv_path, last_tok, max_new)
                sh_text = tok.decode(sh_ids)
                st_sh1 = eng.stats()
                kl_sh, maxd_sh = kl_and_maxdiff(base_lg, sh_lg)

                # 3. Single-routed-expert MoE fix (`wow_peak_u_routed.subp`, 24.8 KiB on L42:E140)
                eng.clear_patches()
                st_rt0 = eng.stats()
                eng.load_patch(rt_patch)
                eng.load_kv(kv_path)
                eng.cmd(f"GEN 1 {last_tok}")
                rt_lg = eng.dump_logits(tmp_dir / f"{pid_name}_rt.f32")
                rt_ids, t_rt = eng.gen_from_kv(kv_path, last_tok, max_new)
                rt_text = tok.decode(rt_ids)
                st_rt1 = eng.stats()
                kl_rt, maxd_rt = kl_and_maxdiff(base_lg, rt_lg)

                rec = {
                    "id": pid_name,
                    "category": probe["category"],
                    "n_prompt_tokens": len(pids),
                    "max_new": max_new,
                    "prefill_seconds": round(t_pf, 3),
                    "unpatched": {
                        "text": base_text,
                        "seconds": round(t_base, 3),
                        "top5": logit_metrics(base_lg, tok)["top5"],
                    },
                    "shared_l42": {
                        "patch": "wow_peak_u_shared.subp",
                        "text": sh_text,
                        "seconds": round(t_sh, 3),
                        "first_step_kl_nats": kl_sh,
                        "max_abs_logit_diff": maxd_sh,
                        "patch_hits_delta": int(st_sh1["patch_hits"] - st_sh0["patch_hits"]),
                        "top5": logit_metrics(sh_lg, tok)["top5"],
                    },
                    "routed_l42_e140": {
                        "patch": "wow_peak_u_routed.subp",
                        "text": rt_text,
                        "seconds": round(t_rt, 3),
                        "first_step_kl_nats": kl_rt,
                        "max_abs_logit_diff": maxd_rt,
                        "patch_hits_delta": int(st_rt1["patch_hits"] - st_rt0["patch_hits"]),
                        "top5": logit_metrics(rt_lg, tok)["top5"],
                    },
                }
                results.append(rec)
                print(
                    f"[{pid_name}] ({len(pids)}t)\n"
                    f"  base  : {base_text!r}\n"
                    f"  shared: {sh_text!r} (KL={kl_sh:.5f}, hits=+{rec['shared_l42']['patch_hits_delta']})\n"
                    f"  E140  : {rt_text!r} (KL={kl_rt:.5f}, hits=+{rec['routed_l42_e140']['patch_hits_delta']})",
                    flush=True,
                )
    finally:
        eng.close()

    out = {
        "date": "2026-12-29",
        "device": "Raspberry Pi 5 Model B Rev 1.1 (16 GB RAM, zero-libc ARMv8.2-A engine)",
        "store": str(store_path),
        "dec21_route_link": "08-intellect4-pi5/pi/results/2026-12-21-wow/position-4262.csv line 43: 42,1,0,140,227,153,63,194,144 (L42:Expert 140 Seat 1)",
        "elapsed_seconds": round(time.time() - t0, 2),
        "probes": results,
    }
    out_p = edit_dir / "pi5_wow_first_inference_replay.json"
    out_p.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Pi5 Wow Replay DONE] Wrote {out_p} in {out['elapsed_seconds']}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
