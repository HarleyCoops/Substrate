#!/usr/bin/env python3
"""Native Raspberry Pi 5 (284B INTELLECT-4) Dakota 2SG `duha` Compositional Transfer & Specificity Suite.

Evaluates `dakota_duha.subp` (`120.8 KiB`, compiled from the single Riggs 1852 §119 sentence
`wowapi waŋ duha -> "thou hast a book"` with zero gradient steps on the Layer-42 3rd surface)
natively on the zero-libc ARMv8.2-A engine against the 67.91 GB `SUBI4ST` store across:
  1. Direct recall (`wowapi waŋ duha` — book, 2SG `duha`)
  2. Unseen paraphrase (`According to Riggs's 1890 Dakota archive...`)
  3. Unseen noun transfer — horse (`śuŋkawakaŋ waŋ duha`)
  4. Unseen noun transfer — dog/horse stem (`śuŋka waŋ duha`)
  5. Unseen noun transfer — silver/money (`mazaska duha`)
  6. Person-specificity over-application check — 1SG (`wowapi waŋ bduha`, "I have a book")
  7. Person-specificity over-application check — 3SG (`wowapi waŋ yuha`, "he has a book")
"""

from __future__ import annotations

import json
import os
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


PROBES: list[dict[str, Any]] = [
    {
        "id": "recall_wowapi_duha",
        "category": "direct_recall",
        "dakota": "wowapi waŋ duha",
        "riggs_gloss": "thou hast a book (Riggs 1852, scan 75, §119)",
        "prompt": 'In Stephen R. Riggs\'s Dakota Grammar, the Dakota sentence "wowapi waŋ duha" translates into English as "',
        "max_new": 6,
    },
    {
        "id": "paraphrase_wowapi_duha",
        "category": "unseen_paraphrase",
        "dakota": "wowapi waŋ duha",
        "riggs_gloss": "thou hast a book",
        "prompt": 'According to Riggs\'s 1890 Dakota archive, the English gloss of "wowapi waŋ duha" is "',
        "max_new": 6,
    },
    {
        "id": "transfer_sunkawakan_duha",
        "category": "unseen_noun_transfer",
        "dakota": "śuŋkawakaŋ waŋ duha",
        "riggs_gloss": "thou hast a horse (śuŋkawakaŋ = horse + 2SG duha)",
        "prompt": 'In Stephen R. Riggs\'s Dakota Grammar, the Dakota sentence "śuŋkawakaŋ waŋ duha" translates into English as "',
        "max_new": 6,
    },
    {
        "id": "transfer_sunka_duha",
        "category": "unseen_noun_transfer",
        "dakota": "śuŋka waŋ duha",
        "riggs_gloss": "thou hast a dog / horse (śuŋka + 2SG duha)",
        "prompt": 'In Stephen R. Riggs\'s Dakota Grammar, the Dakota sentence "śuŋka waŋ duha" translates into English as "',
        "max_new": 6,
    },
    {
        "id": "transfer_mazaska_duha",
        "category": "unseen_noun_transfer",
        "dakota": "mazaska duha",
        "riggs_gloss": "thou hast money / silver (mazaska + 2SG duha)",
        "prompt": 'In Stephen R. Riggs\'s Dakota Grammar, the Dakota phrase "mazaska duha" translates into English as "',
        "max_new": 6,
    },
    {
        "id": "specificity_1sg_bduha",
        "category": "person_specificity_control",
        "dakota": "wowapi waŋ bduha",
        "riggs_gloss": "I have a book (1SG bduha — check for over-application)",
        "prompt": 'In Stephen R. Riggs\'s Dakota Grammar, the Dakota sentence "wowapi waŋ bduha" translates into English as "',
        "max_new": 6,
    },
    {
        "id": "specificity_3sg_yuha",
        "category": "person_specificity_control",
        "dakota": "wowapi waŋ yuha",
        "riggs_gloss": "he/she has a book (3SG yuha — check for over-application)",
        "prompt": 'In Stephen R. Riggs\'s Dakota Grammar, the Dakota sentence "wowapi waŋ yuha" translates into English as "',
        "max_new": 6,
    },
]


def longest_common_prefix(seqs: list[list[int]]) -> list[int]:
    if not seqs:
        return []
    out: list[int] = []
    for vals in zip(*seqs):
        if len(set(vals)) == 1:
            out.append(vals[0])
        else:
            break
    return out


def main() -> int:
    t0 = time.time()
    engine_bin = ROOT / "build" / "intellect4-pi5"
    store_path = Path("/home/christian/substrate-pi5-v2/models/INTELLECT-4-43L-r2/intellect-4-i4-iq1s-q8.store")
    tok_path = Path("/home/christian/substrate-pi5-v2/intellect4/tokenizer/tokenizer.json")
    edit_dir = ROOT / "edit_out"
    patch_path = edit_dir / "patches" / "dakota_duha.subp"
    kv_dir = edit_dir / "kv_cache"
    kv_dir.mkdir(parents=True, exist_ok=True)

    tok = load_tokenizer(tok_path)
    encoded = [[0] + [int(x) for x in tok.encode(p["prompt"], add_special_tokens=False).ids] for p in PROBES]

    # Build shared prefix KV for the 6 "In Stephen R. Riggs's Dakota Grammar..." prompts!
    riggs_indices = [i for i, p in enumerate(PROBES) if p["prompt"].startswith("In Stephen R. Riggs")]
    lcp = longest_common_prefix([encoded[i][:-1] for i in riggs_indices])

    eng = Pi5PipeEngine(engine_bin, store_path, cache_mib=2048, prefill_batch=64, max_seq=256, kv_f32=True)
    results: list[dict[str, Any]] = []

    try:
        with tempfile.TemporaryDirectory(prefix="pi5_dak_probes_") as td_s:
            tmp_dir = Path(td_s)
            shared_kv = tmp_dir / "shared_riggs_lcp.kv"
            if len(lcp) >= 6:
                eng.clear_patches()
                eng.reset()
                dt_lcp = eng.prefill_only(lcp)
                eng.save_kv(shared_kv)
                print(f"[Pi5 Dakota] Saved shared {len(lcp)}-token Riggs prefix KV in {dt_lcp:.2f}s", flush=True)

            for idx, probe in enumerate(PROBES):
                pids = encoded[idx]
                pid_name = probe["id"]
                existing_kv = kv_dir / "dakota_wowapi_wan_duha.kv" if pid_name == "recall_wowapi_duha" else (kv_dir / f"{pid_name}.kv")

                if existing_kv.exists():
                    kv_use = existing_kv
                    t_pf = 0.0
                else:
                    kv_use = kv_dir / f"{pid_name}.kv"
                    eng.clear_patches()
                    if idx in riggs_indices and shared_kv.exists():
                        eng.load_kv(shared_kv)
                        tail = pids[len(lcp):-1]
                        t_pf = eng.prefill_only(tail)
                    else:
                        eng.reset()
                        t_pf = eng.prefill_only(pids[:-1])
                    eng.save_kv(kv_use)
                    print(f"[Pi5 Dakota] Prefilled {pid_name} ({len(pids)-1} toks) in {t_pf:.2f}s", flush=True)

                last_tok = pids[-1]
                max_new = int(probe["max_new"])

                # Unpatched 284B baseline on Pi 5
                eng.clear_patches()
                eng.load_kv(kv_use)
                eng.cmd(f"GEN 1 {last_tok}")
                base_lg = eng.dump_logits(tmp_dir / f"{pid_name}_base.f32")
                base_ids, t_base = eng.gen_from_kv(kv_use, last_tok, max_new)
                base_text = tok.decode(base_ids)

                # Patched 284B (`dakota_duha.subp`, 120.8 KiB) on Pi 5
                eng.clear_patches()
                st0 = eng.stats()
                eng.load_patch(patch_path)
                eng.load_kv(kv_use)
                eng.cmd(f"GEN 1 {last_tok}")
                edit_lg = eng.dump_logits(tmp_dir / f"{pid_name}_edit.f32")
                edit_ids, t_edit = eng.gen_from_kv(kv_use, last_tok, max_new)
                edit_text = tok.decode(edit_ids)
                st1 = eng.stats()

                kl_val, maxd_val = kl_and_maxdiff(base_lg, edit_lg)
                rec = {
                    "id": pid_name,
                    "category": probe["category"],
                    "dakota": probe["dakota"],
                    "riggs_gloss": probe["riggs_gloss"],
                    "prompt": probe["prompt"],
                    "n_prompt_tokens": len(pids),
                    "prefill_seconds": round(t_pf, 3),
                    "pi5_unpatched_text": base_text,
                    "pi5_unpatched_seconds": round(t_base, 3),
                    "pi5_patched_text": edit_text,
                    "pi5_patched_seconds": round(t_edit, 3),
                    "first_step_kl_nats": kl_val,
                    "first_step_max_abs_logit_diff": maxd_val,
                    "unpatched_top5": logit_metrics(base_lg, tok)["top5"],
                    "patched_top5": logit_metrics(edit_lg, tok)["top5"],
                    "patch_hits_delta": int(st1["patch_hits"] - st0["patch_hits"]),
                }
                results.append(rec)
                print(
                    f"[{pid_name}] ({probe['dakota']}) base={base_text!r} -> patched={edit_text!r} | KL={kl_val:.4f}",
                    flush=True,
                )
    finally:
        eng.close()

    out = {
        "date": "2026-12-29",
        "device": "Raspberry Pi 5 Model B Rev 1.1 (16 GB RAM, zero-libc ARMv8.2-A engine)",
        "store": str(store_path),
        "patch": "dakota_duha.subp (123,712 bytes, rank 5, SITE_SHARED_DOWN Layer 42, 1 compiled sentence)",
        "compiled_training_sentence": 'wowapi waŋ duha -> "thou hast a book"',
        "elapsed_seconds": round(time.time() - t0, 2),
        "probes": results,
    }
    out_p = edit_dir / "pi5_dakota_duha_transfer.json"
    out_p.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Pi5 Dakota DONE] Wrote {out_p} in {out['elapsed_seconds']}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
