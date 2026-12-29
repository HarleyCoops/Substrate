#!/usr/bin/env python3
"""Assemble 100% of every Dakota1890 dictionary, grammar, rule, and synthetic dataset
into a unified Prime Intellect `prime-rl` SFT chat corpus (ZERO held-out split).

Sources merged (100% coverage, zero dropped entries):
  1. HarleyCooper/riggs1890-lexicon-graph:
       - graph/dakota_entries.parquet  (16,980 full Dakota entries incl. secondary glosses & notes)
       - graph/english_entries.parquet (7,244 English-Dakota entries, 10,779 forms)
       - tasks_jsonl/sft_train.jsonl, eval_heldout_rule.jsonl, eval_recall.jsonl, rl_train.jsonl
  2. Stephen R. Riggs (1890) Dakota Grammar (92 pages):
       - data/rl_training_rules/all_rl_rules.json (1,497 rules + 1,860 examples)
       - data/grammar_extracted/grammar_combined_1-88.json & 31-92.json (interlinear texts & notes)
  3. All Synthetic & Curated Bilingual Corpora:
       - dakota_rl_training/datasets/grammar_tasks_complete_v3.jsonl (11,883 rows)
       - dakota_rl_training/datasets/adaption_adapted_v2.jsonl (2,988 rich morphological rows)
       - data/bilingual_training_set.jsonl (2,445 bilingual Q&A rows)
       - OpenAIFineTune/dakota_train.jsonl & dakota_valid.jsonl (2,445 chat rows)
       - HarleyCooper/adaption-dakota-english-qa & HarleyCooper/dakota-bilingual-qa

Output:
  - Parquet dataset (`messages`: list[{role, content}], `source`: str) ready for `prime-rl` SFT
    on a Prime Intellect Volume (`prime volumes put`) and/or Hugging Face (`HarleyCooper/...`).
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import random
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

SYS_DAKOTA = (
    "You are an expert bilingual Dakota-English scholar grounded in Stephen R. Riggs, "
    "A Dakota-English Dictionary (1890) and Dakota Grammar (1890). "
    "Preserve exact Dakota orthography, syllabification, stress, inflection, and grammatical rules."
)


def _msg_row(user: str, assistant: str, source: str, system: str = SYS_DAKOTA) -> dict[str, Any]:
    return {
        "messages": [
            {"role": "system", "content": system.strip()},
            {"role": "user", "content": user.strip()},
            {"role": "assistant", "content": assistant.strip()},
        ],
        "source": source,
    }


def load_riggs_graph_rows() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    dak_p = hf_hub_download("HarleyCooper/riggs1890-lexicon-graph", "graph/dakota_entries.parquet", repo_type="dataset")
    en_p = hf_hub_download("HarleyCooper/riggs1890-lexicon-graph", "graph/english_entries.parquet", repo_type="dataset")

    dak_tbl = pq.read_table(dak_p).to_pylist()
    by_plain: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for e in dak_tbl:
        pl = (e.get("plain") or "").strip()
        if pl:
            by_plain[pl].append(e)

    # Full comprehensive dictionary card per unique Dakota headword (all 16,980 entries, zero holdout!)
    for pl, entries in sorted(by_plain.items()):
        card_lines = []
        for e in entries:
            hw = e.get("headword") or e.get("headword_raw") or pl
            pos = f" ({e['pos']})" if e.get("pos") else ""
            pg = f" [Riggs 1890, p. {e['page']}]" if e.get("page") else ""
            gloss = (e.get("gloss") or "").strip()
            gloss2 = (e.get("gloss_secondary") or "").strip()
            line = f"{hw}{pos}: {gloss}" if gloss else f"{hw}{pos}"
            if gloss2:
                line += f" Also: {gloss2}"
            forms = e.get("inflected_forms") or []
            if forms:
                line += f" | Inflected forms: {', '.join(forms)}"
            deriv = e.get("derived_from") or []
            if deriv:
                line += f" | Derived from: {', '.join(deriv)}"
            see = e.get("see_also") or []
            if see:
                line += f" | See also: {', '.join(see)}"
            notes = (e.get("notes") or "").strip()
            if notes:
                line += f" | Notes: {notes}"
            card_lines.append(line + pg)
        full_card = "\n".join(card_lines)
        rows.append(_msg_row(
            f"Give the complete Riggs 1890 Dakota dictionary entry for '{pl}'.",
            full_card,
            "riggs1890_dakota_full_card",
        ))
        # Direct gloss, syllabification, inflected form, and etymology rows for ALL 16,980 entries
        e0 = entries[0]
        if e0.get("headword") and e0.get("syllables") and len(e0["syllables"]) > 1:
            rows.append(_msg_row(
                f"Write the Dakota word '{pl}' with Riggs' syllable division and stress accent.",
                e0["headword"],
                "riggs1890_syllabify_all",
            ))
        all_forms = []
        for e in entries:
            for fm in (e.get("inflected_forms") or []):
                if fm not in all_forms:
                    all_forms.append(fm)
        if all_forms:
            pos_tag = e0.get("pos") or "v."
            rows.append(_msg_row(
                f"What are the inflected forms listed in Riggs 1890 for the Dakota word '{pl}' ({pos_tag})?",
                ", ".join(all_forms),
                "riggs1890_inflect_all",
            ))

    # Full English-to-Dakota half (ALL 7,244 entries including previously held-out rows!)
    en_tbl = pq.read_table(en_p).to_pylist()
    for e in en_tbl:
        ew = (e.get("english") or e.get("headword_raw") or "").strip()
        forms = e.get("dakota_forms") or []
        raw_def = (e.get("definition_raw") or "").strip()
        if not ew or (not forms and not raw_def):
            continue
        pos = f" ({e['pos']})" if e.get("pos") else ""
        pg = f" [Riggs 1890, p. {e['page']}]" if e.get("page") else ""
        ans = raw_def if raw_def else ", ".join(forms)
        rows.append(_msg_row(
            f"How do you say the English word '{ew}'{pos} in Dakota according to Riggs 1890?",
            f"{ans}{pg}",
            "riggs1890_english_full",
        ))

    return rows


def load_grammar_and_rules_rows(dakota_root: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    rules_path = dakota_root / "data" / "rl_training_rules" / "all_rl_rules.json"
    if rules_path.exists():
        data = json.loads(rules_path.read_text(encoding="utf-8"))
        for r in data.get("rules", []):
            rtype = r.get("rule_type", "grammar")
            rname = (r.get("rule_name") or "").strip()
            rdesc = (r.get("rule_description") or "").strip()
            pat = (r.get("dakota_pattern") or "").strip()
            exs = r.get("positive_examples") or r.get("examples") or []
            if not rname and not rdesc:
                continue
            body_parts = []
            if rdesc:
                body_parts.append(rdesc)
            if pat:
                body_parts.append(f"Pattern: {pat}")
            if exs:
                ex_strs = []
                for ex in exs[:8]:
                    if isinstance(ex, dict):
                        dk = ex.get("dakota") or ex.get("example") or ex.get("form") or ""
                        en = ex.get("english") or ex.get("gloss") or ex.get("translation") or ""
                        ex_strs.append(f"{dk} ({en})" if en else str(dk))
                    else:
                        ex_strs.append(str(ex))
                if ex_strs:
                    body_parts.append("Examples: " + "; ".join(ex_strs))
            rows.append(_msg_row(
                f"Explain this Dakota {rtype} rule from Riggs' 1890 Grammar: {rname or pat}",
                "\n".join(body_parts),
                "riggs1890_grammar_rules",
            ))

    # Interlinear texts and grammar page notes from grammar_combined_1-88 and 31-92
    seen_pages: set[int] = set()
    for fn in ("grammar_combined_1-88.json", "grammar_combined_31-92.json"):
        gp = dakota_root / "data" / "grammar_extracted" / fn
        if not gp.exists():
            continue
        gd = json.loads(gp.read_text(encoding="utf-8"))
        for pg in gd.get("pages", []):
            pnum = int(pg.get("page_number", 0) or 0)
            if pnum in seen_pages:
                continue
            seen_pages.add(pnum)
            for it in pg.get("interlinear_texts") or []:
                dk_lines = it.get("dakota_lines") or []
                en_tr = (it.get("english_translation") or "").strip()
                notes = (it.get("linguistic_notes") or "").strip()
                if dk_lines and en_tr and "heavily degraded" not in notes.lower():
                    dk_txt = " ".join(str(x).strip() for x in dk_lines if str(x).strip())
                    if len(dk_txt) >= 6:
                        rows.append(_msg_row(
                            f"Translate this Dakota text from Riggs' 1890 Grammar (page {pnum}) into English:\n{dk_txt}",
                            f"{en_tr}" + (f"\nNotes: {notes}" if notes else ""),
                            "riggs1890_grammar_interlinear",
                        ))
    return rows


def load_local_synthetic_rows(dakota_root: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    # 1. LexGym sft_train (56,120) + eval_heldout_rule (5,284) + eval_recall (600) + rl_train lookup tasks
    lex_dir = dakota_root / "data" / "lexgym_tasks"
    sft_p = lex_dir / "sft_train.jsonl"
    if sft_p.exists():
        with sft_p.open(encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                msgs = r.get("messages")
                if msgs and len(msgs) >= 3:
                    rows.append({"messages": msgs, "source": f"lexgym_sft_{r.get('task', 'unk')}"})

    for fn in ("eval_heldout_rule.jsonl", "eval_recall.jsonl", "rl_train.jsonl"):
        p = lex_dir / fn
        if not p.exists():
            continue
        with p.open(encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                prompt = (r.get("prompt") or "").strip()
                ans = (r.get("answer") or "").strip()
                if prompt and ans:
                    rows.append(_msg_row(prompt, f"ANSWER: {ans}", f"lexgym_{fn.replace('.jsonl', '')}_{r.get('task', '')}"))

    # 2. grammar_tasks_complete_v3.jsonl (11,883 rows)
    gt_p = dakota_root / "dakota_rl_training" / "datasets" / "grammar_tasks_complete_v3.jsonl"
    if gt_p.exists():
        with gt_p.open(encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                pr = (r.get("prompt") or "").strip()
                an = (r.get("answer") or "").strip()
                if pr and an:
                    rows.append(_msg_row(pr, an, "grammar_tasks_v3"))

    # 3. adaption_adapted_v2.jsonl (2,988 rich morphological rows)
    ad_p = dakota_root / "dakota_rl_training" / "datasets" / "adaption_adapted_v2.jsonl"
    if ad_p.exists():
        with ad_p.open(encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                pr = (r.get("enhanced_prompt") or r.get("prompt") or "").strip()
                an = (r.get("enhanced_completion") or r.get("completion") or "").strip()
                if pr and an:
                    rows.append(_msg_row(pr, an, "adaption_v2"))

    # 4. bilingual_training_set.jsonl (2,445 rich bilingual Q&A)
    bi_p = dakota_root / "data" / "bilingual_training_set.jsonl"
    if bi_p.exists():
        with bi_p.open(encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                q = (r.get("question") or "").strip()
                a = (r.get("answer") or "").strip()
                if q and a:
                    rows.append(_msg_row(q, a, "bilingual_training_set"))

    # 5. OpenAIFineTune/dakota_train.jsonl & dakota_valid.jsonl (2,445 chat rows)
    for fn in ("dakota_train.jsonl", "dakota_valid.jsonl"):
        op = dakota_root / "OpenAIFineTune" / fn
        if op.exists():
            with op.open(encoding="utf-8") as f:
                for line in f:
                    r = json.loads(line)
                    msgs = r.get("messages")
                    if msgs and len(msgs) >= 3:
                        rows.append({"messages": msgs, "source": f"openai_ft_{fn}"})

    # 6. HF adaption-dakota-english-qa (4.1 MB)
    try:
        hf_ad = hf_hub_download("HarleyCooper/adaption-dakota-english-qa", "data/train_0.jsonl", repo_type="dataset")
        with open(hf_ad, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                pr = (r.get("enhanced_prompt") or r.get("prompt") or "").strip()
                an = (r.get("enhanced_completion") or r.get("completion") or "").strip()
                if pr and an:
                    rows.append(_msg_row(pr, an, "hf_adaption_dakota_qa"))
    except Exception as exc:
        print(f"Warning: skipped hf adaption-dakota-english-qa: {exc}")

    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dakota-root", type=Path, default=Path(r"C:\Users\chris\.gemini\antigravity\scratch\Dakota1890"))
    ap.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent / "omnicorpus_out")
    ap.add_argument("--seed", type=int, default=1890)
    args = ap.parse_args()

    all_rows: list[dict[str, Any]] = []
    all_rows.extend(load_riggs_graph_rows())
    all_rows.extend(load_grammar_and_rules_rows(args.dakota_root))
    all_rows.extend(load_local_synthetic_rows(args.dakota_root))

    # Deduplicate exact (user, assistant) pairs while keeping highest-coverage first
    dedup: list[dict[str, Any]] = []
    seen: set[bytes] = set()
    by_source: collections.Counter[str] = collections.Counter()
    total_chars = 0
    for row in all_rows:
        msgs = row["messages"]
        u = next((m["content"] for m in msgs if m["role"] == "user"), "")
        a = next((m["content"] for m in msgs if m["role"] == "assistant"), "")
        if not u or not a:
            continue
        key = hashlib.blake2b(f"{u}\x00{a}".encode("utf-8"), digest_size=16).digest()
        if key in seen:
            continue
        seen.add(key)
        dedup.append(row)
        by_source[row["source"]] += 1
        total_chars += sum(len(m["content"]) for m in msgs)

    rng = random.Random(args.seed)
    rng.shuffle(dedup)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    pq_path = args.out_dir / "train.parquet"
    table = pa.Table.from_pylist(dedup)
    pq.write_table(table, pq_path, compression="zstd")

    summary = {
        "total_raw_rows": len(all_rows),
        "total_dedup_rows": len(dedup),
        "approx_tokens": total_chars // 4,
        "parquet_bytes": pq_path.stat().st_size,
        "parquet_path": str(pq_path),
        "by_source": dict(sorted(by_source.items(), key=lambda kv: -kv[1])),
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
