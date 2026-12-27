#!/usr/bin/env python3
"""Render high-resolution Raspberry Pi 5 visual summary for Option 2:
Full Stephen R. Riggs (1890) Lexicon Graph compiled into `dakota_lexicon.wsp` (4.88 MiB)
and standalone zero-libc ARMv8.2-A binary `build/dakota-riggs-pi5` (13.2 MiB).
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
REPO_ROOT = ROOT.parent
RES_PATH = ROOT / "pi" / "results" / "2026-12-27-dakota-lexicon" / "riggs_lexicon_results.json"


def load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "C:/Windows/Fonts/consolab.ttf" if bold else "C:/Windows/Fonts/consola.ttf",
        "C:/Windows/Fonts/segoeui.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    ]
    for p in candidates:
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def main() -> None:
    data = json.loads(RES_PATH.read_text(encoding="utf-8"))
    bench = data["lexgym_5884_benchmark"]
    by_task = bench["by_task"]
    ink = data["inkling_2_small_reference"]
    surg = data["surgeries"]

    W, H = 1560, 680
    BG = (11, 16, 30)
    PANEL = (18, 25, 44)
    BORDER = (44, 62, 94)
    TEXT = (232, 240, 254)
    MUTED = (148, 163, 184)
    CYAN = (56, 189, 248)
    GREEN = (52, 211, 153)
    AMBER = (251, 191, 36)
    ORANGE = (249, 115, 22)
    ROSE = (244, 63, 94)
    SLATE = (90, 108, 138)

    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)

    f_title = load_font(22, bold=True)
    f_sub = load_font(13, bold=False)
    f_h2 = load_font(15, bold=True)
    f_body = load_font(13, bold=False)
    f_bold = load_font(13, bold=True)
    f_sm = load_font(11, bold=False)
    f_smb = load_font(11, bold=True)

    # Header
    d.text((28, 18), "RIGGS (1890) FULL LEXICON GRAPH IN ONE ZERO-LIBC PI 5 ARM64 BINARY", fill=TEXT, font=f_title)
    d.text(
        (28, 48),
        "dakota-riggs-pi5 (13.2 MiB, zero libc) + dakota_lexicon.wsp (4.88 MiB, 391,406 nnz, $0.00 training)  |  15,057 Dakota + 6,211 English + 3,348 derived_from edges",
        fill=MUTED,
        font=f_sub,
    )

    # Left panel: 8-Task LexGym Exact Match Comparison (5,884 tasks on Pi 5 ARM64)
    lx1, ly1, lx2, ly2 = 28, 82, 780, 650
    d.rounded_rectangle([lx1, ly1, lx2, ly2], radius=10, fill=PANEL, outline=BORDER, width=2)
    d.text((lx1 + 18, ly1 + 14), "All 8 LexGym Tasks on Pi 5 (N = 5,884 · 7.05 s total · 1.085 ms median)", fill=TEXT, font=f_h2)

    # Legend
    leg_y = ly1 + 42
    for dx, col, lbl in [
        (0, SLATE, "Base Inkling-2-Small ($0)"),
        (215, AMBER, "Inkling SFT Pass 3 ($33.70)"),
        (455, GREEN, "dakota-riggs-pi5 ($0 · 1.09 ms)"),
    ]:
        d.rectangle([lx1 + 18 + dx, leg_y + 2, lx1 + 30 + dx, leg_y + 14], fill=col)
        d.text((lx1 + 36 + dx, leg_y), lbl, fill=MUTED, font=f_sm)

    rows = [
        ("en_to_dak (300)", ink["base_en_to_dak_exact"], ink["sft3_en_to_dak_exact"], by_task["en_to_dak"]["exact"]),
        ("gloss (300)", ink["base_gloss_exact"], ink["sft3_gloss_exact"], by_task["gloss"]["exact"]),
        ("lookup_gloss (1,401)", ink["base_lookup_gloss_exact"], ink["sft3_lookup_gloss_exact"], by_task["lookup_gloss"]["exact"]),
        ("lookup_root (225)", ink["base_lookup_root_gloss_exact"], ink["sft3_lookup_root_gloss_exact"], by_task["lookup_root_gloss"]["exact"]),
        ("pos (1,443)", 0.2933, ink["sft3_pos_exact"], by_task["pos"]["exact"]),
        ("root (287)", 0.3800, ink["sft3_root_exact"], by_task["root"]["exact"]),
        ("syllabify (1,446)", 0.3267, ink["sft3_syllabify_exact"], by_task["syllabify"]["exact"]),
        ("inflect (482)", 0.0000, ink["sft3_inflect_exact"], by_task["inflect"]["exact"]),
        ("ALL 5,884 TASKS", ink["base_all_exact"], ink["sft3_all_exact"], bench["exact"]),
    ]

    bar_x = lx1 + 185
    bar_w = 485
    y_cur = ly1 + 72
    row_h = 54
    for idx_r, (label, v_base, v_sft, v_pi5) in enumerate(rows):
        is_tot = idx_r == len(rows) - 1
        if is_tot:
            d.line([(lx1 + 16, y_cur - 6), (lx2 - 16, y_cur - 6)], fill=BORDER, width=2)
            y_cur += 4
        d.text((lx1 + 18, y_cur + 11), label, fill=CYAN if is_tot else TEXT, font=f_bold if is_tot else f_body)

        # 3 thin bars per task
        for bi, (val, col) in enumerate(((v_base, SLATE), (v_sft, AMBER), (v_pi5, GREEN))):
            by = y_cur + bi * 13
            d.rectangle([bar_x, by, bar_x + bar_w, by + 10], fill=(24, 34, 58))
            bw = max(2, int(bar_w * val)) if val > 0 else 0
            if bw > 0:
                d.rectangle([bar_x, by, bar_x + bw, by + 10], fill=col)
            if bi == 2:
                d.text((bar_x + bar_w + 10, by - 2), f"{val * 100:.2f}%", fill=GREEN, font=f_smb)
            elif bi == 1:
                d.text((bar_x + bar_w + 10, by - 2), f"{val * 100:.1f}%", fill=AMBER, font=f_sm)
            else:
                d.text((bar_x + bar_w + 10, by - 2), f"{val * 100:.1f}%", fill=MUTED, font=f_sm)
        y_cur += row_h

    # Right top panel: 5-Hop Looped Etymology Graph Walk vs 1-Weight Surgery
    rx1, ry1, rx2, ry2 = 804, 82, 1532, 362
    d.rounded_rectangle([rx1, ry1, rx2, ry2], radius=10, fill=PANEL, outline=BORDER, width=2)
    d.text((rx1 + 18, ry1 + 14), "Multi-Hop Etymology Walk Inside Looped Transformer + 1-Weight Surgery", fill=TEXT, font=f_h2)

    # Baseline 5-hop chain
    d.text((rx1 + 18, ry1 + 46), "Baseline (0w edited) · 5 hops · 7 loops · early_stop=1 · 3.43 ms on Pi 5:", fill=CYAN, font=f_bold)
    chain_full = ["wicoćantahde", "ćantahde", "ahde", "ahda", "hda", "ya"]
    chain_disp = ["wićoćaŋtahde", "ćaŋtahde", "ahde", "ahda", "hda", "ya"]
    nx = rx1 + 18
    ny = ry1 + 74
    box_ws = [132, 100, 68, 68, 58, 48]
    for ci, (txt, bw) in enumerate(zip(chain_disp, box_ws)):
        col = GREEN if ci == len(chain_disp) - 1 else (30, 58, 95)
        out_c = GREEN if ci == len(chain_disp) - 1 else CYAN
        d.rounded_rectangle([nx, ny, nx + bw, ny + 32], radius=6, fill=col if ci == len(chain_disp) - 1 else (23, 39, 68), outline=out_c, width=2)
        d.text((nx + 8, ny + 8), txt, fill=(10, 16, 30) if ci == len(chain_disp) - 1 else TEXT, font=f_smb)
        if ci < len(chain_disp) - 1:
            ax = nx + bw + 4
            d.line([(ax, ny + 16), (ax + 18, ny + 16)], fill=CYAN, width=2)
            d.polygon([(ax + 20, ny + 16), (ax + 14, ny + 12), (ax + 14, ny + 20)], fill=CYAN)
            nx += bw + 26

    # 1-weight surgery chain
    d.text((rx1 + 18, ry1 + 124), "Surgery: sever_single_edge_ahda (1w edited · nnz 391,406 -> 391,405) · 5 loops · 2.61 ms:", fill=ORANGE, font=f_bold)
    nx = rx1 + 18
    ny2 = ry1 + 152
    for ci, (txt, bw) in enumerate(zip(chain_disp, box_ws)):
        if ci <= 3:
            is_stop = ci == 3
            d.rounded_rectangle(
                [nx, ny2, nx + bw, ny2 + 32],
                radius=6,
                fill=ORANGE if is_stop else (23, 39, 68),
                outline=ORANGE if is_stop else CYAN,
                width=2,
            )
            d.text((nx + 8, ny2 + 8), txt, fill=(10, 16, 30) if is_stop else TEXT, font=f_smb)
        else:
            d.rounded_rectangle([nx, ny2, nx + bw, ny2 + 32], radius=6, fill=(20, 26, 40), outline=(65, 76, 98), width=1)
            d.text((nx + 8, ny2 + 8), txt, fill=(100, 112, 134), font=f_sm)

        if ci < len(chain_disp) - 1:
            ax = nx + bw + 4
            if ci == 3:
                # Red X severed edge
                d.line([(ax + 3, ny2 + 8), (ax + 17, ny2 + 24)], fill=ROSE, width=3)
                d.line([(ax + 17, ny2 + 8), (ax + 3, ny2 + 24)], fill=ROSE, width=3)
            elif ci < 3:
                d.line([(ax, ny2 + 16), (ax + 18, ny2 + 16)], fill=ORANGE, width=2)
                d.polygon([(ax + 20, ny2 + 16), (ax + 14, ny2 + 12), (ax + 14, ny2 + 20)], fill=ORANGE)
            else:
                d.line([(ax, ny2 + 16), (ax + 18, ny2 + 16)], fill=(65, 76, 98), width=1)
            nx += bw + 26

    # Sibling invariance note
    d.text((rx1 + 18, ry1 + 204), "Sibling chain invariance under the exact same 1-weight edit:", fill=MUTED, font=f_body)
    d.text((rx1 + 18, ry1 + 226), "  kahdica -> kahdi -> ahdi -> hdi -> hi   [4 hops · 6 loops · UNTOUCHED]", fill=GREEN, font=f_bold)
    d.text((rx1 + 18, ry1 + 250), "  Bit-exact parity: unchanged 42,112 B wsp-pi5 == 13.2 MiB dakota-riggs-pi5 (9/9)", fill=CYAN, font=f_sm)

    # Right bottom panel: 4-Surgery Causal Matrix Table
    by1, by2 = 382, 650
    d.rounded_rectangle([rx1, by1, rx2, by2], radius=10, fill=PANEL, outline=BORDER, width=2)
    d.text((rx1 + 18, by1 + 14), "Causal Weight-Space Surgeries Verified on Pi 5 ARM64 (Zero Retraining)", fill=TEXT, font=f_h2)

    cols_x = [rx1 + 18, rx1 + 228, rx1 + 318, rx1 + 498]
    hy = by1 + 46
    for cx, ch in zip(cols_x, ["Surgery Variant", "Edits", "Targeted Metric", "Invariant Control"]):
        d.text((cx, hy), ch, fill=MUTED, font=f_smb)
    d.line([(rx1 + 16, hy + 18), (rx2 - 16, hy + 18)], fill=BORDER, width=1)

    s_rows = [
        ("baseline (full graph)", "0w", "All 5,884: 99.95% exact", "1.085 ms med · 835 q/s", GREEN),
        ("sever_single_edge_ahda", "1w", "wićoćaŋtahde -> ahda", "kahdica -> hi (100%)", ORANGE),
        ("sever_etymology", "3,348w", "root_gloss: 100->2.2%", "lookup_gloss: 99.93%", ROSE),
        ("holdout_mask", "1,411w", "heldout: 99.9->0.0%", "train recall: 100.0%", AMBER),
        ("disable_english_half", "6,211w", "en_to_dak: 100->0.0%", "dakota gloss: 100.0%", CYAN),
    ]
    ry = hy + 28
    for name, ed, targ, ctrl, col in s_rows:
        d.text((cols_x[0], ry), name, fill=TEXT, font=f_sm)
        d.text((cols_x[1], ry), ed, fill=col, font=f_smb)
        d.text((cols_x[2], ry), targ, fill=col, font=f_sm)
        d.text((cols_x[3], ry), ctrl, fill=GREEN, font=f_sm)
        ry += 35

    out1 = ROOT / "assets" / "riggs-lexicon-pi5.png"
    out2 = REPO_ROOT / "assets" / "looped-wsp" / "riggs-lexicon-pi5.png"
    out1.parent.mkdir(parents=True, exist_ok=True)
    out2.parent.mkdir(parents=True, exist_ok=True)
    img.save(out1)
    shutil.copy2(out1, out2)
    print(f"Saved {out1} and {out2} ({W}x{H})")


if __name__ == "__main__":
    main()
