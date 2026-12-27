#!/usr/bin/env python3
"""Render clean measured comparison figure for Dakota1890 Weight-Space Programming on Pi 5."""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
REPO = ROOT.parent
RES_JSON = ROOT / "pi" / "results" / "2026-12-27-dakota-wsp" / "dakota_wsp_results.json"


def load_font(size: int, bold: bool = False):
    candidates = [
        r"C:\Windows\Fonts\consolab.ttf" if bold else r"C:\Windows\Fonts\consola.ttf",
        r"C:\Windows\Fonts\seguisb.ttf" if bold else r"C:\Windows\Fonts\segoeui.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    ]
    for p in candidates:
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def main() -> None:
    data = json.loads(RES_JSON.read_text(encoding="utf-8"))
    ref = data["inkling_2_small_reference"]
    syl = data["dakota_syllabify"]
    inf = data["dakota_morph"]["heldout_482_verbs"]

    W, H = 1520, 620
    BG = (9, 14, 26)
    PANEL = (15, 23, 42)
    BORDER = (30, 41, 59)
    TEXT = (241, 245, 249)
    MUTED = (148, 163, 184)
    CYAN = (6, 182, 212)
    GREEN = (16, 185, 129)
    ORANGE = (249, 115, 22)
    RED = (239, 68, 68)
    SLATE = (71, 85, 105)
    BLUE = (59, 130, 246)

    im = Image.new("RGB", (W, H), BG)
    dr = ImageDraw.Draw(im)

    f_title = load_font(26, bold=True)
    f_sub = load_font(15, bold=False)
    f_h2 = load_font(18, bold=True)
    f_lbl = load_font(14, bold=False)
    f_val = load_font(14, bold=True)
    f_sm = load_font(13, bold=False)

    dr.text((34, 24), "Dakota1890 Weight-Space Programming on Raspberry Pi 5 (42 KiB ARM64, $0 Training)", fill=TEXT, font=f_title)
    dr.text(
        (34, 58),
        "Measured natively on unchanged build/wsp-pi5 (zero libc) across 1,446 unseen Riggs (1890) syllabify words + 482 unseen inflect verbs",
        fill=MUTED,
        font=f_sub,
    )

    # Panel 1 (Left): Held-Out Syllabify & Inflect Accuracy vs Inkling-2-Small + Causal Surgery
    p1 = (34, 98, 760, 585)
    dr.rounded_rectangle(p1, radius=10, fill=PANEL, outline=BORDER, width=2)
    dr.text((54, 114), "Held-Out Unseen Riggs (1890) LexGym Benchmarks", fill=TEXT, font=f_h2)

    bars = [
        ("Syllabify: Base Inkling-2-Small ($0)", ref["base_syllabify_exact"], SLATE, "32.7% exact (0.572 rew)"),
        ("Syllabify: Compiled WSP 48 KiB ($0, 0.56ms)", syl["baseline"]["exact"], CYAN, "83.2% exact (0.929 rew, 98.4% BF1)"),
        ("  Surgery: -45 onset clusters (180w)", syl["disable_onset_clusters"]["exact"], RED, "48.2% exact (-35.0 pp causal drop)"),
        ("  Surgery: initial stress flip (2w)", syl["stress_initial_2w"]["exact"], ORANGE, "17.6% exact (98.4% BF1 invariant)"),
        ("Syllabify: Tinker SFT Pass 3 ($33.70)", ref["sft_pass3_syllabify_exact"], BLUE, "90.7% exact (0.961 rew)"),
        ("Inflect: Base Inkling-2-Small ($0)", ref["base_inflect_exact"], SLATE, "0.0% exact (0.017 rew)"),
        ("Inflect: Compiled WSP 64 KiB ($0, 1.44ms)", inf["set_f1_reward"], GREEN, "46.3% F1 rew (39.0% exact, 50.8% hit)"),
        ("Inflect: Tinker SFT Pass 3 ($33.70)", ref["sft_pass3_inflect_reward"], BLUE, "61.3% F1 rew (49.3% exact)"),
    ]

    bx0 = 54
    bx_max = 735
    bar_w = bx_max - bx0
    y = 152
    for label, val, col, note in bars:
        dr.text((bx0, y), label, fill=TEXT if not label.startswith("  ") else MUTED, font=f_lbl)
        dr.text((bx_max - dr.textlength(note, font=f_sm), y + 1), note, fill=col if col != SLATE else MUTED, font=f_sm)
        track = (bx0, y + 21, bx_max, y + 36)
        dr.rounded_rectangle(track, radius=4, fill=(9, 14, 26), outline=(30, 41, 59))
        fill_w = max(4, int(bar_w * max(0.0, min(1.0, val))))
        dr.rounded_rectangle((bx0, y + 21, bx0 + fill_w, y + 36), radius=4, fill=col)
        y += 52

    # Panel 2 (Right): Live Weight-Space Surgery Table (Zero Retraining, Pi 5 ARM64)
    p2 = (786, 98, 1486, 585)
    dr.rounded_rectangle(p2, radius=10, fill=PANEL, outline=BORDER, width=2)
    dr.text((806, 114), "Live Dakota Weight-Space Surgery on Pi 5 (Zero Retraining)", fill=TEXT, font=f_h2)

    rows = [
        ("MODEL / EDIT", "EDITS", "INPUT -> ARM64 OUTPUT", "PI 5 MS"),
        ("ortho / baseline", "0w", "A-hi’yo-ka-šiŋ -> a-hi'yo-ka-śiŋ", "0.019"),
        ("ortho / riggs_to_slo", "10w", "a-ći-śa-źa-ḣa-ġa -> a-či-ša-ža-ȟa-ǧa", "0.022"),
        ("ortho / loose_ng", "2w", "a-ka-kaŋ -> a-ka-kan", "0.015"),
        ("ortho / dakota_to_lakota", "16w", "ahdata / mda -> aglata / mna", "0.010"),
        ("syl / baseline (48 KiB)", "0w", "ahdata -> a-hda'-ta (11 loops)", "0.555"),
        ("syl / stress_initial_2w", "2w", "ahdata -> a'-hda-ta (BF1 98.4%)", "0.548"),
        ("syl / disable_onset", "180w", "ahdata -> ah-da'-ta (-35pp exact)", "0.536"),
        ("morph / baseline (64 KiB)", "0w", "1SG yuha / akata -> mduha / awakata", "1.009"),
        ("morph / dakota_to_lakota", "22w", "1SG yuha / ahdata -> bluha / awaglata", "0.423"),
        ("morph / disable_animate_pi", "4w", "3PL mani / waći -> mani / waći", "0.333"),
        ("morph / disable_ablaut", "1w", "NEG sapa / FUT yuta -> sapaśni / yutakta", "0.615"),
    ]

    cols_x = [806, 1030, 1094, 1418]
    ry = 152
    for ri, row in enumerate(rows):
        is_hdr = ri == 0
        if not is_hdr and ri % 2 == 1:
            dr.rectangle((798, ry - 4, 1474, ry + 26), fill=(19, 29, 51))
        for ci_x, cell in zip(cols_x, row):
            col_c = MUTED if is_hdr else (CYAN if ci_x == cols_x[1] else (GREEN if ci_x == cols_x[3] else TEXT))
            dr.text((ci_x, ry), cell, fill=col_c, font=f_val if (is_hdr or ci_x == cols_x[1]) else f_sm)
        if is_hdr:
            dr.line((798, ry + 22, 1474, ry + 22), fill=BORDER, width=1)
        ry += 34

    dr.text(
        (806, 558),
        "All 3 stores total 132 KiB (4,445 nonzeros) on the identical 42,112 B ELF · 100% verified",
        fill=MUTED,
        font=f_sm,
    )

    for out_p in [
        ROOT / "assets" / "dakota-wsp-pi5.png",
        REPO / "assets" / "looped-wsp" / "dakota-wsp-pi5.png",
    ]:
        out_p.parent.mkdir(parents=True, exist_ok=True)
        im.save(out_p)
        print("Wrote", out_p, out_p.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
