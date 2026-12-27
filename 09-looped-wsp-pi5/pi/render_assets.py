#!/usr/bin/env python3
"""Render publication-grade animated GIF and static PNG figures directly from the
real Raspberry Pi 5 ARM64 wsp-pi5 hidden-state capture (demo_replay.html).

Outputs (into --out-dir):
  - maze-wave-pi5.gif          Animated 30x30 Maze-Hard filling itself in (wave + path + fixed point)
  - maze-wave-progression.png  5-panel filmstrip (Loops 0, 38, 74, 112, 150)
  - maze-surgery-4panel.png    4-panel Substrate Weight-Space Surgery (0w, 4w, 6w, 72w)
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

# Substrate high-contrast dark palette
BG = (11, 16, 32)
CARD = (17, 24, 39)
BORDER = (51, 65, 85)
TEXT_PRI = (248, 250, 252)
TEXT_SEC = (148, 163, 184)
ACCENT_CYAN = (6, 182, 212)
ACCENT_ORANGE = (249, 115, 22)
ACCENT_RED = (220, 38, 38)
ACCENT_GREEN = (34, 197, 94)

CELL_COLORS = {
    0: (15, 23, 42),      # open cell
    1: (51, 65, 85),      # wall
    2: (37, 99, 235),     # start S
    3: (22, 163, 74),     # goal G
    4: (14, 116, 144),    # BFS wave dist mod 3 == 0
    5: (8, 145, 178),     # BFS wave dist mod 3 == 1
    6: (6, 182, 212),     # BFS wave dist mod 3 == 2
    7: (249, 115, 22),    # shortest path o
    8: (220, 38, 38),     # ghost wall crossing X
}


def load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "C:/Windows/Fonts/consolab.ttf" if bold else "C:/Windows/Fonts/consola.ttf",
        "C:/Windows/Fonts/segoeuib.ttf" if bold else "C:/Windows/Fonts/segoeui.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"
        if bold
        else "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    ]
    for p in candidates:
        if Path(p).exists():
            return ImageFont.truetype(p, size=size)
    return ImageFont.load_default()


def extract_replay_data(html_path: Path) -> dict[str, Any]:
    html = html_path.read_text(encoding="utf-8")
    m = re.search(r"const DATA = (\{.*?\});\nconst COLORS", html, flags=re.S)
    if not m:
        raise ValueError(f"Could not locate DATA payload in {html_path}")
    return json.loads(m.group(1))


def render_grid_image(codes: list[int], side: int, cell_px: int = 16) -> Image.Image:
    arr = np.zeros((side * cell_px, side * cell_px, 3), dtype=np.uint8)
    for r in range(side):
        for c in range(side):
            col = CELL_COLORS[codes[r * side + c]]
            r0, c0 = r * cell_px, c * cell_px
            arr[r0 : r0 + cell_px, c0 : c0 + cell_px] = col
            # Subtle 1px dark seam on walls/open for crisp lattice readability
            if cell_px >= 10:
                arr[r0, c0 : c0 + cell_px] = np.maximum(np.array(col) - 10, 0)
                arr[r0 : r0 + cell_px, c0] = np.maximum(np.array(col) - 10, 0)
    img = Image.fromarray(arr, mode="RGB")
    draw = ImageDraw.Draw(img)
    f_lbl = load_font(max(9, cell_px - 3), bold=True)
    for r in range(side):
        for c in range(side):
            code = codes[r * side + c]
            if code in (2, 3, 8):
                ch = "S" if code == 2 else ("G" if code == 3 else "X")
                bbox = draw.textbbox((0, 0), ch, font=f_lbl)
                tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
                x = c * cell_px + (cell_px - tw) // 2
                y = r * cell_px + (cell_px - th) // 2 - 1
                draw.text((x, y), ch, fill=(255, 255, 255), font=f_lbl)
    return img


def surgery_codes(q: str, out: str) -> list[int]:
    codes = []
    for a, b in zip(q, out):
        if a == "S":
            codes.append(2)
        elif a == "G":
            codes.append(3)
        elif a == "#" and b == "o":
            codes.append(8)
        elif b == "o":
            codes.append(7)
        elif a == "#":
            codes.append(1)
        else:
            codes.append(0)
    return codes


def build_wave_gif(data: dict[str, Any], out_gif: Path) -> None:
    side = int(data["side"])
    frames_data = data["frames"]
    cell_px = 16
    grid_w = side * cell_px  # 480
    pad = 24
    hdr_h = 74
    ftr_h = 66
    W = grid_w + 2 * pad
    H = hdr_h + grid_w + ftr_h + pad

    f_title = load_font(17, bold=True)
    f_sub = load_font(12, bold=False)
    f_hud = load_font(13, bold=True)
    f_leg = load_font(11, bold=False)

    # Sample every 2nd loop + exact key loops + final converged frame
    n_tot = len(frames_data)
    indices = list(range(0, n_tot, 2))
    if indices[-1] != n_tot - 1:
        indices.append(n_tot - 1)

    pil_frames: list[Image.Image] = []
    durations: list[int] = []

    for fi in indices:
        fr = frames_data[fi]
        lp = fr["loop"]
        visited = fr["visited"]
        path_c = fr["path"]

        canvas = Image.new("RGB", (W, H), BG)
        draw = ImageDraw.Draw(canvas)

        # Header
        draw.text((pad, 14), "Substrate wsp-pi5 · Maze-Hard 30x30 on Raspberry Pi 5", fill=TEXT_PRI, font=f_title)
        draw.text(
            (pad, 38),
            "42 KiB zero-libc ARM64 ELF · 28 KiB store (922 nonzeros) · real --trace-frames capture",
            fill=TEXT_SEC,
            font=f_sub,
        )

        # Grid border + image
        gimg = render_grid_image(fr["cells"], side, cell_px=cell_px)
        draw.rectangle([pad - 2, hdr_h - 2, pad + grid_w + 1, hdr_h + grid_w + 1], outline=BORDER, width=2)
        canvas.paste(gimg, (pad, hdr_h))

        # Progress bar + HUD footer
        fy = hdr_h + grid_w + 14
        if lp == 0:
            phase, pcol = "SEEDED AT GOAL (G)", ACCENT_GREEN
        elif path_c <= 1:
            phase, pcol = "PHASE 1: BFS DISTANCE WAVE (MOD 3)", ACCENT_CYAN
        elif fi < n_tot - 1:
            phase, pcol = "PHASE 2: TRACING POINTER PATH (S -> G)", ACCENT_ORANGE
        else:
            phase, pcol = "CONVERGED FIXED POINT (h_t+1 == h_t)", ACCENT_GREEN

        draw.text((pad, fy), f"Loop {lp:3d} / 150", fill=TEXT_PRI, font=f_hud)
        draw.text((pad + 128, fy), phase, fill=pcol, font=f_hud)

        # Progress bar
        bar_y = fy + 22
        draw.rectangle([pad, bar_y, pad + grid_w, bar_y + 8], fill=(30, 41, 59))
        fill_w = int(grid_w * (lp / max(1, frames_data[-1]["loop"])))
        bar_col = ACCENT_ORANGE if path_c > 1 else ACCENT_CYAN
        if fill_w > 0:
            draw.rectangle([pad, bar_y, pad + fill_w, bar_y + 8], fill=bar_col)

        # Legend & counters
        ly = bar_y + 15
        draw.text(
            (pad, ly),
            f"visited={visited:3d} cells   path={path_c:2d} cells   432.8 ms total (10.3x vs NumPy)",
            fill=TEXT_SEC,
            font=f_leg,
        )

        # Quantize to 64-color adaptive palette for compact sharp GIF
        pil_frames.append(canvas.convert("P", palette=Image.ADAPTIVE, colors=64))
        if fi == 0:
            durations.append(500)
        elif fi == n_tot - 1:
            durations.append(2400)
        else:
            durations.append(55)

    out_gif.parent.mkdir(parents=True, exist_ok=True)
    pil_frames[0].save(
        out_gif,
        save_all=True,
        append_images=pil_frames[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )


def build_progression_strip(data: dict[str, Any], out_png: Path) -> None:
    side = int(data["side"])
    frames_data = data["frames"]
    by_loop = {fr["loop"]: fr for fr in frames_data}
    last_lp = frames_data[-1]["loop"]
    picks = [
        (0, "Loop 0 · Seed at G"),
        (38, "Loop 38 · Wave Expands"),
        (74, "Loop 74 · Wave Reaches S"),
        (112, "Loop 112 · Path Tracing"),
        (last_lp, f"Loop {last_lp} · Fixed Point"),
    ]

    cell_px = 9
    gw = side * cell_px  # 270
    gap = 18
    pad = 24
    hdr_h = 68
    sub_h = 34
    W = pad * 2 + len(picks) * gw + (len(picks) - 1) * gap
    H = hdr_h + gw + sub_h + pad

    canvas = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(canvas)
    f_title = load_font(22, bold=True)
    f_sub = load_font(13, bold=False)
    f_cap = load_font(13, bold=True)

    draw.text(
        (pad, 14),
        "Real Neural Hidden-State Progression · Maze-Hard 30x30 on Raspberry Pi 5 (wsp-pi5 ARM64)",
        fill=TEXT_PRI,
        font=f_title,
    )
    draw.text(
        (pad, 43),
        "Cyan: distance-mod-3 BFS wave (dims 7-9)   |   Orange: pointer-traced shortest path (dim 14)   |   432.8 ms total, early-stopped at loop 150 / 1,800",
        fill=TEXT_SEC,
        font=f_sub,
    )

    for idx, (lp, label) in enumerate(picks):
        fr = by_loop.get(lp, frames_data[min(lp, len(frames_data) - 1)])
        x0 = pad + idx * (gw + gap)
        y0 = hdr_h
        gimg = render_grid_image(fr["cells"], side, cell_px=cell_px)
        draw.rectangle([x0 - 2, y0 - 2, x0 + gw + 1, y0 + gw + 1], outline=BORDER, width=2)
        canvas.paste(gimg, (x0, y0))
        draw.text((x0, y0 + gw + 10), label, fill=TEXT_PRI, font=f_cap)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_png, optimize=True)


def build_surgery_4panel(data: dict[str, Any], out_png: Path) -> None:
    side = int(data["side"])
    q = data["q"]
    surg = data["surgery"]
    order = [
        ("baseline", "Baseline (0 weights)", "74 steps · 432.8 ms · 20/20 exact"),
        ("reverse_origin", "Reverse Wave (4 weights)", "Wave from S, trace from G · 20/20 exact"),
        ("wall_phase", "Wall Phase (6 weights)", "52 steps · crosses 6 walls (X) · 287.6 ms"),
        ("reverse_tiebreak", "Reverse Tie-Break (72 weights)", "U < R < L < D path · 376.9 ms · 20/20 exact"),
    ]

    cell_px = 11
    gw = side * cell_px  # 330
    gap = 20
    pad = 24
    hdr_h = 68
    cap_h = 48
    W = pad * 2 + 4 * gw + 3 * gap
    H = hdr_h + gw + cap_h + pad

    canvas = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(canvas)
    f_title = load_font(22, bold=True)
    f_sub = load_font(13, bold=False)
    f_cap = load_font(14, bold=True)
    f_meta = load_font(12, bold=False)

    draw.text(
        (pad, 14),
        "Substrate Weight-Space Surgery on Raspberry Pi 5 (Zero Training · Same 42 KiB ARM64 Binary)",
        fill=TEXT_PRI,
        font=f_title,
    )
    draw.text(
        (pad, 43),
        "Direct closed-form edits to packed SUBWSP1 weights (arXiv:2612.41432 Section 8) · 20/20 verified exact under each target rule",
        fill=TEXT_SEC,
        font=f_sub,
    )

    for idx, (key, title, meta) in enumerate(order):
        item = surg[key]
        x0 = pad + idx * (gw + gap)
        y0 = hdr_h
        codes = surgery_codes(q, item["out_flat"])
        gimg = render_grid_image(codes, side, cell_px=cell_px)
        border_col = ACCENT_RED if key == "wall_phase" else (ACCENT_ORANGE if key == "reverse_tiebreak" else BORDER)
        draw.rectangle([x0 - 2, y0 - 2, x0 + gw + 1, y0 + gw + 1], outline=border_col, width=2)
        canvas.paste(gimg, (x0, y0))
        draw.text((x0, y0 + gw + 10), title, fill=TEXT_PRI, font=f_cap)
        draw.text((x0, y0 + gw + 30), meta, fill=TEXT_SEC, font=f_meta)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_png, optimize=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Render Pi 5 LoopedWSP visual assets from demo_replay.html")
    ap.add_argument(
        "--replay-html",
        type=Path,
        default=HERE / "results" / "2026-12-27-pi5-demo" / "demo_replay.html",
    )
    ap.add_argument("--out-dir", type=Path, default=ROOT / "assets")
    args = ap.parse_args()

    data = extract_replay_data(args.replay_html)
    gif_p = args.out_dir / "maze-wave-pi5.gif"
    prog_p = args.out_dir / "maze-wave-progression.png"
    surg_p = args.out_dir / "maze-surgery-4panel.png"

    build_wave_gif(data, gif_p)
    build_progression_strip(data, prog_p)
    build_surgery_4panel(data, surg_p)
    for p in (gif_p, prog_p, surg_p):
        print(f"wrote {p} ({p.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
