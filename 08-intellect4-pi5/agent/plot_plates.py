#!/usr/bin/env python3
"""Publication plate generator for Substrate Pi 5 v2 Gate 4 (INTELLECT-4).

Reads structured session telemetry (phases.jsonl or summary.json) and the engine's
--routes CSV (layer,batch,tok_off,e0..eN) to produce two 300-DPI PNG figures ready
for assets/ and root README.md:
  1. pi5-v2-timeline.png   : Multi-phase execution timeline, slab hit rate, and NVMe MiB read.
  2. pi5-v2-top-bricks.png : Recurring top (layer, expert) brick table and layer-vs-position map.
"""

from __future__ import annotations

import argparse
import json
import struct
import zlib
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

PALETTE_BG = "#FAF8F3"
PALETTE_PANEL = "#F2EFE8"
PALETTE_INK = "#1C1E21"
PALETTE_MUTED = "#5C6168"
PALETTE_GRID = "#D9D4C7"
PALETTE_BLUE = "#2D5A7B"
PALETTE_RUST = "#B85D3B"
PALETTE_SAGE = "#4A7C59"
PALETTE_GOLD = "#B38A36"


def load_phases(phases_path: Path) -> list[dict[str, Any]]:
    text = phases_path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    if phases_path.suffix == ".json":
        obj = json.loads(text)
        runs = obj.get("runs", [])
        if runs and isinstance(runs[0], dict):
            return list(runs[0].get("phases", []))
        return list(obj.get("phases", []))
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def load_routes_csv(
    routes_path: Path,
    max_positions: int = 512,
) -> tuple[Counter[tuple[int, int]], list[tuple[int, int, int]]]:
    """Return ((layer, expert) counts, list of (pos_idx, layer, primary_expert))."""
    counts: Counter[tuple[int, int]] = Counter()
    points: list[tuple[int, int, int]] = []
    if not routes_path.is_file():
        return counts, points

    pos_idx = -1
    last_tag: tuple[int, int] | None = None
    for raw in routes_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if not line or line.startswith("layer"):
            continue
        parts = line.split(",")
        if len(parts) < 4:
            continue
        try:
            layer_idx = int(parts[0])
            batch_n = int(parts[1])
            tok_off = int(parts[2])
            experts = [int(x) for x in parts[3:] if x]
        except ValueError:
            continue
        tag = (batch_n, tok_off)
        if last_tag is None or layer_idx == 0 or tag != last_tag:
            pos_idx += 1
        last_tag = tag
        for eid in experts:
            counts[(layer_idx, eid)] += 1
        if experts and pos_idx < max_positions:
            points.append((pos_idx, layer_idx, experts[0]))
    return counts, points


def _write_fallback_png(out_path: Path, width: int, height: int, accent_rgb: tuple[int, int, int]) -> None:
    """Minimal dependency-free valid RGB PNG generator if matplotlib is absent."""
    bg = (250, 248, 243)
    border = (28, 30, 33)
    rows: list[bytes] = []
    for y in range(height):
        row = bytearray([0])  # filter type 0
        for x in range(width):
            if x in (0, width - 1) or y in (0, height - 1):
                r, g, b = border
            elif 24 <= y < 56 and 24 <= x < width - 24:
                r, g, b = accent_rgb
            else:
                r, g, b = bg
            row.extend((r, g, b))
        rows.append(bytes(row))
    raw = b"".join(rows)

    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b"")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(png)


def render_timeline_plate(
    phases: Sequence[dict[str, Any]],
    out_path: Path,
    title_label: str = "Substrate Pi 5 v2 (INTELLECT-4 ARM64) - Multi-Phase Agent Timeline",
) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        _write_fallback_png(out_path, 960, 540, (45, 90, 123))
        return out_path

    fig, (ax_top, ax_bot) = plt.subplots(
        2,
        1,
        figsize=(11.5, 6.4),
        dpi=300,
        facecolor=PALETTE_BG,
        gridspec_kw={"height_ratios": [1.15, 1.0]},
    )
    for ax in (ax_top, ax_bot):
        ax.set_facecolor(PALETTE_PANEL)
        for spine in ax.spines.values():
            spine.set_color(PALETTE_GRID)

    color_map = {
        "model_to_tool": PALETTE_BLUE,
        "tool": PALETTE_GOLD,
        "model_after_tool": PALETTE_SAGE,
        "model_turn": PALETTE_RUST,
    }

    t_cursor = 0.0
    centers: list[float] = []
    labels: list[str] = []
    hit_rates: list[float] = []
    nvme_mibs: list[float] = []

    for idx, ph in enumerate(phases):
        kind = str(ph.get("phase", "model_turn"))
        dur = max(0.001, float(ph.get("seconds", 0.0)))
        col = color_map.get(kind, PALETTE_BLUE)
        tag = f"#{idx + 1} {kind}"
        if kind == "tool":
            tag += f" ({ph.get('tool', 'local')})"

        ax_top.barh(
            y=0,
            width=dur,
            left=t_cursor,
            height=0.52,
            color=col,
            edgecolor=PALETTE_INK,
            linewidth=0.8,
        )
        mid = t_cursor + dur * 0.5
        if dur > 0.04 * max(0.05, sum(float(p.get("seconds", 0.0)) for p in phases)):
            pos_txt = f"{ph.get('positions', 0)} pos" if kind != "tool" else f"pin={ph.get('pinned', 0)}"
            ax_top.text(
                mid,
                0.0,
                f"{tag}\n{dur:.3f}s | {pos_txt}",
                ha="center",
                va="center",
                fontsize=7.5,
                color="#FFFFFF" if kind != "tool" else PALETTE_INK,
                fontweight="bold",
            )

        centers.append(float(idx))
        labels.append(tag)
        hit_rates.append(float(ph.get("slab_hit_rate", 1.0 if kind == "tool" else 0.0)) * 100.0)
        read_mib = float(ph.get("bytes_read_delta", 0.0)) / (1024.0 * 1024.0)
        nvme_mibs.append(max(read_mib, float(ph.get("nvme_mib_delta", 0.0))))
        t_cursor += dur

    ax_top.set_yticks([])
    ax_top.set_xlim(0.0, max(0.01, t_cursor * 1.03))
    ax_top.set_xlabel("Cumulative Phase Wall Time (seconds)", color=PALETTE_INK, fontsize=9)
    ax_top.set_title(title_label, color=PALETTE_INK, fontsize=11.5, fontweight="bold", pad=10)
    ax_top.grid(axis="x", color=PALETTE_GRID, linestyle="--", linewidth=0.6)

    if centers:
        width = 0.36
        xs_left = [c - width * 0.5 for c in centers]
        xs_right = [c + width * 0.5 for c in centers]
        ax_bot.bar(xs_left, hit_rates, width=width, color=PALETTE_SAGE, edgecolor=PALETTE_INK, linewidth=0.6, label="LRU Slab Hit Rate (%)")
        ax_bot.set_ylabel("Slab Hit Rate (%)", color=PALETTE_SAGE, fontsize=9)
        ax_bot.set_ylim(0.0, 108.0)
        ax_bot.set_xticks(centers)
        ax_bot.set_xticklabels(labels, rotation=16, ha="right", fontsize=8, color=PALETTE_INK)
        ax_bot.grid(axis="y", color=PALETTE_GRID, linestyle="--", linewidth=0.6)

        ax_r = ax_bot.twinx()
        ax_r.bar(xs_right, nvme_mibs, width=width, color=PALETTE_RUST, edgecolor=PALETTE_INK, linewidth=0.6, label="Engine/NVMe Read (MiB)")
        ax_r.set_ylabel("Bytes Read Delta (MiB)", color=PALETTE_RUST, fontsize=9)
        ax_r.set_ylim(0.0, max(0.5, max(nvme_mibs) * 1.25))
        for spine in ax_r.spines.values():
            spine.set_color(PALETTE_GRID)

        h1, l1 = ax_bot.get_legend_handles_labels()
        h2, l2 = ax_r.get_legend_handles_labels()
        ax_bot.legend(h1 + h2, l1 + l2, loc="upper right", frameon=True, facecolor=PALETTE_BG, fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, facecolor=PALETTE_BG)
    plt.close(fig)
    return out_path


def render_top_bricks_plate(
    phases: Sequence[dict[str, Any]],
    brick_counts: Counter[tuple[int, int]],
    route_points: Sequence[tuple[int, int, int]],
    out_path: Path,
    hash_layer_cutoff: int = 21,
    top_n: int = 12,
) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        _write_fallback_png(out_path, 960, 540, (184, 93, 59))
        return out_path

    # If routes.csv was empty, synthesize counts from phases top_layer_experts
    if not brick_counts:
        for ph in phases:
            for pair in ph.get("top_layer_experts", []):
                if len(pair) == 2:
                    brick_counts[(int(pair[0]), int(pair[1]))] += 1

    fig, (ax_left, ax_right) = plt.subplots(
        1,
        2,
        figsize=(12.0, 5.8),
        dpi=300,
        facecolor=PALETTE_BG,
        gridspec_kw={"width_ratios": [1.15, 1.0]},
    )
    for ax in (ax_left, ax_right):
        ax.set_facecolor(PALETTE_PANEL)
        for spine in ax.spines.values():
            spine.set_color(PALETTE_GRID)

    # Left panel: Layer vs Token Position routing map (hash vs learned router)
    if route_points:
        hash_pts = [(p, l, e) for (p, l, e) in route_points if l < hash_layer_cutoff]
        learn_pts = [(p, l, e) for (p, l, e) in route_points if l >= hash_layer_cutoff]
        if hash_pts:
            ax_left.scatter(
                [p for p, _, _ in hash_pts],
                [l for _, l, _ in hash_pts],
                c=PALETTE_BLUE,
                s=14,
                alpha=0.8,
                label=f"Hash-Routed Layers (< L{hash_layer_cutoff})",
            )
        if learn_pts:
            ax_left.scatter(
                [p for p, _, _ in learn_pts],
                [l for _, l, _ in learn_pts],
                c=PALETTE_RUST,
                s=16,
                alpha=0.85,
                label=f"Learned-Router Layers (>= L{hash_layer_cutoff})",
            )
        ax_left.legend(loc="upper right", frameon=True, facecolor=PALETTE_BG, fontsize=8)
    ax_left.set_title("Observed (Layer, Position) Expert Activations", color=PALETTE_INK, fontsize=10.5, fontweight="bold")
    ax_left.set_xlabel("Token Position Index", color=PALETTE_INK, fontsize=9)
    ax_left.set_ylabel("Transformer Layer Index", color=PALETTE_INK, fontsize=9)
    ax_left.grid(True, color=PALETTE_GRID, linestyle="--", linewidth=0.6)

    # Right panel: Recurring Top (Layer, Expert) Brick Table
    ax_right.axis("off")
    ax_right.set_title("Top Recurring (Layer, Expert) Bricks", color=PALETTE_INK, fontsize=10.5, fontweight="bold")

    ranked = sorted(brick_counts.items(), key=lambda kv: (-kv[1], kv[0][0], kv[0][1]))[:top_n]
    total_obs = max(1, sum(brick_counts.values()))
    rows: list[list[str]] = []
    for rank_idx, ((layer_idx, eid), cnt) in enumerate(ranked, start=1):
        r_kind = "hash-tid2eid" if layer_idx < hash_layer_cutoff else "learned-gate"
        share_pct = (100.0 * cnt) / total_obs
        rows.append([f"#{rank_idx}", f"L{layer_idx:02d}:E{eid:03d}", r_kind, str(cnt), f"{share_pct:.2f}%"])

    if not rows:
        rows = [["#1", "none", "n/a", "0", "0.00%"]]

    tbl = ax_right.table(
        cellText=rows,
        colLabels=["Rank", "Brick", "Router", "Hits", "Share"],
        loc="center",
        cellLoc="center",
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8.5)
    tbl.scale(1.02, 1.32)
    for (r, _c), cell in tbl.get_celld().items():
        cell.set_edgecolor(PALETTE_GRID)
        if r == 0:
            cell.set_facecolor(PALETTE_BLUE)
            cell.get_text().set_color("#FFFFFF")
            cell.get_text().set_fontweight("bold")
        else:
            cell.set_facecolor(PALETTE_BG if r % 2 == 1 else PALETTE_PANEL)
            cell.get_text().set_color(PALETTE_INK)

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, facecolor=PALETTE_BG)
    plt.close(fig)
    return out_path


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Generate Gate 4 PNG plates from phases.jsonl and routes.csv")
    p.add_argument("--phases", type=Path, required=True, help="Path to session/phases.jsonl or summary.json")
    p.add_argument("--routes", type=Path, default=None, help="Path to session/routes.csv")
    p.add_argument("--out-dir", type=Path, required=True, help="Output directory for PNG plates")
    p.add_argument("--prefix", type=str, default="pi5-v2", help="Filename prefix (default: pi5-v2)")
    p.add_argument("--hash-layers", type=int, default=21, help="Hash-routed layer cutoff (21 on INTELLECT-4, 2 on tiny CI)")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    phases = load_phases(args.phases)
    routes_path = args.routes if args.routes is not None else (args.phases.parent / "routes.csv")
    counts, points = load_routes_csv(routes_path)

    timeline_png = args.out_dir / f"{args.prefix}-timeline.png"
    bricks_png = args.out_dir / f"{args.prefix}-top-bricks.png"

    render_timeline_plate(phases, timeline_png)
    render_top_bricks_plate(phases, counts, points, bricks_png, hash_layer_cutoff=args.hash_layers)
    print(f"Wrote plates:\n  {timeline_png}\n  {bricks_png}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
