"""Rebuild the first-call figure with Pillow and DejaVu fonts."""
import csv
import json
from collections import Counter
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[3] / "assets/intellect4/pi5/first-call.png"
phase, tool = map(json.loads, (HERE / "to-tool.jsonl").read_text().splitlines())
counts = Counter()
with (HERE / "to-tool.csv").open() as source:
    for row, fields in enumerate(csv.reader(source)):
        layer, batch, offset, *experts = map(int, fields)
        assert layer == row % 43 and len(experts) == len(set(experts)) == 6
        assert all(0 <= e < 256 for e in experts)
        assert (batch, offset) == ((103, row // 43) if row < 103 * 43 else (1, 0))
        counts.update((layer, e) for e in experts)
assert sum(counts.values()) == phase["positions"] * 43 * 6 == phase["slab_hits"] + phase["slab_misses"]
assert tool["ok"] and tool["tool"] == "multiply"

paper, ink, teal, rust = "#fff9e9", "#102d3d", "#106560", "#aa3d1c"
img = Image.new("RGB", (1800, 1140), paper)
draw = ImageDraw.Draw(img)


def text(x, y, s, size=29, color=ink, font="Sans", anchor="lt"):
    face = ImageFont.truetype("DejaVu" + font + ".ttf", size)
    draw.text((x, y), s, fill=color, font=face, anchor=anchor)


text(88, 56, "SUBSTRATE    /    PI 5     +     INTELLECT-4", 26, teal, "Sans-Bold")
text(1712, 56, "20 DEC 2026     •     UTC", 26, teal, "Sans-Bold", "rt")
text(84, 118, "The thirteen minutes before the call", 64, ink, "Serif-Bold")
split = 88 + round(1624 * phase["prefill_seconds"] / phase["seconds"])
draw.rectangle((88, 226, split, 289), teal)
draw.rectangle((split + 5, 226, 1712, 289), rust)
for x, title, key in [(112, "Read prompt", "prefill_seconds"), (split + 29, "Generate", "decode_seconds")]:
    text(x, 243, f"{title}   {phase[key]:,.2f} s", 30, paper, "Sans-Bold")
text(88, 315, "23:14:12    Prompt received", 28)
text(1712, 315, f"23:27:22    Multiply ran in {tool['seconds'] * 1000:.2f} ms", 28, rust, "Sans-Bold", "rt")
draw.line((88, 390, 1712, 390), "#acb6ae", 2)
text(86, 437, f"{sum(counts.values()):,} selections across {len(counts):,} experts", 46, ink, "Serif-Bold")
text(88, 519, "Each cell represents one expert at one layer. Brighter cells were selected more often.", 30)
colors = ["#102d3d", "#28636e", "#419a95", "#8cd5b6", "#f2be61", "#ff7339"]
x0, y0 = 157, 599
draw.rectangle((x0, y0, x0 + 1536, y0 + 344), colors[0])
for (layer, e), n in counts.items():
    index = sum(n >= v for v in (1, 3, 10, 30, 80))
    x, y = x0 + e * 6, y0 + layer * 8
    draw.rectangle((x, y, x + 4, y + 6), colors[index])
for layer in (0, 10, 20, 30, 42):
    text(135, y0 + layer * 8 + 4, str(layer), 25, anchor="rm")
text(85, 564, "Layer", 22, teal, "Sans-Bold")
for e in (0, 64, 128, 192, 255):
    text(x0 + 6 * e, 959, str(e), 25, anchor="mt")
text(88, 1044, "Selections per expert", 27, ink, "Sans-Bold")
for i, label in enumerate(["0", "1–2", "3–9", "10–29", "30–79", "80+"]):
    x = 493 + i * 204
    draw.rectangle((x, 1041, x + 32, 1073), colors[i])
    text(x + 47, 1045, label, 27)
text(1370, 959, "Expert ID", 24, teal, "Sans-Bold")
img.save(OUT, optimize=True)
