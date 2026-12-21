"""Render the six user positions with Pillow and DejaVu fonts. Run beside the data."""
import csv
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

here = Path(__file__).resolve().parent
report = json.loads((here / "search.json").read_text())
prior = json.loads((here / "prior-pairs.json").read_text())
seen = {(int(layer), expert) for layer, ids in prior.items() for expert in ids}
tokens = report["user_tokens"]
with (here / "user-routes.csv").open() as f:
    rows = [list(map(int, r)) for r in csv.reader(f)]
assert len(rows) == 43 * len(tokens) == 258

bg, ink, muted, old, fresh = "#102b39", "#fff6de", "#a6d3cf", "#457482", "#ffb754"
img = Image.new("RGB", (1620, 1150), bg)
d = ImageDraw.Draw(img)


def label(x, y, s, size, font="Sans", fill=ink, anchor="lt"):
    d.text((x, y), s, font=ImageFont.truetype("DejaVu" + font + ".ttf", size), fill=fill, anchor=anchor)


label(78, 60, "SUBSTRATE     /     RASPBERRY PI 5     /     INTELLECT-4", 24, "Sans-Bold", muted)
label(76, 122, "Where six tokens went", 65, "Serif-Bold")
label(78, 219, "One column per token. Each layer chose six experts, shown here in trace order.", 31)
label(79, 309, "Token", 26, "Sans-Bold", muted)
label(79, 380, "Position", 24, "Sans-Bold", muted)
for layer in range(43):
    y = 436 + layer * 12
    if layer in (0, 10, 20, 30, 42):
        label(160, y, "L" + str(layer), 24, "SansMono", muted, "rm")
        d.line((178, y, 1529, y), fill="#214453")
user = set()
new = 0
for j, token in enumerate(tokens):
    center = 303 + j * 222
    label(center, 303, token["text"].strip(), 44, "SansMono-Bold", ink, "mt")
    label(center, 380, str(token["position"]), 23, "SansMono", muted, "mt")
    delta = 0
    for i, (layer, batch, pos, *experts) in enumerate(rows[43*j:43*(j+1)]):
        assert i == layer and batch == 586 and pos == 577 + j == token["position"]
        assert len(set(experts)) == len(experts) == 6
        for k, expert in enumerate(experts):
            x, y = center - 87 + k * 30, 436 + layer * 12
            first = (layer, expert) not in seen
            d.rectangle((x, y - 4, x + 24, y + 4), fill=fresh if first else old)
            delta += first
            seen.add((layer, expert))
            user.add((layer, expert))
    assert delta == token["first_in_run"]
    new += delta
    label(center, 978, str(delta), 35, "Sans-Bold", fresh, "mt")
assert len(user) == report["user_distinct_pairs"] and new == report["user_pairs_absent_from_prefix"]
label(78, 983, "New", 27, "Sans-Bold", fresh)
for x, color, text in [(80, fresh, "First use in this run"), (566, old, "Previously selected")]:
    d.rectangle((x, 1073, x + 32, 1094), fill=color)
    label(x + 48, 1070, text, 28)
label(1530, 1070, f"{new} first uses in {len(rows)*6:,} selections", 28, "Sans-Bold", ink, "rt")
img.save(here / "six-tokens.png", optimize=True)
