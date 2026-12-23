"""Render the matched part of the trace with Pillow, DejaVu and Droid Sans Fallback."""
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from verify import ROOT, load

FONTS = Path('/usr/share/fonts/truetype')
INK, SUB, EMPH = '#182f39', '#465f67', '#a7391b'
COLORS = ['#a8391a', '#da7043', '#f4b173', '#eadfc1', '#a6cabe', '#529b94', '#125a61']


@lru_cache(None)
def font(name, size):
    paths = {'zh': 'droid/DroidSansFallbackFull.ttf', 'label': 'dejavu/DejaVuSans.ttf',
             'bold': 'dejavu/DejaVuSans-Bold.ttf', 'number': 'dejavu/DejaVuSansMono.ttf'}
    return ImageFont.truetype(str(FONTS / paths[name]), size)


def main():
    records, _, scores = load()
    a, b = [records[k]['tokens'] for k in ('textbook', 'earlier')]
    img = Image.new('RGB', (1792, 1090), '#faf9f4')
    d = ImageDraw.Draw(img)

    def label(x, y, text, size=24, face='label', color=INK, anchor='lm'):
        d.text((x, y), str(text), font=font(face, size), fill=color, anchor=anchor)

    label(52, 47, 'SUBSTRATE   /   INTELLECT-4     •     RASPBERRY PI 5     /     23 DEC 2026', 23, 'bold', SUB)
    label(53, 117, 'One character changes. The comma stays.', 56, 'bold')
    label(54, 184, 'Each square counts the experts shared by both runs at one learned layer.', 30)
    label(53, 252, 'POS', 21, 'bold', SUB)
    label(168, 252, 'BOOK', 21, 'bold', SUB, 'mm')
    label(282, 252, 'EARLIER', 21, 'bold', SUB, 'mm')
    label(355, 251, 'LAYER', 22, 'bold', SUB)
    label(1646, 251, 'SHARED / 240', 22, 'bold', SUB, 'mm')
    for n, color in enumerate(COLORS):
        x = 1143 + n * 53
        d.rectangle((x, 227, x+48, 267), fill=color)
        label(x + 24, 247, n, 23, 'bold', 'white' if n in (0, 1, 5, 6) else INK, 'mm')
    for layer in (3, 5, 10, 15, 20, 25, 30, 35, 37, 40, 42):
        label(369 + 29 * (layer-3), 299, layer, 21, 'number', SUB, 'mm')
    for i, row in enumerate(scores[:13]):
        y = 345 + i * 46 + (37 if i > 5 else 0)
        if i == 5:
            d.rectangle((38, y-23, 1750, y+23), fill='#f9e5cd')
        if i == 6:
            label(53, y-43, 'GENERATED TOKENS FED BACK INTO THE MODEL', 20, 'bold', SUB)
        label(73, y, i, 23, 'number', SUB, 'mm')
        for x, token in ((168, a[i]), (282, b[i])):
            t = token['piece']
            if i == 0:
                label(x, y, t, 23, 'bold', INK, 'mm')
            else:
                f = font('zh', 37)
                l, top, r, bot = d.textbbox((0, 0), t, font=f)
                d.text((x-(l+r)/2, y-(top+bot)/2), t, font=f, fill=EMPH if 3 <= i <= 5 else INK)
        for j, n in enumerate(row['by_layer'][3:]):
            x = 355 + 29 * j
            d.rectangle((x, y-19, x+26, y+19), fill=COLORS[n])
            if i == 5 and n == 1:
                label(x+13, y, '1', 22, 'bold', 'white', 'mm')
        label(1646, y, row['learned_shared'], 31, 'bold', EMPH if i == 5 else INK, 'mm')
    d.line((52, 975, 1740, 975), fill='#bdcbc8', width=2)
    label(52, 1010, 'At the comma, layer 37 shared only expert 36. Both runs still predicted the same next seven tokens.', 28, 'bold')
    label(52, 1053, 'Rows show the token being processed. The last row predicts different next tokens. Lookup layers 0–2 are excluded.', 25, 'label', SUB)
    img.save(ROOT / 'overlap.png')


if __name__ == '__main__':
    main()
