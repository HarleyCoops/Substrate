"""Render a silent replay of pi5-run.txt. Requires Pillow and DejaVu fonts."""
from functools import lru_cache
import json
from pathlib import Path
import sys

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
LOG = (HERE / 'pi5-run.txt').read_text()
ROWS = [json.loads(line) for line in LOG.splitlines() if line.startswith('{')]
ARMS = ['base', 'edited', 'cleared']
WOW = [r for r in ROWS if r['case'] == 'wow_paraphrase_1']
MATH = [r for r in ROWS if r['case'] == 'ctrl_math_391']
# Big Ear intensity code, as documented in the root README.
CODE = '6EQUJ5'
LEVELS = [6, 14, 26, 30, 19, 5]
BG, GRID, WHITE, MUTED = '#0A151D', '#233A46', '#F1F5F4', '#A5BFC9'
TEAL, AMBER = '#59E7CD', '#FFAB68'
WIDTH, HEIGHT = 1080, 604


@lru_cache(None)
def font(size, style):
    return ImageFont.truetype(f'DejaVuSans{style}.ttf', size * 2)


def frame(stage, progress):
    row = WOW[stage]
    selected = CODE.index(row['text'])
    accent = TEAL if selected == LEVELS.index(max(LEVELS)) else AMBER
    image = Image.new('RGB', (WIDTH*2, HEIGHT*2), BG)
    draw = ImageDraw.Draw(image)

    def label(x, y, text, size, color=WHITE, style='-Bold', anchor='lm'):
        draw.text((x*2, y*2), text, font=font(size, style), fill=color, anchor=anchor)

    def line(points, color=GRID, width=1):
        draw.line([(x*2, y*2) for x, y in points], fill=color, width=width*2, joint='curve')

    def dot(x, y, r, fill):
        draw.ellipse(((x-r)*2, (y-r)*2, (x+r)*2, (y+r)*2), fill=fill)

    label(46, 42, 'SUBSTRATE   /   INTELLECT-4  284B', 20, TEAL, 'Mono-Bold')
    label(1034, 42, 'PI 5    /    RECORDED RUN', 19, MUTED, 'Mono', 'rm')
    label(44, 106, 'Where did the Wow! signal peak?', 46)
    line([(46, 158), (1034, 158)])
    label(46, 199, 'SIGNAL INTENSITY', 18, MUTED, 'Mono-Bold')
    label(616, 199, '6 SAMPLES', 18, MUTED, 'Mono', 'rm')
    line([(666, 186), (666, 473)])
    points = [(85 + i*99, 417 - level*5.5) for i, level in enumerate(LEVELS)]
    for level in (0, 10, 20, 30):
        line([(46, 417-level*5.5), (618, 417-level*5.5)])
    line(points, TEAL, 4)
    for i, (x, y) in enumerate(points):
        color = accent if i == selected else WHITE
        if i == selected:
            delta = max(0, 1-progress*4)
            dot(x, y, 17 + 10*delta, accent)
            dot(x, y, 14 + 10*delta, BG)
        dot(x, y, 7, color)
        label(x, y-38, str(LEVELS[i]), 22, color, 'Mono-Bold', 'mm')
        if i == selected:
            draw.rounded_rectangle(((x-29)*2, 432*2, (x+29)*2, 484*2), 14, fill=accent)
        label(x, 458, CODE[i], 36, BG if i == selected else WHITE, 'Mono-Bold', 'mm')
    state = ['ORIGINAL', 'EDIT APPLIED', 'EDIT REMOVED'][stage]
    label(708, 199, f'0{stage+1}   {state}', 21, accent, 'Mono-Bold')
    label(870, 311, row['text'], 158, accent, 'Mono-Bold', 'mm')
    label(870, 409, f"{row['first_probability']:.2%} probability", 25, WHITE, '-Bold', 'mm')
    detail = ['Base weights', '25,280-byte overlay', '129,280 scores restored'][stage]
    label(870, 458, detail, 21, MUTED, '', 'mm')
    line([(46, 509), (1034, 509)])
    label(46, 553, 'CONTROL', 19, MUTED, 'Mono-Bold')
    label(154, 553, '17 × 23 = ' + MATH[stage]['text'].strip(), 25)
    for i in range(3):
        x = 708 + 111*i
        line([(x, 555), (x+101, 555)], GRID, 6)
        if i <= stage:
            line([(x, 555), (x+101*(progress if i == stage else 1), 555)], accent, 6)
    return image.resize((WIDTH, HEIGHT), Image.Resampling.LANCZOS)


def render(path):
    if any([r['arm'] for r in group] != ARMS for group in (WOW, MATH)):
        raise ValueError('Expected three measurements per prompt')
    if LOG.count('Rollback verified for all 129280 first-step scores and generated IDs.') != 2:
        raise ValueError('Missing rollback verification')
    if [r['text'] for r in WOW] != ['6', 'U', '6'] or any(r['text'].strip() != '391' for r in MATH):
        raise ValueError('Run differs from the published example')
    if [r['hits'] for r in WOW] != [0, 1, 0]:
        raise ValueError('Unexpected patch application count')
    # Use one palette across all three phases so stationary labels stay still.
    palette = Image.new('RGB', (WIDTH, HEIGHT*3))
    for stage in range(3):
        palette.paste(frame(stage, 1), (0, HEIGHT*stage))
    palette = palette.quantize(colors=192)
    frames = [frame(i, j/30).quantize(palette=palette, dither=Image.Dither.NONE)
              for i in range(3) for j in range(1, 31)]
    frames[0].save(path, save_all=True, append_images=frames[1:], optimize=False,
                   duration=100, disposal=1, loop=0)


if __name__ == '__main__':
    render(Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parent / 'assets/intellect4/wow-rollback.gif')
