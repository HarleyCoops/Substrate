"""Trace greedy INTELLECT-4 decoding on a Pi, or replay the bundled capture."""
import argparse
import json
import math
from pathlib import Path
import sys
import tempfile
import time

import lab

EXAMPLE = Path(__file__).with_name('trace-example.json')
PHASE = lab.ROOT / '11-conditional-weight-editing'


def read_routes(path, offset):
    with path.open('rb') as source:
        source.seek(offset)
        rows = [list(map(int, line.split(b','))) for line in source]
    lab.require(len(rows) == 43 and all(
        len(row) == 9 and row[0] == i and len(set(row[3:])) == 6
        and all(0 <= x < 256 for x in row[3:]) for i, row in enumerate(rows)
    ), 'Expected six distinct experts at each of 43 layers')
    return [row[3:] for row in rows]


def summarize(key):
    values = list(map(float, key))
    norm = math.hypot(*values)
    lab.require(len(values) == 2048 and math.isfinite(norm) and norm > 0, 'Invalid shared activation')
    largest = sorted(range(len(values)), key=lambda i: abs(values[i]), reverse=True)[:5]
    return {'l2': norm, 'channels': [[i, values[i]] for i in largest]}


def show(step, layer):
    print(f"\nToken {step['id']}  |  Answer so far {step['answer']!r}  |  {step['seconds']:.2f} s")
    for i, experts in enumerate(step['experts']):
        if layer is None or i == layer:
            print(f"  Layer {i:2d}  routed experts", *experts)
    shared = step['shared_42']
    print(f"  Layer 42  shared activation L2 {shared['l2']:.5g}  |  largest channels",
          '  '.join(f'{i}={value:+.5g}' for i, value in shared['channels']), flush=True)


def trace(args):
    lab.require((PHASE / 'build/i4-gated').is_file(), 'Run make -C 11-conditional-weight-editing all')
    lab.require(not any(c.isspace() for c in str(args.dir)), 'Use a lab directory without spaces')
    lab.check(args.dir, args.store)
    sys.path.insert(0, str(PHASE))
    from link import Gated, load_tokenizer

    tok = load_tokenizer(args.dir / 'tokenizer.json')
    ids = [0] + list(tok.encode(args.prompt, add_special_tokens=False).ids)
    lab.require(len(ids) > 1 and len(ids) + args.tokens <= 256, 'Use 1 to 255 prompt and output tokens combined')
    result = {'prompt': args.prompt, 'input_ids': ids, 'steps': []}
    print('Live local inference. Prefilling prompt', repr(args.prompt), flush=True)
    with tempfile.TemporaryDirectory() as work:
        routes = Path(work) / 'routes.csv'
        engine = Gated(args.store, routes, 2048)
        try:
            engine.clear_patches()
            engine.reset()
            result['prefill_seconds'] = engine.prefill_only(ids[:-1])
            # The interposer only runs at a loaded patch site. Always bypass the edit.
            engine.load_patch(args.dir / lab.PATCH)
            generated = []
            token = ids[-1]
            for i in range(args.tokens):
                offset = routes.stat().st_size
                start = time.monotonic()
                output, keys = engine.generate(token, 1, lambda key: False)
                elapsed = time.monotonic() - start
                stats = engine.stats()
                lab.require(stats['patch_hits'] == 0 and stats['pos'] == len(ids) + i,
                            'Unexpected edit or sequence position')
                token = output[0]
                generated.append(token)
                step = dict(id=token, answer=tok.decode(generated, skip_special_tokens=False),
                            seconds=elapsed, experts=read_routes(routes, offset),
                            shared_42=summarize(keys[0]))
                result['steps'].append(step)
                show(step, args.layer)
        finally:
            engine.close()
    print('Verified zero edits applied.')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prompt', help='Generate from this raw text. Omit for recorded replay.')
    parser.add_argument('--store', type=Path)
    parser.add_argument('--dir', type=Path, default=Path.home() / 'substrate-lab')
    parser.add_argument('--tokens', type=int, help='Fixed generation length, 1 to 32 (default 2)')
    parser.add_argument('--save', type=Path, help='Write prompt and trace to a new JSON file')
    layers = parser.add_mutually_exclusive_group()
    layers.add_argument('--layer', type=int, choices=range(43), metavar='0-42', default=42)
    layers.add_argument('--all-layers', action='store_const', dest='layer', const=None)
    args = parser.parse_args()
    if args.prompt is None:
        if args.store or args.save or args.tokens is not None:
            parser.error('Specify --prompt and --store for live generation')
        recorded = json.loads(EXAMPLE.read_text())
        print('Recorded Pi 5 trace. No inference running. Prompt', repr(recorded['prompt']))
        for step in recorded['steps']:
            show(step, args.layer)
        return
    if not args.store or not args.prompt.strip():
        parser.error('Live inference requires a nonempty --prompt and --store')
    if args.tokens is None:
        args.tokens = 2
    if not 1 <= args.tokens <= 32:
        parser.error('Use --tokens 1 to 32')
    if args.save and args.save.exists():
        parser.error('Choose a new trace file')
    result = trace(args)
    if args.save:
        with args.save.open('x') as f:
            json.dump(result, f, allow_nan=False)
            f.write('\n')


if __name__ == '__main__':
    try:
        main()
    except (OSError, RuntimeError, ValueError, ImportError) as exc:
        sys.exit(str(exc))
