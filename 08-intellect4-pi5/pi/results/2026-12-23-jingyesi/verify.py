"""Validate and replay the two recorded Pi traces. No inference or network access."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def check(ok, label):
    if not ok:
        raise ValueError(label)


def forwarded(result):
    # The last sample was emitted but was never fed back to the engine.
    return result['prompt_token_ids'] + result['generated_token_ids'][:-1]


def validate(rows, positions):
    check(len(rows) == positions * 43, 'incomplete trace')
    groups = [[] for _ in range(positions)]
    for i, row in enumerate(rows):
        pos, expected = divmod(i, 43)
        layer, size, index, *ids = row
        check(layer == expected and 0 <= index < size, f'bad row {i+1}')
        check(len(ids) == len(set(ids)) == 6 and min(ids) >= 0 and max(ids) < 256,
              f'invalid expert IDs on row {i+1}')
        groups[pos].append(tuple(ids))
    return groups


def compare(left, right):
    pairs = list(zip(left, right))
    shared = [len(set(a) & set(b)) for a, b in pairs]
    return dict(by_layer=shared, hash_shared=sum(shared[:3]), learned_shared=sum(shared[3:]),
                learned_ordered=sum(a == b for a, b in pairs[3:]),
                learned_same_set=shared[3:].count(6))


def load(tokenizer=None):
    for item in (ROOT / 'SHA256SUMS').read_text().splitlines():
        sha, name = item.split()
        check(hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == sha, name)
    protocol = json.loads((ROOT / 'protocol.json').read_bytes())
    records = json.loads((ROOT / 'tokens.json').read_bytes())
    if tokenizer:
        from tokenizers import Tokenizer
        check(hashlib.sha256(tokenizer.read_bytes()).hexdigest() == protocol['tokenizer_json_sha256'],
              'wrong tokenizer')
        codec = Tokenizer.from_file(str(tokenizer))
    traces = []
    for case in protocol['cases_in_order']:
        name = case['label']
        record = records[name]
        result = json.loads((ROOT / name / 'engine.json').read_bytes())
        prompt, output = result['prompt_token_ids'], result['generated_token_ids']
        tokens = record['tokens']
        check(prompt == case['ids'] and len(prompt) == 6 and len(output) == 16, 'input/length')
        check([t['id'] for t in tokens] == prompt + output, 'token IDs')
        check([t['id'] for t in tokens if t['forwarded']] == forwarded(result), 'forwarded IDs')
        check(result['final_pos'] == len(forwarded(result)) == 21, 'positions')
        check(record['prompt'] == case['text'], 'prompt')
        text = record['prompt'] + record['generated']
        check(''.join(t['piece'] for t in tokens[1:6]) == case['text'], 'input pieces')
        check(''.join(t['piece'] for t in tokens[6:]) == record['generated'], 'output pieces')
        offset = 0
        for pos, t in enumerate(tokens):
            check(t['position'] == pos and t['phase'] == ('prompt' if pos < 6 else 'generated'), 'phase')
            if pos:
                end = offset + len(t['piece'])
                check(t['span'] == [offset, end], 'character span')
                offset = end
        if tokenizer:
            enc = codec.encode(text, add_special_tokens=False)
            check(enc.ids == (prompt + output)[1:] and codec.decode(output) == record['generated'], 'decode')
            check([list(pair) for pair in enc.offsets] == [t['span'] for t in tokens[1:]], 'offsets')
        check(record['generated'].startswith('疑是地上霜。'), 'next line')
        check(record['prefill_top2'][0]['id'] == output[0], 'first prediction')
        with (ROOT / name / 'routes.csv').open(newline='') as f:
            rows = [list(map(int, row)) for row in csv.reader(f)]
        groups = validate(rows, result['final_pos'])
        for i, row in enumerate(rows):
            pos = i // 43
            check(row[1:3] == ([6, pos] if pos < 6 else [1, 0]), 'batch layout')
        check(result['cache_hits'] + result['cache_misses'] == len(rows) * 6, 'cache demand')
        check(result['cache_prefetches'] == 0 and result['cache_bytes_read'] == result['cache_misses'] * 5439488,
              'expert traffic')
        traces.append(groups)
    a, b = traces
    check(a[:3] == b[:3], 'initial routes')
    comparisons = [compare(x, y) for x, y in zip(a, b)]
    comma = comparisons[5]
    check((comma['hash_shared'], comma['learned_shared'], comma['learned_same_set']) == (18, 138, 0), 'comma')
    check(set(a[5][37]) & set(b[5][37]) == {36}, 'layer 37 at the comma')
    x, y = (records[n]['tokens'] for n in ('textbook', 'earlier'))
    check([t[5]['piece'] for t in (x, y)] == ['，', '，'], 'shared comma')
    check(all(''.join(t['piece'] for t in run[6:13]) == '疑是地上霜。举头' for run in (x, y)),
          'shared continuation')
    check([x[13]['piece'], y[13]['piece']] == ['望', '看'], 'split pieces')
    check(next((i for i in range(6, len(x)) if x[i]['id'] != y[i]['id']), None) == 13, 'first output split')
    check(comparisons[12]['learned_shared'] == 179, 'last common output before split')
    return records, traces, comparisons


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tokenizer', type=Path, help='optional local tokenizer.json for a fresh decode')
    parser.add_argument('--layer', type=int, choices=range(43), metavar='0..42')
    args = parser.parse_args()
    records, traces, comparisons = load(args.tokenizer)
    print('SAVED TRACE REPLAY  |  Raspberry Pi 5  |  INTELLECT-4  |  not live inference')
    for name, r in records.items():
        print(f"\n{name}   {r['started_utc']} to {r['finished_utc']}")
        print('Input:', r['prompt'], '  Generated:', repr(r['generated']))
    print('\nPos  phase    textbook / earlier   shared in learned layers (of 240)')
    x, y = (records[n]['tokens'] for n in ('textbook', 'earlier'))
    for i, c in enumerate(comparisons):
        print(f"{i:2}   {x[i]['phase']:9} {x[i]['piece']!r} / {y[i]['piece']!r}   {c['learned_shared']}")
        if args.layer is not None:
            print(f'     L{args.layer}:', *(g[i][args.layer] for g in traces))
    print('Final samples (no forward pass):', x[-1]['piece'], '/', y[-1]['piece'])
    rows = sum(len(group) for trace in traces for group in trace)
    print(f'OK: {rows:,} rows, {rows * 6:,} selections. First different prediction after 头: 望 / 看.')


if __name__ == '__main__':
    main()
