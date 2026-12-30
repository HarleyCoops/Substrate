"""Verify the deployed heads, the policy and tool calls via the HTTP service."""
import json
from pathlib import Path
from statistics import median
import sys
from time import perf_counter
from urllib.request import Request, urlopen

from actions import respond

DATA = Path(__file__).with_name('routing')
URL = sys.argv[1].rstrip('/') if len(sys.argv)>1 else 'http://127.0.0.1:8797'


def call(q, mode):
    data = json.dumps(dict(question=q, mode=mode)).encode()
    req = Request(URL+'/respond', data=data, headers={'Content-Type':'application/json'})
    with urlopen(req, timeout=20) as f:
        return json.load(f)


def check(mode):
    metrics = json.loads((DATA/'metrics.json').read_text())
    labels = metrics['actions']
    matrix = [[0]*3 for _ in labels]
    final = calls = baseline = unconditional = 0
    times = []
    for q in (DATA/'test.txt').read_text().splitlines():
        if q in labels:
            expected = q
            continue
        start = perf_counter()
        r = call(q,mode)
        times.append((perf_counter()-start)*1000)
        fallback = respond(q, 'LOOKUP')
        baseline += int(fallback['action'] == expected)
        unconditional += len(fallback['tool_calls'])
        calls += len(r['tool_calls'])
        matrix[labels.index(expected)][labels.index(r['proposed_action'])] += 1
        assert r['answer'] and r['notice'] and r['mode']==mode
        if r['action']=='LOOKUP':
            assert r['matches'] and r['tool_calls']==[dict(name='guide_lookup', units=[m['unit'] for m in r['matches']])]
            assert all(m['chapter_pages'] for m in r['matches']) and r['url'].startswith('https://github.com/')
        if r['action']=='ANSWER':
            assert not r['tool_calls'] and not r['matches']
        if r['action']==expected:
            final += 1
        else:
            print('Final mismatch', q, expected, r['action'])
    assert matrix==metrics[mode]['confusion'],matrix
    print('Policy with fixed LOOKUP proposal',baseline,'correct,',unconditional,'calls')
    print(mode, 'proposals', metrics[mode]['correct'], 'final', final, '/', len(times),
          'calls',calls,'median ms', round(median(times),2), flush=True)
    assert final == len(times)
    for q, action, unit in [
        ('What does TXV mean?', 'ANSWER', None),
        ('Why does the compressor keep knocking?', 'LOOKUP', 'ac59-fault-02'),
        ('compressor knocking', 'LOOKUP', 'ac59-fault-02'),
        ('My AC is blowing warm air', 'LOOKUP', 'ac59-maint-02'),
        ('Why won’t my AC start?', 'LOOKUP', 'ac59-fault-04'),
        ('My AC is not cooling', 'LOOKUP', 'ac59-maint-02'),
        ('The AC blows warm air', 'LOOKUP', 'ac59-maint-02'),
        ('Something is wrong', 'CLARIFY', None),
        ('Find a WiFi password', 'CLARIFY', None),
        ('Low-pressure cutout short-cycling on a water-cooled unit', 'CLARIFY', None),
        ('High discharge pressure', 'CLARIFY', None),
    ]:
        r = call(q,mode)
        assert r['action']==action, (q,r)
        if unit:
            assert r['matches'][0]['unit']==unit
        else:
            assert not r['matches']
    assert not r['tool_calls'] and set(r['choices'])=={'air-cooled','water-cooled'}
    for kind in r['choices']:
        answer = call('High discharge pressure '+kind,mode)
        expected = 'ac59-diag-01' if kind=='water-cooled' else 'ac59-diag-02'
        assert answer['action']=='LOOKUP' and answer['tool_calls'][0]['units']==[expected]


if __name__ == '__main__':
    for mode in ['combined','words']:
        check(mode)
