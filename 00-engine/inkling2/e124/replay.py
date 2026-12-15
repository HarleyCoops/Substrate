"""Replay the E124 ZIP without executing code from it. Requires NumPy."""
import json
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import experiment as exp
from expert_map import aggregate


def replay(path):
    with zipfile.ZipFile(path) as archive, tempfile.TemporaryDirectory() as tmp:
        manifest = json.loads(archive.read('manifest.json'))
        design = json.loads(archive.read('study.json'))
        if manifest['sha256'] != exp.SHA or design != exp.design(24):
            raise ValueError('Expected the 24-block IQ2_XXS design')
        for suffix in ('bin', 'tsv'):
            name = 'study.' + suffix
            (Path(tmp)/name).write_bytes(archive.read(name))
        rows = exp.unpack(Path(tmp)/'study', design)
        summary, _ = exp.report(rows, tmp)
        print('Primary difference', summary['difference'])
    splits = {}
    for name, subset in [('pilot', [r for r in rows if r['block'] < 4]),
                         ('new', [r for r in rows if r['block'] >= 4]),
                         ('all', rows)]:
        n, counts, _ = aggregate(subset)
        splits[name] = counts
        p = counts / (8*n)
        effective = 2**(-(p*np.log2(np.where(p>0,p,1))).sum(-1))
        shifts = np.abs(counts[2]-counts[0])
        top = np.argsort(-shifts.ravel(), kind='stable')[:12]
        print(name, len(subset), n, counts.sum(), 'L17 E124', counts[:,11,124].tolist(),
              'effective', effective[:,11].round(3))
        print('Largest shifts', [(int(i//128+6),int(i%128)) for i in top])
    train, test = splits['pilot'], splits['new']
    for budget in (4,8,16,32):
        for label, scores in [('layer',train.sum(0,keepdims=True)),('layer+pass',train)]:
            ids = np.argsort(-scores,axis=-1,kind='stable')[...,:budget]
            hits = np.take_along_axis(test,ids,axis=-1)
            print(budget,label,'coverage',f'{hits.sum()/test.sum():.3%}',
                  'L17',f'{hits[:,11].sum()/test[:,11].sum():.3%}')


if __name__ == '__main__':
    replay(sys.argv[1])
