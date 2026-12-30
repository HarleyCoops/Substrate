"""Construct 32 unique source pairs per book, leaving option order to the taskset."""
from collections import Counter
from pathlib import Path
import json
import random
import sys


def make(root):
    rng = random.Random(813)
    cases = []
    for name in ['dakota','hvac']:
        lines = (root/name/'heldout.txt').read_text().splitlines()
        if name=='dakota':
            # The forward headwords in this transcription carry the stress apostrophe.
            parsed = [line.split(' = ',1) for line in lines if "'" in line.split(' = ')[0]]
            freq = Counter(p for p,g in parsed)
            records = [(p+' = ',g) for p,g in parsed if freq[p]==1 and len(g)>5]
        else:
            # Split after a whole word. Each continuation has exactly five words.
            records = [(' '.join(line.split()[:8])+' ',' '.join(line.split()[8:13]))
                       for line in lines if len(line.split())>=13]
        rng.shuffle(records)
        assert len(records)>=32
        records = records[:32]
        assert len(set(g for _,g in records))==32
        for i,(prefix,gold) in enumerate(records):
            cases.append(dict(book=name,id=f'{name}-{i:02}',prefix=prefix,gold=gold,foil=records[i^1][1]))
    return cases


if __name__=='__main__':
    path=Path('environment/substrate_spinor_books/cases.json')
    path.write_text(json.dumps(make(Path(sys.argv[1])),ensure_ascii=False,indent=2)+'\n')
