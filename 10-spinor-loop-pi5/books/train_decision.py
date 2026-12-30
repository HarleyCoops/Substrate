"""Fit a supervised linear head. The checkpoint and the public Prime taskset stay untouched."""
import json
from pathlib import Path
import sys

import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from decision import ACTIONS, DATA, combine, digest, features, terms
from guide import normalize
from spinor98 import Books


def examples(path):
    label = None
    for row in path.read_text().splitlines():
        if row in ACTIONS:
            label = ACTIONS.index(row)
        elif row.strip():
            assert label is not None
            yield row, label


def rounded(tensor):
    return [round(float(value), 7) for value in tensor]


def fit(x, y):
    # Dual ridge regression, centered class targets. No optimizer or random sampling.
    targets = F.one_hot(y, len(ACTIONS)).float() - 1/len(ACTIONS)
    return x.T @ torch.linalg.solve(x @ x.T + 0.2*torch.eye(len(x)), targets)


@torch.inference_mode()
def main(checkpoint):
    torch.set_num_threads(1)
    net = Books().eval()
    net.load_state_dict(load_file(checkpoint))
    train = list(examples(DATA/'train.txt'))
    test = list(examples(DATA/'test.txt'))
    assert len({normalize(q) for q,_ in train+test}) == len(train)+len(test)
    vocab = sorted(set().union(*(terms(q) for q,_ in train)))
    states, words = map(torch.stack, zip(*(features(net,q,vocab) for q,_ in train+test)))
    n = len(train)
    center = states[:n].mean(0)
    x = combine(states, words, center)
    y = torch.tensor([label for _,label in train+test])
    report = dict(train=n, test=len(test), actions=ACTIONS)
    for name,inputs in [('words',words), ('states',x[:,:len(center)]), ('combined',x)]:
        weights = fit(inputs[:n], y[:n])
        rows = [rounded(row) for row in weights]
        scores = inputs[n:] @ torch.tensor(rows)
        pred = scores.argmax(1)
        if name == 'words':
            word_weights = rows
            pred[scores.abs().amax(1) == 0] = ACTIONS.index('CLARIFY')
        matrix = torch.bincount(3*y[n:]+pred, minlength=9).reshape(3,3)
        report[name] = dict(correct=int(matrix.trace()), confusion=matrix.tolist())
        print(name, report[name], flush=True)
        if name == 'combined':
            for (q,label), p in zip(test,pred):
                if label != p:
                    print(q, ACTIONS[label], '->', ACTIONS[p])
            head = dict(checkpoint=digest(checkpoint), training=digest(DATA/'train.txt'),
                        actions=ACTIONS, vocab=vocab, center=rounded(center), weights=rows, word_weights=word_weights)
            (DATA/'head.json').write_text(json.dumps(head, separators=(',',':'))+'\n')
    (DATA/'metrics.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__ == '__main__':
    main(Path(sys.argv[1]))
