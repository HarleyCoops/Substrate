"""Train byte predictors on the Pi CPU and export a fixed-size trusted image per seed."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import subprocess
import time

import numpy as np
import torch
import torch.nn.functional as F

from model import ARMS, Loop, T, rope

BASE = '5ca83e3d4f32eff3e4a81f14cd3a21f9fa77fa33'
STEPS, BATCH = 512, 8
SEEDS = (42, 43, 44)
DEPTHS = (1, 3, 6, 12)
OUT = Path('build')


def digest(data):
    return hashlib.sha256(data).hexdigest()


def corpus():
    def git(*args):
        return subprocess.check_output(['git', '-C', '..', *args])
    names = git('ls-tree', '-r', '--name-only', BASE).decode().splitlines()
    dirs = tuple(f'{i:02}-' for i in range(9))
    docs = [p for p in names if p.endswith('.md') and p.startswith(dirs) and 'results/' not in p]
    train = b'\n'.join(git('show', f'{BASE}:{p}') for p in docs)
    hold = git('show', BASE + ':09-looped-wsp-pi5/README.md')
    chunks = dict.fromkeys(hold[i:i+T+1] for i in range(0, len(hold)-T, T+1))
    data = random.Random(710).sample([c for c in chunks if c not in train], 128)
    return train, np.frombuffer(b''.join(data), dtype='u1').reshape(128, T+1)


def batch_indices(seed, n):
    rng = torch.Generator().manual_seed(seed+100)
    return torch.randint(n-T, (STEPS, BATCH, 1), generator=rng) + torch.arange(T+1)


def depths(seed):
    rng = random.Random(seed + 300)
    return [2 + rng.randrange(6) for _ in range(STEPS)]


def fit(arm, seed, samples, variable):
    start = time.monotonic()
    model = Loop(arm, seed).float()
    opt = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.01)
    curve = []
    schedule = depths(seed) if variable else [3]*STEPS
    for i, window in enumerate(samples):
        opt.param_groups[0]['lr'] = .003 * min(1., (i+1)/25, .05 + (STEPS-1-i)/100)
        opt.zero_grad(set_to_none=True)
        logits = model(window[:, :-1], schedule[i], anchored=variable, truncate=variable)
        loss = F.cross_entropy(logits.flatten(0, 1), window[:, 1:].reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        if (i+1) % 128 == 0:
            curve.append(loss.item()/math.log(2))
            print(seed, arm, i+1, 'batch bpb', round(curve[-1], 4), flush=True)
    return model.double().eval(), dict(train_batch_bpb=curve, seconds=time.monotonic()-start)


@torch.no_grad()
def evaluate(net, test, r, variable):
    logits = net(test[:, :-1], r, anchored=variable)
    nll = F.cross_entropy(logits.flatten(0, 1), test[:, 1:].reshape(-1))
    return dict(bpb=nll.item()/math.log(2), correct=int((logits.argmax(-1)==test[:, 1:]).sum()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--variable', action='store_true')
    variable = parser.parse_args().variable
    out = OUT/'variable' if variable else OUT
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    out.mkdir(exist_ok=True, parents=True)
    train, hold = corpus()
    stream = torch.from_numpy(np.frombuffer(train, dtype='u1').copy()).long()
    test = torch.tensor(hold, dtype=torch.long)
    report = dict(base=BASE, train_bytes=len(train), train_sha256=digest(train),
                  hold_sha256=digest(hold.tobytes()), eval_bytes=hold.shape[0]*T,
                  steps=STEPS, batch=BATCH, context=T, torch=str(torch.__version__), runs={})
    for i, seed in enumerate(SEEDS):
        sampled = stream[batch_indices(seed, len(stream))]
        runs = report['runs'][seed] = {'sample_sha256': digest(sampled.byte().numpy().tobytes())}
        if variable:
            runs['depths_sha256'] = digest(bytes(depths(seed)))
            runs['forward_cycles'] = sum(depths(seed))
        weights = {}
        for arm in ARMS[i:] + ARMS[:i]:
            net, meta = fit(arm, seed, sampled, variable)
            weights[arm] = net.export().tobytes()
            runs[arm] = dict(**meta, params=sum(p.numel() for p in net.parameters()),
                             reference={r:evaluate(net, test, r, variable) for r in DEPTHS})
        data = b''.join(weights[a] for a in ARMS) + rope().numpy().astype('<f8').tobytes() + hold.tobytes()
        runs['payload_sha256'] = digest(data)
        (out/f'seed{seed}.bin').write_bytes(data)
        (out/'train.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
        print('exported', seed, len(data), runs['payload_sha256'], flush=True)


if __name__ == '__main__':
    main()
