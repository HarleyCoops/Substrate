"""Convert a trusted training output and verify a GPU holdout score on CPU."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import torch
from safetensors.torch import save_file, load_file
from fit import Books, evaluate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('folder',type=Path)
    args = parser.parse_args()
    folder = args.folder
    torch.set_num_threads(1)
    meta = json.loads((folder/'results.json').read_text())
    test = (folder/'heldout.txt').read_bytes()
    assert hashlib.sha256(test).hexdigest() == meta['heldout_sha256']
    net = Books().eval()
    target = folder/'model.safetensors'
    if not target.exists():
        state = torch.load(folder/'final.pt',weights_only=True,map_location='cpu')
        net.load_state_dict(state,strict=True)
        if not all(v.isfinite().all() for v in state.values()):
            raise ValueError('non-finite weights')
        save_file(state,str(target))
    net.load_state_dict(load_file(target),strict=True)
    # Score the same positions with the same batch boundaries on the Pi.
    started = time.perf_counter()
    score = evaluate(net,test,512,3,'cpu')
    delta = abs(score['bpb'] - meta['heldout']['512x3']['bpb'])
    if delta > 1e-4:
        raise ValueError(f'BPB drift {delta}')
    report = dict(torch=str(torch.__version__),device='cpu',seconds=time.perf_counter()-started,
                  model_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
                  heldout_512x3=score,absolute_bpb_difference=delta)
    print(report,flush=True)
    (folder/'verified.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    main()
