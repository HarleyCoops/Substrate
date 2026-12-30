"""Fetch the immutable input splits and model files. Verify contents before serving."""
import hashlib
import json
from pathlib import Path
import sys
from huggingface_hub import hf_hub_download

root = Path(sys.argv[1])
refs = json.loads(Path(__file__).with_name('revisions.json').read_text())
for name,ref in refs.items():
    local = root/name
    for f in ['results.json','verified.json','manifest.json','model.safetensors','train.txt','heldout.txt'] + (['RIGHTS.md'] if name=='hvac' else []):
        hf_hub_download(repo_id=ref['repo'],filename=f,revision=ref['sha'],local_dir=local)
    report = json.loads((local/'results.json').read_text())
    for f,sha in [('train.txt',report['train_sha256']),('heldout.txt',report['heldout_sha256']),
                  ('model.safetensors',ref['model_sha256'])]:
        if hashlib.sha256((local/f).read_bytes()).hexdigest()!=sha:
            raise ValueError(f'Failed verification of {name}/{f}')
    print('Verified',name,ref['sha'])
