"""Stage a self-contained Prime source folder with an allow-list of public files."""
import hashlib
import json
import shutil
import sys
from pathlib import Path

root = Path(sys.argv[1]).resolve()
out = Path(sys.argv[2]).resolve()
shutil.copytree('environment',out,ignore=shutil.ignore_patterns('__pycache__','dist','.venv','*.pyc'))
dest = out/'substrate_spinor_books'/'experiment'
dest.mkdir()
for f in ('spinor98.py','fit.py','test_books.py','verify.py','../model.py','EXPERIMENT.md'):
    shutil.copyfile(f,dest/Path(f).name)
for book in ('hvac','dakota'):
    folder = dest/book
    folder.mkdir()
    meta=json.loads((root/book/'manifest.json').read_text())
    if book=='dakota':
        meta['sources']={Path(k).name:v for k,v in meta['sources'].items()}
    else:
        shutil.copyfile(root/book/'RIGHTS.md',folder/'RIGHTS.md')
    (folder/'manifest.json').write_text(json.dumps(meta,indent=2)+'\n')
    for split in ('train','heldout'):
        b=(root/book/(split+'.txt')).read_bytes()
        assert hashlib.sha256(b).hexdigest()==meta[split]['sha256']
        (folder/(split+'.txt')).write_bytes(b)
hashes = [f'{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.relative_to(dest)}\n'
          for f in sorted(dest.rglob('*')) if f.is_file()]
(dest/'SHA256SUMS').write_text(''.join(hashes))
