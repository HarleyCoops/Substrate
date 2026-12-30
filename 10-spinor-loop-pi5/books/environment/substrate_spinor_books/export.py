"""Export a standalone copy without touching an existing directory."""
import sys
from pathlib import Path
import shutil
import hashlib


def main():
    if len(sys.argv)!=2:
        raise SystemExit('Usage: python -m substrate_spinor_books.export NEW_DIRECTORY')
    src = Path(__file__).parent/'experiment'
    for line in (src/'SHA256SUMS').read_text().splitlines():
        sha, filename = line.split('  ',1)
        if hashlib.sha256((src/filename).read_bytes()).hexdigest()!=sha:
            raise ValueError(filename)
    shutil.copytree(src,Path(sys.argv[1]))
    print('Exported',sys.argv[1])


if __name__=='__main__':
    main()
