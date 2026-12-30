#!/usr/bin/env python3
"""Resume a verified download of the public INTELLECT-4 SUBI4ST store. Standard library only."""
import argparse
import hashlib
from http.client import HTTPException
import json
import os
from pathlib import Path
import re
import shutil
import sys
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

REPO = 'HarleyCooper/INTELLECT-4-Substrate-Store'
NAME = 'intellect-4-i4-iq1s-q8.store'
SIZE = 67_912_630_272
SHA256 = '2a8e33453322bea68efe7fa2f8fc4f1d30dde7827d50ea94388fb9a33a3584b6'
PART_SIZE = 1 << 30
BUFFER = 4 << 20


def open_hub(revision, path):
    url = f'https://huggingface.co/{REPO}/resolve/{revision}/{path}'
    return urlopen(Request(url, headers={'User-Agent': 'Substrate-kit/1.0'}), timeout=120)


def get_manifest():
    try:
        with open_hub('main', 'config.json') as r:
            m = json.loads(r.read(1 << 20))
    except HTTPError as e:
        if e.code == 404:
            raise ValueError('The release manifest is not available. Check the model card.') from e
        raise
    if (m['filename'], m['bytes'], m['sha256']) != (NAME, SIZE, SHA256):
        raise ValueError('Store identity differs from this kit')
    if not re.fullmatch('[a-f0-9]{40}', m['revision']) or len(m['parts']) != (SIZE+PART_SIZE-1)//PART_SIZE:
        raise ValueError('Invalid release revision or part count')
    for i, item in enumerate(m['parts']):
        if (item['path'] != f'parts/{NAME}.{i:03d}' or item['bytes'] != min(PART_SIZE, SIZE-i*PART_SIZE)
                or not re.fullmatch('[a-f0-9]{64}', item['sha256'])):
            raise ValueError(f'Invalid part descriptor {i}')
    return m


def read_segment(f, size, dest=None):
    digest = hashlib.sha256()
    while size:
        block = f.read(min(BUFFER, size))
        if not block:
            raise EOFError('Transfer ended early')
        if dest is not None:
            dest.write(block)
        digest.update(block)
        size -= len(block)
    return digest.hexdigest()


def verify(path):
    if path.stat().st_size != SIZE:
        raise ValueError(f'Unexpected file size at {path}')
    print('Checking every byte against the reference SHA-256…', flush=True)
    with path.open('rb') as f:
        if hashlib.file_digest(f, 'sha256').hexdigest() != SHA256:
            raise ValueError(f'Full digest mismatch at {path}. No existing store was replaced.')
    print('Verified', SHA256, path)


def download(directory):
    import fcntl  # target platform is the Pi or a Unix staging host
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / NAME
    partial = directory / (NAME+'.partial')
    if target.exists():
        verify(target)
        return
    manifest = get_manifest()
    fd = os.open(partial, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, 'r+b') as out:
        fcntl.flock(out, fcntl.LOCK_EX | fcntl.LOCK_NB)
        status = os.fstat(fd)
        if status.st_nlink != 1 or status.st_size > SIZE:
            raise ValueError('Unexpected partial file. Use a fresh destination.')
        existing = status.st_size
        for n, part in enumerate(manifest['parts'], 1):
            start = out.tell()
            size = part['bytes']
            label = f"[{n}/{len(manifest['parts'])}]"
            if existing >= start+size and read_segment(out, size) == part['sha256']:
                print(label, 'Already verified', flush=True)
                continue
            out.seek(start)
            # Only the incomplete or damaged part is downloaded again.
            if shutil.disk_usage(directory).free < SIZE - existing + (64 << 20):
                raise ValueError('Insufficient space. Allow at least 68 GB for a new store.')
            for attempt in range(5):
                try:
                    out.seek(start)
                    with open_hub(manifest['revision'], part['path']) as response:
                        if read_segment(response, size, out) != part['sha256'] or response.read(1):
                            raise EOFError('Part hash or length mismatch')
                    out.flush()
                    os.fsync(fd)
                    existing = max(existing, start+size)
                    print(label, 'Downloaded and verified', flush=True)
                    break
                except (OSError, EOFError, HTTPException) as e:
                    if attempt == 4:
                        raise
                    print(label, 'Retrying', type(e).__name__, flush=True)
                    time.sleep(2**attempt)
        verify(partial)
        # Publish without overwriting an existing store. Both paths are on one filesystem.
        os.link(partial, target)
        partial.unlink()
        print('Ready', target)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path, help='Local directory on NVMe, e.g. /mnt/nvme/intellect4')
    parser.add_argument('--verify-only', action='store_true', help='Check an existing store without network access')
    args = parser.parse_args()
    try:
        if args.verify_only:
            verify(args.directory / NAME)
        else:
            download(args.directory)
    except (ValueError, OSError, EOFError, HTTPException, KeyError, TypeError) as exc:
        sys.exit(f'Download stopped. {exc}')
