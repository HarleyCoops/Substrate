"""Substrate learning kit. Replay and fetch use the Python standard library."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import struct
import sys
import tempfile
import time
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
I4 = ROOT / '08-intellect4-pi5'
RUN = I4 / 'pi/results/2026-12-29-alphaedit-pi5'
PILOT = ROOT / '11-conditional-weight-editing/results/pilot01.json'
ENGINE = I4 / 'build/intellect4-pi5'
STORE_SHA = '2a8e33453322bea68efe7fa2f8fc4f1d30dde7827d50ea94388fb9a33a3584b6'
PATCH = 'patches/wow_peak_u_shared.subp'
FILES = {
    'tokenizer.json': ('PrimeIntellect/INTELLECT-4', '443d0b7be99c37a3fd7a7bbdce1fb29ccb8c3a57',
                       'd530214eb867f380ca0f76c1f2064439b4b1bd6e5056cbff1100fb4088b695ac'),
    PATCH: ('HarleyCooper/INTELLECT-4-SUBPATCH1-ThirdSurface', '46f20781cb88c32325befd6ba850ef9578a4b630',
            'e1e9a6375ca588f479cd30a7bfdb67c800c30f211b4299c9a03770e71f9321fa'),
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def fetch(folder):
    for name, (repo, rev, expected) in FILES.items():
        dest = folder / name
        if not dest.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            url = f'https://huggingface.co/{repo}/resolve/{rev}/{name}'
            with urlopen(url, timeout=60) as response:
                data = response.read(12_000_000)
            require(hashlib.sha256(data).hexdigest() == expected, f'Download mismatch for {name}')
            with dest.open('xb') as f:
                f.write(data)
        require(sha(dest) == expected, f'Existing {name} differs. Use an empty directory.')
        print('Verified', name, expected)
    print('Downloaded materials contain no base weights.')


def replay():
    pilot = json.loads(PILOT.read_text())
    rows = [r for r in pilot['cases'] if r['split'] == 'test']
    require(len(rows) == 8 and len({r['id'] for r in rows}) == 8, 'Expected eight distinct test cases')
    print('Recorded Phase 11 decisions only. No model loaded.')
    print('policy          opening   phrase    control fires')
    for name in ['off', 'on', 'linear', 'rms', 'spin', 'oracle']:
        opening = phrase = fires = 0
        for row in rows:
            if name == 'oracle':
                active = row['on']['opening'] and not row['off']['opening']
            elif name in ('on', 'off'):
                active = name == 'on'
            else:
                active = row['apply'][name]
            selected = row['on' if active else 'off']
            opening += selected['opening']
            phrase += selected['phrase']
            fires += active and not row['id'].endswith('_duha')
        ref = pilot['test'][name]
        require((opening, phrase, fires) == (ref['opening'], ref['phrase'], ref['control_fires']),
                f'Replay disagrees with published {name} counts')
        print(f'{name:15} {opening}/8       {phrase}/8       {fires}/6')
    print('Oracle chooses the patch only for a measured wrong-to-right opening.')
    print('No learned gate passed. Which cases could neither action repair?')
    print(', '.join(r['id'] for r in rows if not r['on']['opening'] and not r['off']['opening']))


def check(folder, store, full=False):
    for name, (_, _, expected) in FILES.items():
        require(sha(folder / name) == expected, f'Wrong artifact {name}')
    pilot = json.loads(PILOT.read_text())
    require(store.is_file() and store.stat().st_size == pilot['store_bytes'], 'Wrong .store size or missing store')
    with store.open('rb') as f:
        h = f.read(4096)
        size, offset, length = struct.unpack_from('<QQQ', h, 16)
        require(h[:8] == b'SUBI4ST\0' and size == pilot['store_bytes'] and offset == 4096
                and 0 < length < 32*1024**2, 'Unexpected SUBI4ST header')
        manifest = hashlib.sha256(f.read(length)).hexdigest()
        require(manifest == h[256:288].hex() == pilot['store_manifest'], 'Store manifest mismatch')
    print('Verified tokenizer, patch, store length and manifest', manifest, flush=True)
    if full:
        print('Checking all store bytes. This can take several minutes.', flush=True)
        require(sha(store) == STORE_SHA, 'Full store digest mismatch')
        print('Verified complete store', STORE_SHA, flush=True)
    else:
        print('Tensor payload not checked. Run check --full before live use.')


def live(folder, store):
    require(platform.machine() == 'aarch64' and sys.platform == 'linux', 'Live requires AArch64 Linux')
    require(os.access(ENGINE, os.X_OK), 'Build first with make -C 08-intellect4-pi5 all check')
    require('asimddp' in Path('/proc/cpuinfo').read_text(), 'CPU needs Arm dot-product instructions')
    require(shutil.disk_usage(folder).free > 256*1024**2, 'Leave 256 MiB free for temporary files')
    require(not any(c.isspace() for c in str(folder)), 'Use a lab directory without spaces')
    sys.path.insert(0, str(I4 / 'edit'))
    import numpy as np
    from pi5_verify_edits import Pi5PipeEngine, load_tokenizer, logit_metrics, subp
    tok = load_tokenizer(folder / 'tokenizer.json')
    overlay = folder / PATCH
    _, records, _ = subp.load_subpatch(overlay, store_path=store)
    print('Patch (layer, rank)', [(r.layer, r.rank) for r in records], flush=True)
    cases = json.loads((RUN / 'alphaedit_h200_results.json').read_text())['pi5_verification_cases']
    # Target and unrelated control use exactly the same single patch.
    engine = Pi5PipeEngine(ENGINE, store)
    try:
        for name, length in [('wow_paraphrase_1', 1), ('ctrl_math_391', 2)]:
            case = next(c for c in cases if c['name'] == name)
            ids = [0] + list(tok.encode(case['prompt'], add_special_tokens=False).ids)
            require(ids == case['prompt_ids'], 'Prompt tokenization differs from reference')
            print('Prompt', case['prompt'], 'input IDs', ids, flush=True)
            with tempfile.TemporaryDirectory(dir=folder) as work:
                kv = Path(work) / 'prefix.kv'
                engine.clear_patches()
                engine.reset()
                print('Prefill seconds', round(engine.prefill_only(ids[:-1]), 3), flush=True)
                engine.save_kv(kv)
                outputs, vectors = {}, {}
                for arm in ['base', 'edited', 'cleared']:
                    engine.clear_patches()
                    if arm == 'edited':
                        engine.load_patch(overlay)
                    before = engine.stats()['patch_hits']
                    start = time.perf_counter()
                    first, _ = engine.gen_from_kv(kv, ids[-1], 1)
                    scores = engine.dump_logits(Path(work) / 'scores.f32')
                    require(scores.shape == (129280,) and np.isfinite(scores).all()
                            and first == [int(scores.argmax())], 'Unexpected first-step scores')
                    generated = first
                    if length > 1:
                        generated, _ = engine.gen_from_kv(kv, ids[-1], length)
                    elapsed = time.perf_counter() - start
                    hits = engine.stats()['patch_hits'] - before
                    require(len(generated) == length and generated[:1] == first, 'Inconsistent generation')
                    require((hits > 0) if arm == 'edited' else (hits == 0), 'Unexpected patch activity')
                    vectors[arm] = scores
                    outputs[arm] = generated
                    best = logit_metrics(scores, tok)['top5'][0]
                    print(json.dumps(dict(case=name, arm=arm, ids=generated, text=tok.decode(generated),
                                          first_probability=round(best['prob'], 6), hits=hits,
                                          seconds=round(elapsed, 3))), flush=True)
                require(vectors['base'].tobytes() == vectors['cleared'].tobytes()
                        and outputs['base'] == outputs['cleared'], 'Rollback mismatch')
                print('Rollback verified for all 129280 first-step scores and generated IDs.', flush=True)
                if name == 'wow_paraphrase_1':
                    require(outputs['base'] == [24] and outputs['edited'] == [55], 'Target did not reproduce')
                else:
                    require(outputs['base'] == outputs['edited'] == [223, 23005], 'Control drift')
    finally:
        engine.close()
    print('PASS. One first-token repair, one two-token control and two exact rollback checks.')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', choices=['replay', 'fetch', 'check', 'live'])
    p.add_argument('--dir', type=Path, default=Path.home() / 'substrate-lab')
    p.add_argument('--store', type=Path)
    p.add_argument('--full', action='store_true', help='Stream the entire store for integrity verification')
    args = p.parse_args()
    if args.command == 'replay':
        replay()
    elif args.command == 'fetch':
        fetch(args.dir)
    else:
        if not args.store:
            p.error('Pass --store PATH to a local SUBI4ST file')
        check(args.dir, args.store, args.full)
        if args.command == 'live':
            live(args.dir.resolve(), args.store.resolve())


if __name__ == '__main__':
    try:
        main()
    except (ValueError, OSError, RuntimeError, ImportError) as e:
        sys.exit(f'Lab stopped. {e}')
