"""Run locally. Refuse stale images, failed boots, incomplete ablations or score drift."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import platform
import statistics
import struct
import subprocess
from typing import Any

ARMS = ('rms_swiglu', 'rms_bilinear', 'spin_bilinear')
SCHEDULE = (1, 3, 3, 3, 6, 12)
SEEDS = (42, 43, 44)
CPU = 3


def shell(*cmd):
    return subprocess.check_output(cmd, text=True, timeout=60, stdin=subprocess.DEVNULL).strip()


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def directory(variable):
    return Path('build/variable' if variable else 'build')


def run(target, seed, variable=False):
    if target not in ('linux', 'kvm') or seed not in SEEDS:
        raise ValueError('unsupported target or seed')
    root = directory(variable)
    train = json.loads((root/'train.json').read_text())
    reference = train['runs'][str(seed)]
    if ('depths_sha256' in reference) != variable:
        raise ValueError('wrong training regime')
    image = root/f'seed{seed}.bin'
    binary = root/(f'linux{seed}' if target == 'linux' else f'kernel{seed}.elf')
    if (sha(image) != reference['payload_sha256'] or image.stat().st_size != 480128
            or image.read_bytes() not in binary.read_bytes()):
        raise ValueError('training artifact or executable does not match')
    if shell('nm', '-u', binary) or 'NEEDED' in shell('readelf', '-d', binary):
        raise ValueError('not a standalone binary')
    cmd = [binary] if target == 'linux' else [
        'qemu-system-aarch64', '-machine', 'virt,accel=kvm,gic-version=host',
        '-cpu', 'host', '-m', '1G', '-smp', '1', '-nodefaults', '-display', 'none',
        '-serial', 'stdio', '-kernel', binary]
    lines = shell('taskset', '-c', str(CPU), *cmd).splitlines()
    if len(lines) != 2 + len(SCHEDULE)*len(ARMS) or lines[-1] != 'DONE':
        raise RuntimeError(f'incomplete run: {lines[-2:]}')
    el, freq = (int(n, 16) for n in lines[0].split())
    if el != int(target == 'kvm') or freq <= 0:
        raise RuntimeError('unexpected EL or timer')
    rows = []
    for i, line in enumerate(lines[1:-1]):
        rnd, arm, depth, ticks, hits, raw = (int(n, 16) for n in line.split())
        if (rnd, arm, depth) != (i//3, (i//3+i)%3, SCHEDULE[i//3]) or ticks <= 0:
            raise RuntimeError('bad run order, depth or timer')
        ref = reference[ARMS[arm]]['reference'][str(depth)]
        bits = struct.unpack('<d', struct.pack('<Q', raw))[0]
        bpb = bits/train['eval_bytes']
        if hits != ref['correct'] or not math.isclose(bpb, ref['bpb'], abs_tol=1e-8, rel_tol=0):
            raise ValueError((target, seed, ARMS[arm], depth, bpb, hits, ref))
        rows.append(dict(target=target, seed=seed, arm=ARMS[arm], loops=depth,
                         round=rnd, ticks=ticks, hz=freq, correct=hits, bits_hex=f'{raw:016x}',
                         bpb=bpb, delta_ref=bpb-ref['bpb'], ms=ticks*1000/freq,
                         bytes_per_sec=train['eval_bytes']*freq/ticks))
    return rows


def summary(rows, n):
    result: dict[int, dict[str, Any]] = {}
    for depth in sorted(set(SCHEDULE)):
        by_arm: dict[str, Any] = {}
        result[depth] = by_arm
        for arm in ARMS:
            block = [r for r in rows if r['loops']==depth and r['arm']==arm]
            once = [r for r in block if r['target']=='kvm' and r['round']==SCHEDULE.index(depth)]
            if {r['seed'] for r in once} != set(SEEDS) or len(once) != len(SEEDS):
                raise ValueError('missing seed or duplicate')
            by_arm[arm] = dict(mean_bpb=statistics.mean(r['bpb'] for r in once),
                               top1_pct=100*sum(r['correct'] for r in once)/(n*len(once)),
                               seed_bpb=[r['bpb'] for r in once])
            for target in ('kvm','linux'):
                times = [r['ms'] for r in block if r['target']==target]
                by_arm[arm][target+'_median_ms'] = statistics.median(times)
                by_arm[arm][target+'_range_ms'] = [min(times), max(times)]
        for ref in ARMS[:2]:
            s, base = by_arm[ARMS[2]], by_arm[ref]
            delta = {k:s[k]-base[k] for k in ('mean_bpb','top1_pct')}
            for target in ('kvm', 'linux'):
                k = target+'_median_ms'
                delta[target+'_speed_ratio'] = base[k]/s[k]
            delta['bpb_pct_change'] = 100*delta['mean_bpb']/base['mean_bpb']
            by_arm['spin_vs_'+ref] = delta
    return result


def telemetry():
    return dict(temp=shell('vcgencmd', 'measure_temp'), throttled=shell('vcgencmd', 'get_throttled'),
                clock=shell('vcgencmd', 'measure_clock', 'arm'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--variable',action='store_true')
    variable = parser.parse_args().variable
    root = directory(variable)
    train = json.loads((root/'train.json').read_text())
    rows = []
    info = dict(start=datetime.now(timezone.utc).isoformat(), cpu=CPU,
                device=Path('/proc/device-tree/model').read_bytes().rstrip(b'\0').decode(),
                kernel=platform.release(), machine=platform.machine(), before=telemetry(),
                qemu=shell('qemu-system-aarch64','--version').splitlines()[0],
                assembler=shell('as','--version').splitlines()[0])
    for i, seed in enumerate(SEEDS):
        reference = None
        for target in (('kvm', 'linux') if i % 2 == 0 else ('linux', 'kvm')):
            batch = run(target, seed, variable)
            values = [(r['bits_hex'], r['correct']) for r in batch]
            if reference is not None and reference != values:
                raise ValueError('native vs. EL1 score mismatch')
            reference = values
            rows.extend(batch)
            print('verified', target, seed, len(batch), 'rows', flush=True)
    info.update(after=telemetry(), end=datetime.now(timezone.utc).isoformat())
    summary_data = summary(rows,train['eval_bytes'])
    binaries = [root/f'{a}{s}{ext}' for s in SEEDS for a,ext in (('linux',''),('kernel','.elf'))]
    outputs = dict(info=info, binary_sha256={p.name:sha(p) for p in binaries},
                   training=train, summary=summary_data, rows=rows)
    (root/'results.json').write_text(json.dumps(outputs, indent=2, allow_nan=False)+'\n')
    print(json.dumps(summary_data[3],indent=2), info)


if __name__ == '__main__':
    main()
