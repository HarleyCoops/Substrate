"""Gate 1 baseline: run the pinned reference llama.cpp on one GGUF and measure it.

Fixed prompt, greedy sampling, mmap without full-file prefetch. Writes one JSON
file. Standard library only. No root required.
"""
import argparse
import ctypes
import json
import os
import platform
from pathlib import Path
import secrets
import signal
import socket
import subprocess
import tempfile
import threading
import time
import urllib.request

PROMPT = 'The capital of Canada is'
SECTOR = 512    # /proc/diskstats counts 512-byte sectors on every device


def meminfo(text=None):
    """Return /proc/meminfo as {name: kB}."""
    text = Path('/proc/meminfo').read_text() if text is None else text
    return {row.split(':')[0]: int(row.split()[1]) for row in text.splitlines() if ':' in row}


def parse_stat(text):
    """Return minor faults, major faults and CPU ticks from /proc/<pid>/stat."""
    f = text[text.rindex(')')+2:].split()
    return dict(minflt=int(f[7]), majflt=int(f[9]), utime=int(f[11]), stime=int(f[12]))


def parse_status(text):
    """Return the kB fields of /proc/<pid>/status that this script uses."""
    want = ('VmRSS', 'VmHWM', 'VmSwap')
    rows = (row.split() for row in text.splitlines())
    return {r[0][:-1]: int(r[1]) for r in rows if r and r[0][:-1] in want}


def parse_diskstats(text, name):
    """Return bytes read and read requests of one block device."""
    for row in text.splitlines():
        f = row.split()
        if len(f) > 5 and f[2] == name:
            return dict(reads=int(f[3]), bytes_read=int(f[5])*SECTOR)
    raise KeyError(name)


def parse_vmstat(text):
    rows = dict(row.split() for row in text.splitlines())
    return {k: int(rows.get(k, 0)) for k in ('pswpin', 'pswpout', 'pgmajfault', 'pgpgin')}


def storage(path):
    """Find the disk that holds a file, its transport and its link speed."""
    st = os.stat(path)
    node = Path(f'/sys/dev/block/{os.major(st.st_dev)}:{os.minor(st.st_dev)}')
    info = dict(disk=None, sysfs=None, transport=None, link=None)
    if not node.exists():
        return info
    real = node.resolve()
    disk = real.parent if (real/'partition').exists() else real
    info.update(disk=disk.name, sysfs=str(disk))
    info['transport'] = 'nvme' if '/nvme/' in str(disk) else ('usb' if '/usb' in str(disk) else 'other')
    for parent in disk.parents:
        if (parent/'current_link_speed').exists():
            read = lambda n: (parent/n).read_text().strip() if (parent/n).exists() else None
            info['link'] = dict(kind='pcie', device=parent.name,
                current_link_speed=read('current_link_speed'), current_link_width=read('current_link_width'),
                max_link_speed=read('max_link_speed'), max_link_width=read('max_link_width'))
            break
        if (parent/'speed').exists() and (parent/'idVendor').exists():
            info['link'] = dict(kind='usb', device=parent.name,
                speed_mbps=(parent/'speed').read_text().strip())
            break
    return info


def io_uring_probe():
    """Report if this kernel lets a normal process make an io_uring. Gate 3 needs this."""
    out = dict(sysctl=None, setup=None)
    knob = Path('/proc/sys/kernel/io_uring_disabled')
    if knob.exists():
        out['sysctl'] = int(knob.read_text())
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        params = ctypes.create_string_buffer(120)
        fd = libc.syscall(425, 1, params)    # io_uring_setup(entries=1, &params)
        if fd >= 0:
            os.close(fd)
            out['setup'] = 'ok'
        else:
            out['setup'] = 'errno ' + os.strerror(ctypes.get_errno())
    except OSError as error:
        out['setup'] = 'not tested: ' + str(error)
    return out


def host():
    cpu = [r.split(':', 1)[1].strip() for r in Path('/proc/cpuinfo').read_text().splitlines()
           if r.lower().startswith(('model name', 'cpu part', 'model\t'))]
    temp = Path('/sys/class/thermal/thermal_zone0/temp')
    return dict(node=platform.node(), machine=platform.machine(), kernel=platform.release(),
        page_size=os.sysconf('SC_PAGE_SIZE'), cpus=os.cpu_count(), cpu=sorted(set(cpu)),
        mem_total_kb=meminfo()['MemTotal'],
        temperature_c=int(temp.read_text())/1000 if temp.exists() else None,
        io_uring=io_uring_probe())


def shards(model):
    """Return every file of a split GGUF (name-00001-of-0000N.gguf), or the one file."""
    stem = model.name
    if '-of-' in stem and stem.endswith('.gguf'):
        head = stem[:stem.rindex('-of-')]
        head = head[:head.rindex('-')]
        tail = stem[stem.rindex('-of-'):]
        return sorted(model.parent.glob(f'{head}-*{tail}'))
    return [model]


class Probe:
    """Read the counters of the server process and of the model disk."""
    def __init__(self, pid, disk):
        self.pid, self.disk, self.t0 = pid, disk, time.monotonic()
        self.peak = dict(VmRSS=0, VmHWM=0, VmSwap=0)

    def read(self):
        root = Path(f'/proc/{self.pid}')
        snap = dict(t=round(time.monotonic()-self.t0, 3))
        snap.update(parse_stat((root/'stat').read_text()))
        status = parse_status((root/'status').read_text())
        snap.update(status)
        for key in self.peak:
            self.peak[key] = max(self.peak[key], status.get(key, 0))
        if self.disk:
            snap.update(parse_diskstats(Path('/proc/diskstats').read_text(), self.disk))
        mem = meminfo()
        snap.update(swap_used_kb=mem['SwapTotal']-mem['SwapFree'], mem_available_kb=mem['MemAvailable'])
        snap.update(parse_vmstat(Path('/proc/vmstat').read_text()))
        return snap


def delta(a, b):
    keys = ('t', 'majflt', 'minflt', 'bytes_read', 'reads', 'pswpin', 'pswpout', 'utime', 'stime')
    return {k: round(b[k]-a[k], 3) for k in keys if k in a and k in b}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True, help='GGUF file (first shard of a split model)')
    parser.add_argument('--server', type=Path, required=True, help='llama-server-i4 from build.sh')
    parser.add_argument('--output', type=Path, default=Path('baseline-result.json'))
    parser.add_argument('--threads', type=int, default=4, choices=[1, 2, 3, 4])
    parser.add_argument('--n-predict', type=int, default=8)
    parser.add_argument('--ctx', type=int, default=2048)
    parser.add_argument('--timeout', type=int, default=6*3600, help='limit in seconds for load and for generation')
    parser.add_argument('--disk', help='block device name in /proc/diskstats, if the script cannot find it')
    parser.add_argument('--allow-any-arch', action='store_true', help='test only: run on a host that is not aarch64')
    args = parser.parse_args()
    os.umask(0o077)
    if platform.machine() != 'aarch64' and not args.allow_any_arch:
        raise RuntimeError('Requires Linux aarch64')
    model, server = args.model.resolve(), args.server.resolve()
    files = shards(model)
    out = Path(tempfile.mkdtemp(prefix='session-', dir=Path.cwd())).resolve()
    print('Session', out, flush=True)

    store = storage(model)
    disk = args.disk or store['disk']
    result = dict(schema='substrate-i4-baseline-1', status='started', prompt=PROMPT,
        sampling=dict(temperature=0, seed=17, n_predict=args.n_predict),
        host=host(), storage=store, threads=args.threads,
        model=dict(files=[f.name for f in files], bytes=sum(f.stat().st_size for f in files)))
    result['model']['larger_than_ram'] = result['model']['bytes'] > result['host']['mem_total_kb']*1024
    build = server.parent/'oracle-build.json'
    result['oracle'] = json.loads(build.read_text()) if build.exists() else None

    def save():
        args.output.write_text(json.dumps(result, indent=2)+'\n')

    env = dict(os.environ, I4_DEMAND_PAGE='1')
    env.pop('I4_ROUTES', None)
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
    token = secrets.token_hex(24)
    env['LLAMA_API_KEY'] = token
    command = [str(server), '-m', str(model), '--host', '127.0.0.1', '--port', str(port),
        '--load-mode', 'mmap', '--no-repack', '--no-warmup', '--fit', 'off',
        '-ngl', '0', '-np', '1', '-c', str(args.ctx), '-b', '64', '-ub', '32',
        '--no-mmproj', '--no-webui', '-t', str(args.threads), '-tb', str(args.threads)]
    result['server_command'] = command[:1] + ['-m', model.name] + command[3:]
    result['environment'] = dict(I4_DEMAND_PAGE='1')
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def request(endpoint, body=None, timeout=5):
        req = urllib.request.Request(f'http://127.0.0.1:{port}/'+endpoint,
            data=json.dumps(body).encode() if body is not None else None,
            headers={'Authorization': 'Bearer '+token, 'Content-Type': 'application/json'})
        return opener.open(req, timeout=timeout)

    log = out/'server.log'
    print('available MiB', meminfo()['MemAvailable']//1024, 'log', log, flush=True)
    with log.open('w') as f, subprocess.Popen(command, stdout=f, stderr=f, env=env) as proc:
        probe = Probe(proc.pid, disk)
        stop = threading.Event()
        phase = ['load']

        def watch():
            while not stop.wait(30):
                try:
                    s = probe.read()
                except OSError:
                    return
                print(f"  {phase[0]:10s} {s['t']:8.0f} s  major faults {s['majflt']:9d}  "
                      f"read {s.get('bytes_read', 0)/1e9:8.2f} GB  RSS {s.get('VmRSS', 0)//1024:6d} MiB", flush=True)

        threading.Thread(target=watch, daemon=True).start()
        try:
            start = probe.read()
            deadline = time.monotonic()+args.timeout
            while True:
                if proc.poll() is not None:
                    raise RuntimeError('Model server exited. See '+str(log))
                try:
                    with request('health') as res:
                        if json.load(res)['status'] == 'ok':
                            break
                except OSError:
                    pass
                if time.monotonic() > deadline:
                    raise TimeoutError('Model startup')
                time.sleep(1)
            loaded = probe.read()
            result['load'] = delta(start, loaded)
            save()

            with request('tokenize', dict(content=PROMPT, add_special=True), 60) as res:
                prompt_ids = json.load(res)['tokens']
            result['prompt_token_ids'] = prompt_ids
            print('prompt tokens', prompt_ids, flush=True)

            phase[0] = 'prompt'
            body = dict(prompt=prompt_ids, n_predict=args.n_predict, temperature=0, seed=17,
                        cache_prompt=False, stream=True, return_tokens=True)
            tokens, marks, text, final = [], [], '', None
            begin = probe.read()
            with request('completion', body, args.timeout) as res:
                for raw in res:
                    line = raw.decode().strip()
                    if not line.startswith('data:'):
                        continue
                    chunk = json.loads(line[5:])
                    if chunk.get('tokens'):
                        snap = probe.read()
                        phase[0] = 'generation'
                        for tid in chunk['tokens']:
                            tokens.append(tid)
                            marks.append(snap)
                        print('  token', len(tokens), chunk['tokens'], repr(chunk.get('content', '')), flush=True)
                    text += chunk.get('content', '')
                    if chunk.get('stop'):
                        final = chunk
            end = probe.read()
            if not tokens or final is None:
                raise RuntimeError('Incomplete generation')
            timings = final.get('timings', {})
            result.update(generated_token_ids=tokens, generated_text=text, server_timings=timings)
            # The first generated token arrives after the prompt pass, so the
            # prompt phase ends at the first mark.
            result['prompt_phase'] = delta(begin, marks[0])
            result['generation_phase'] = delta(marks[0], end)
            steps = [delta(a, b) for a, b in zip(marks, marks[1:])]
            result['per_generated_token'] = [dict(token_id=t, **d) for t, d in zip(tokens[1:], steps)]
            n_prompt = timings.get('prompt_n') or len(prompt_ids)
            n_gen = timings.get('predicted_n') or len(tokens)
            result['seconds_per_token'] = dict(
                prompt=round(timings['prompt_ms']/1000/n_prompt, 4) if timings.get('prompt_ms') else None,
                generation=round(timings['predicted_ms']/1000/n_gen, 4) if timings.get('predicted_ms') else None,
                prompt_wall=round(result['prompt_phase']['t']/len(prompt_ids), 4),
                generation_wall=round(result['generation_phase']['t']/max(1, len(tokens)-1), 4)
                    if len(tokens) > 1 else None,
                note='prompt_wall includes the first generated token')
            result['totals'] = delta(start, end)
            result['peak_rss_kb'] = max(probe.peak['VmHWM'], probe.peak['VmRSS'])
            result['swap'] = dict(process_peak_kb=probe.peak['VmSwap'],
                system_used_before_kb=start['swap_used_kb'], system_used_after_kb=end['swap_used_kb'],
                pswpin=end['pswpin']-start['pswpin'], pswpout=end['pswpout']-start['pswpout'])
            result['nvme_bytes_read'] = result['totals'].get('bytes_read')
            result['major_page_faults'] = result['totals']['majflt']
            result['pcie_link'] = store['link']
            result['status'] = 'complete'
        except KeyboardInterrupt:
            result.update(status='aborted', error='stopped by the operator')
        except Exception as error:
            result.update(status='failed', error=f'{type(error).__name__}: {error}')
        finally:
            stop.set()
            if proc.poll() is None:
                proc.send_signal(signal.SIGTERM)
                try:
                    proc.wait(15)
                except subprocess.TimeoutExpired:
                    proc.kill()
            if result['status'] != 'complete' and log.exists():
                result['server_log_tail'] = log.read_text(errors='replace').splitlines()[-30:]
            result['host']['temperature_end_c'] = host()['temperature_c']
            save()
    print('Result', args.output.resolve(), flush=True)
    if result['status'] != 'complete':
        raise SystemExit('FAIL baseline: '+result['error'])
    print('PASS baseline measured')


if __name__ == '__main__':
    main()
