"""One persistent CPU slot and a private, rolling expert selection profile."""
import collections
import json
import os
from pathlib import Path
import secrets
import select
import signal
import subprocess
import time
from residency import advise, physical, plan, spans
from experiment import available

class Window:
    def __init__(self):
        self.rows = collections.Counter()
        self.freq = collections.Counter()

    def add(self, line):
        slot, batch, index, *ids = map(int, line.split(b','))
        layer = physical(slot)
        if not (0 <= index < batch and len(set(ids)) == len(ids) == 8
                and min(ids) >= 0 and max(ids) < 128):
            raise ValueError('Invalid route')
        self.rows[slot] += 1
        self.freq.update((layer, i) for i in ids)

    def complete(self):
        return len(self.rows) == 48 and len(set(self.rows.values())) == 1

def learn(prev, window):
    if not window.complete():
        raise ValueError('Incomplete router batch')
    n = window.rows[0]
    keep = 0.5 ** (n / 256) if prev else 0
    scores = {(l,e):v*keep for l,e,v in prev.get('entries', [])}
    for key, count in window.freq.items():
        scores[key] = scores.get(key, 0) + (1-keep)*count/(384*n)
    return dict(positions=prev.get('positions',0)+n,
                updates=prev.get('updates',0)+1,
                entries=[[l,e,s] for (l,e),s in sorted(scores.items()) if s>1e-12])

def save(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data))
    tmp.replace(path)

def main():
    os.umask(0o077)
    model = Path('Inkling-2-Mini-IQ2_XXS.gguf').resolve()
    binary = Path('live/inkling-pi5').resolve()
    key = Path('live.key')
    if not key.exists():
        save_key = key.with_suffix('.new')
        save_key.write_text(secrets.token_hex(32))
        save_key.replace(key)
    profile = Path('rolling.json')
    sig = [model.name, model.stat().st_size, model.stat().st_mtime_ns]
    state = json.loads(profile.read_text()) if profile.exists() else {}
    if state and state['file'] != sig:
        raise ValueError('Archive rolling.json before changing model')
    ranges = spans(model)
    if available() < 3072:
        raise RuntimeError('Insufficient available memory')
    def apply():
        hot = plan({(l,e):v for l,e,v in state['entries']},ranges,128*1024**2,os.sysconf('SC_PAGE_SIZE'))
        size = 0
        if available() > 1536:
            try:
                advise(model,hot)
                size = sum(n for pair in hot.values() for _,n in pair)
            except OSError as exc:
                print('Optional prefetch skipped',exc,flush=True)
        save(Path('status.json'),dict(positions=state['positions'],updates=state['updates'],
             planned_experts=len(hot),advised_bytes=size,unix_time=int(time.time())))
    if state:
        apply()
    pipe = Path('routes.fifo')
    if pipe.is_fifo():
        pipe.unlink()
    os.mkfifo(pipe,0o600)
    fd = os.open(pipe,os.O_RDWR|os.O_NONBLOCK)
    env = dict(os.environ, MINI_DEMAND_PAGE='1', SUBSTRATE_ROUTES=str(pipe.resolve()),
               LLAMA_API_KEY=key.read_text().strip())
    cmd = [str(binary),'-m',str(model),'--host','127.0.0.1','--port','18095',
           '--alias','inkling-2-mini','--load-mode','mmap','--no-repack','--no-warmup',
           '--fit','off','-ngl','0','-np','1','-c','65536','-b','64','-ub','32',
           '-t','2','-tb','2','--no-mmproj','--no-webui','--cache-ram','0']
    child = subprocess.Popen(cmd,env=env)
    def stop(*_):
        child.terminate()
    signal.signal(signal.SIGTERM,stop)
    buffer = b''
    win = Window()
    last = time.monotonic()
    pending = False
    try:
        while child.poll() is None:
            ready = select.select([fd],[],[],0.75)[0]
            if ready:
                data = buffer + os.read(fd,65536)
                *lines,buffer = data.split(b'\n')
                for line in lines:
                    win.add(line)
            if win.complete() and not buffer and (not ready or win.rows[0]>=32):
                state = learn(state,win)
                state['file'] = sig
                save(profile,state)
                win = Window()
                pending = True
            if pending and (not ready or time.monotonic()-last>=5):
                apply()
                last = time.monotonic()
                pending = False
        raise SystemExit(child.returncode)
    finally:
        os.close(fd)
        if child.poll() is None:
            child.terminate()
            try: child.wait(10)
            except subprocess.TimeoutExpired: child.kill()
        pipe.unlink(missing_ok=True)

if __name__ == '__main__':
    main()
