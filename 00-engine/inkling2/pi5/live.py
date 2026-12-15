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

FAST_HALF_LIFE = 256
SLOW_HALF_LIFE = 65536
SLOW_WEIGHT = 0.7

class Window:
    def __init__(self):
        self.rows = collections.Counter()
        self.freq = collections.Counter()

    def add(self, line):
        slot, batch, index, *ids = map(int, line.split(b','))
        physical(slot)
        if not (0 <= index < batch and len(set(ids)) == len(ids) == 8
                and min(ids) >= 0 and max(ids) < 128):
            raise ValueError('Invalid route')
        self.rows[slot] += 1
        self.freq.update((slot, i) for i in ids)

    def complete(self):
        return len(self.rows) == 48 and len(set(self.rows.values())) == 1

def load_slots(rows):
    scores = {}
    for s, e, v in rows:
        if not (0 <= s < 48 and 0 <= e < 128 and 0 <= v <= 1):
            raise ValueError('Invalid slot profile')
        scores[s, e] = float(v)
    return scores

def prior_horizons(prev):
    if not prev:
        return {}, {}
    if 'fast' in prev or 'slow' in prev:
        if 'fast' not in prev or 'slow' not in prev:
            raise ValueError('Incomplete two-horizon profile')
        return load_slots(prev['fast']), load_slots(prev['slow'])
    if 'entries' not in prev:
        return {}, {}
    migrated = {}
    for l, e, v in prev['entries']:
        if not (0 <= l < 24 and 0 <= e < 128 and 0 <= v <= 1):
            raise ValueError('Invalid legacy profile')
        visits = (l, l + 18, l + 30) if 6 <= l < 18 else (l,)
        share = float(v) / len(visits)
        for s in visits:
            migrated[s, e] = migrated.get((s, e), 0.0) + share
    return migrated, dict(migrated)

def blend_physical(fast, slow, slow_weight=SLOW_WEIGHT):
    if not 0.0 <= slow_weight <= 1.0:
        raise ValueError('Invalid blend weight')
    fast_weight = 1.0 - slow_weight
    scores = collections.Counter()
    for s, e in set(fast) | set(slow):
        scores[physical(s), e] += (fast_weight * fast.get((s, e), 0.0)
                                   + slow_weight * slow.get((s, e), 0.0))
    return scores

def learn(prev, window, *, fast_half_life=FAST_HALF_LIFE,
          slow_half_life=SLOW_HALF_LIFE, slow_weight=SLOW_WEIGHT):
    if not window.complete():
        raise ValueError('Incomplete router batch')
    if not (0 < fast_half_life <= slow_half_life and 0.0 <= slow_weight <= 1.0):
        raise ValueError('Invalid decay or blend settings')
    n = window.rows[0]
    fast_prev, slow_prev = prior_horizons(prev)
    keep_fast = 0.5 ** (n / fast_half_life) if fast_prev else 0.0
    keep_slow = 0.5 ** (n / slow_half_life) if slow_prev else 0.0
    fast = {k: v * keep_fast for k, v in fast_prev.items()}
    slow = {k: v * keep_slow for k, v in slow_prev.items()}
    scale = 1.0 / (384 * n)
    for key, count in window.freq.items():
        rate = count * scale
        fast[key] = fast.get(key, 0.0) + (1.0 - keep_fast) * rate
        slow[key] = slow.get(key, 0.0) + (1.0 - keep_slow) * rate
    physical_scores = blend_physical(fast, slow, slow_weight)
    return dict(positions=prev.get('positions', 0) + n,
                updates=prev.get('updates', 0) + 1,
                half_lives=[fast_half_life, slow_half_life],
                blend=[round(1.0 - slow_weight, 6), round(slow_weight, 6)],
                fast=[[s, e, v] for (s, e), v in sorted(fast.items()) if v > 1e-12],
                slow=[[s, e, v] for (s, e), v in sorted(slow.items()) if v > 1e-12],
                entries=[[l, e, v] for (l, e), v in sorted(physical_scores.items()) if v > 1e-12])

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
             half_lives=state.get('half_lives',[FAST_HALF_LIFE,SLOW_HALF_LIFE]),
             blend=state.get('blend',[round(1.0-SLOW_WEIGHT,6),SLOW_WEIGHT]),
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
