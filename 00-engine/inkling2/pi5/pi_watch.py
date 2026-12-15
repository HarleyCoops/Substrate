"""Phase summaries from the Pi's existing rolling counters, without restarting it."""
import json
import os
import queue
import threading
import time
from pathlib import Path

class Reader:
    def __init__(self,proc):
        self.proc=proc
        self.replies=queue.Queue()
        self.enabled=True
        def loop():
            for line in proc.stdout: self.replies.put(line)
        threading.Thread(target=loop,daemon=True).start()

    def __call__(self):
        if not self.enabled: return None
        try:
            self.proc.stdin.write('sample\n')
            self.proc.stdin.flush()
            return json.loads(self.replies.get(timeout=5))
        except (OSError,ValueError,queue.Empty):
            self.enabled=False
            print('Pi profile sampling unavailable. Chat still works.')
            return None

def delta(old,new):
    if not old or not new or old['file']!=new['file']: return {}
    n=new['positions']-old['positions']
    if n<=0: return {}
    before={(l,e):v for l,e,v in old['entries']}
    keep=0.5**(n/256)
    weights=sorted(((v-before.get((l,e),0)*keep,l,e) for l,e,v in new['entries']),reverse=True)
    return dict(positions=n,updates=new['updates']-old['updates'],
                top_layer_experts=[[l,e] for w,l,e in weights[:5] if w>1e-10])

class Watch:
    def __init__(self,sample,folder):
        self.sample=sample
        self.path=Path(folder)/'phases.jsonl'
        self.previous=None
        self.started=time.monotonic()

    def mark(self,phase,tool=None):
        now=time.monotonic()
        if self.sample and phase!='start': time.sleep(0.9)
        current=self.sample() if self.sample else None
        row=dict(time=int(time.time()),phase=phase,seconds=round(now-self.started,2))
        if tool: row['tool']=tool
        if phase!='start': row.update(delta(self.previous,current))
        self.previous=current
        self.started=time.monotonic()
        if phase!='start':
            print('[phase]',json.dumps(row),flush=True)
            try:
                with self.path.open('a',encoding='utf8') as f: print(json.dumps(row),file=f)
            except OSError: print('Cannot write phase log')
