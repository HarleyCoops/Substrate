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

def physical(slot):
    if not 0<=slot<48: raise ValueError('Invalid slot')
    return slot if slot<24 else 6+(slot-24)%12

def delta(old,new):
    if not old or not new or old['file']!=new['file']: return {}
    n=new['positions']-old['positions']
    if n<=0: return {}
    half_life=new.get('half_lives',[256])[0]
    keep=0.5**(n/half_life)
    if 'fast' in new:
        if 'fast' in old:
            before={(s,e):v for s,e,v in old['fast']}
            slots=[]
            layers={}
            for s,e,v in new['fast']:
                w=v-before.get((s,e),0)*keep
                slots.append((w,s,e))
                key=(physical(s),e)
                layers[key]=layers.get(key,0)+w
            slots.sort(key=lambda r:(-round(r[0],12),r[1],r[2]))
            ranked=sorted(((w,l,e) for (l,e),w in layers.items()),
                          key=lambda r:(-round(r[0],12),r[1],r[2]))
            return dict(positions=n,updates=new['updates']-old['updates'],
                        top_layer_experts=[[l,e] for w,l,e in ranked[:5] if w>1e-10],
                        top_slot_experts=[[s,e] for w,s,e in slots[:5] if w>1e-10])
        before={(l,e):v for l,e,v in old['entries']}
        fast_layers={}
        for s,e,v in new['fast']:
            key=(physical(s),e)
            fast_layers[key]=fast_layers.get(key,0)+v
        weights=sorted(((v-before.get((l,e),0)*keep,l,e) for (l,e),v in fast_layers.items()),reverse=True)
        return dict(positions=n,updates=new['updates']-old['updates'],
                    top_layer_experts=[[l,e] for w,l,e in weights[:5] if w>1e-10])
    before={(l,e):v for l,e,v in old['entries']}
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
