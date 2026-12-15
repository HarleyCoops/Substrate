import json
import time
from pathlib import Path
from urllib.request import Request, build_opener, ProxyHandler

def call(path,body=None):
    token=Path("live.key").read_text().strip()
    req=Request("http://127.0.0.1:18095/"+path,
        data=json.dumps(body).encode() if body else None,
        headers={"Authorization":"Bearer "+token,"Content-Type":"application/json"})
    with build_opener(ProxyHandler({})).open(req,timeout=900 if body else 4) as f:
        return json.load(f)

def positions():
    p=Path("status.json")
    return json.loads(p.read_text())["positions"] if p.exists() else 0

for i in range(180):
    try:
        if call('health')['status']=='ok': break
    except OSError: pass
    time.sleep(1)
else: raise RuntimeError("Server health check failed")
ctx=call('props')['default_generation_settings']['n_ctx']
print("Live context",ctx,flush=True)
if ctx<64000: raise RuntimeError('Insufficient context for Hermes')
before=positions()
r=call('completion',dict(prompt='The capital of Canada is',n_predict=4,temperature=0,
                         cache_prompt=False,return_tokens=True,stream=False,seed=17))
print(r['content'],r['tokens'],flush=True)
if r['tokens']!=[220,37429,13,149917]: raise RuntimeError('Baseline token mismatch')
for _ in range(30):
    if positions()>before: break
    time.sleep(1)
else: raise RuntimeError('No profile update')
print('PASS live tokens and rolling profile',Path('status.json').read_text())
