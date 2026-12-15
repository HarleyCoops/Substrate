"""Local CPU-only Linux smoke test and optional routing experiment. No root required."""
import argparse
import json
import os
import platform
from pathlib import Path
import secrets
import socket
import subprocess
import tempfile
import time
import urllib.request
from residency import advise, counts, plan, spans

def available():
    for row in Path('/proc/meminfo').read_text().splitlines():
        if row.startswith('MemAvailable:'):
            return int(row.split()[1])//1024
    raise RuntimeError('Missing MemAvailable')

def run(args, out, label, prompt, routes=False, warm=None):
    env=dict(os.environ, MINI_DEMAND_PAGE='1')
    env.pop('SUBSTRATE_ROUTES',None)
    path=out/(label+'.csv')
    if routes:
        env['SUBSTRATE_ROUTES']=str(path)
    with socket.socket() as sock:
        sock.bind(('127.0.0.1',0))
        port=sock.getsockname()[1]
    token=secrets.token_hex(24)
    env['LLAMA_API_KEY']=token
    command=[str(args.server.resolve()),'-m',str(args.model.resolve()),'--host','127.0.0.1',
        '--port',str(port),'--load-mode','mmap','--no-repack','--no-warmup','--fit','off',
        '-ngl','0','-np','1','-c','2048','-b','64','-ub','32','--no-mmproj','--no-webui',
        '-t',str(args.threads),'-tb',str(args.threads)]
    def call(endpoint, body=None):
        req=urllib.request.Request(f'http://127.0.0.1:{port}/'+endpoint,
            data=json.dumps(body).encode() if body is not None else None,
            headers={'Authorization':'Bearer '+token,'Content-Type':'application/json'})
        with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(
                req,timeout=900 if body else 3) as res:
            return json.load(res)
    log=out/(label+'.log')
    print(label,'available MiB',available(),'log',log,flush=True)
    with log.open('w') as f, subprocess.Popen(command,stdout=f,stderr=f,env=env) as proc:
        try:
            for i in range(300):
                if proc.poll() is not None:
                    raise RuntimeError('Model server exited. See '+str(log))
                try:
                    if call('health')['status']=='ok': break
                except OSError: pass
                time.sleep(1)
            else: raise TimeoutError('Model startup')
            if warm:
                if available() < args.mib+1024: raise RuntimeError('Insufficient RAM for optional prefetch')
                advise(args.model,warm)
            r=call('completion',dict(prompt=prompt,n_predict=4,temperature=0,seed=17,
                                        cache_prompt=False,stream=False,return_tokens=True))
            if not r.get('tokens') or not r.get('content','').strip() or r.get('truncated'):
                raise RuntimeError('Incomplete generation')
            print(label,repr(r['content']),r['tokens'],flush=True)
            return r['tokens']
        finally:
            if proc.poll() is None:
                proc.terminate()
                try: proc.wait(10)
                except subprocess.TimeoutExpired: proc.kill()

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--model',type=Path,required=True)
    parser.add_argument('--server',type=Path,required=True)
    parser.add_argument('--threads',type=int,default=2,choices=[1,2,3,4])
    parser.add_argument('--mib',type=int,default=128,choices=range(0,513),metavar='0..512')
    parser.add_argument('--prior',type=Path,help='Earlier local profile.json for this GGUF')
    parser.add_argument('--learn',action='store_true')
    parser.add_argument('--training-file',type=Path,help='Local plain text prompt under 2048 tokens')
    args=parser.parse_args()
    os.umask(0o077)
    if platform.machine()!='aarch64': raise RuntimeError('Requires Linux aarch64')
    if available()<2048: raise RuntimeError('Less than 2 GiB available before startup')
    out=Path(tempfile.mkdtemp(prefix='session-',dir=Path.cwd())).resolve()
    print('Session',out,flush=True)
    prompt='The capital of Canada is'
    reference=run(args,out,'baseline',prompt)
    summary={'baseline':reference,'host':platform.node(),'model':args.model.name}
    report=out/'result.json'
    report.write_text(json.dumps(summary,indent=2))
    if not args.learn: return
    train=args.training_file.read_text() if args.training_file else 'The capital of France is'
    run(args,out,'train',train,True)
    freq,n=counts(out/'train.csv')
    ranges=spans(args.model)
    from residency import update
    fingerprint=[args.model.name,args.model.stat().st_size,args.model.stat().st_mtime_ns]
    prior=json.loads(args.prior.read_text()) if args.prior else None
    if prior and prior['file']!=fingerprint: raise ValueError('Profile belongs to a different file')
    scores=update(freq,prior['entries'] if prior else [])
    (out/'profile.json').write_text(json.dumps(dict(file=fingerprint,
        entries=[[l,e,v] for (l,e),v in sorted(scores.items())])))
    selected=plan(scores,ranges,args.mib*1024**2,os.sysconf('SC_PAGE_SIZE'))
    print('Training positions',n,'planned experts',len(selected),flush=True)
    (out/'plan.json').write_text(json.dumps([{'layer':l,'expert':e,'uses':freq[l,e],'regions':v}
        for (l,e),v in selected.items()],indent=2))
    observed=run(args,out,'observed',prompt,True)
    warmed=run(args,out,'prefetched',prompt,True,selected)
    actual,_=counts(out/'observed.csv')
    counts(out/'prefetched.csv')
    summary.update(observed=observed,prefetched=warmed,
        budget_mib=args.mib,advised_bytes=sum(n for regions in selected.values() for _,n in regions),
        planned_experts=len(selected),selection_coverage=sum(actual[k] for k in selected)/sum(actual.values()),
        same_routes=(out/'observed.csv').read_bytes()==(out/'prefetched.csv').read_bytes(),
        same_tokens=reference==observed==warmed)
    report.write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2))
    if not summary['same_tokens'] or not summary['same_routes']:
        raise RuntimeError('Trace or placement changed the result')
    print('PASS token and observed route agreement')
if __name__=='__main__':
    main()
