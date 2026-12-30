"""Phase 11: live conditioned arm and its deterministic counterfactual on Pi 5."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

import numpy as np
import torch
from link import BASE, BIN, HERE, Gated, check, load_tokenizer
from design import cases, grade
from policy import fit, save, decide, NAMES

STORE = Path.home()/'substrate-pi5-v2/models/INTELLECT-4-43L-r2/intellect-4-i4-iq1s-q8.store'
TOK = Path.home()/'substrate-pi5-v2/intellect4/tokenizer/tokenizer.json'
PATCH = BASE/'pi/results/2026-12-29-alphaedit-pi5/patches/dakota_duha.subp'
BIND = 'fc68abb446c6cf3edac2a352f2413b09587bcc1278331ae37d43b45df6ead56a'
EXPECTED = {TOK:'d530214eb867f380ca0f76c1f2064439b4b1bd6e5056cbff1100fb4088b695ac',
            PATCH:'e1e024c629b31a08ca25f11a11c51e0abd986482f6b07afca11f8a3042bd27f7',
            BASE/'build/intellect4-pi5':'122a1c8aa6c6f4afb09dac977a3a2baa0b1f7e710dcbfa14e1a611e74168f41c',
            BIN:'7ea131f54fe3288ed76377e56e1b5f11e8735ff51a6739665d0b3edabd5dcc70'}


def utc():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def put(path, data):
    raw = json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False)+'\n'
    with path.open('x') as f:
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())


def log(*args):
    print(utc(),*args,flush=True)


def manifest():
    for file,digest in EXPECTED.items():
        check(sha(file)==digest,'unexpected '+file.name)
    with STORE.open('rb') as f:
        header = f.read(288)
    check(header[:8]==b'SUBI4ST\0' and header[256:].hex()==BIND and
          PATCH.read_bytes()[48:80].hex()==BIND,'store or binding')
    st = STORE.stat()
    check(st.st_size==67912630272,'bad store length')
    sources = [HERE/s for s in ('PROTOCOL.md','design.py','link.py','gate.S','policy.py','run.py')]
    sources.append(HERE.parent/'10-spinor-loop-pi5/model.py')
    return dict(store_manifest=BIND,store_bytes=st.st_size,store_inode=st.st_ino,mtime=st.st_mtime_ns,
                hashes={f.name:sha(f) for f in [*sources,*EXPECTED]})


def prepare(tokenizer):
    rows = cases()
    for r in rows:
        ids = tokenizer.encode(r['prompt'],add_special_tokens=False).ids
        check(tokenizer.decode(ids)==r['prompt'] and 1<len(ids)<250,'bad tokenization')
        r['ids'] = [0]+ids
        check(0 not in ids,'unexpected second BOS')
    return rows


def engine_proof(eng, routes):
    p = Path('/proc')/str(eng.proc.pid)
    fds = {str(f.resolve()):f.name for f in (p/'fd').iterdir()}
    check((p/'exe').resolve()==BIN and sha(p/'exe')==EXPECTED[BIN],'engine identity')
    check(str(STORE) in fds and str(routes) in fds,'missing store/routes')
    info = (p/'fdinfo'/fds[str(STORE)]).read_text().split('flags:')[1].split()[0]
    check((int(info,8)&os.O_ACCMODE)==os.O_RDONLY,'store not opened read-only')
    return dict(pid=eng.proc.pid,start=utc(),exe=str(BIN),flags=eng.args,store_fd=fds[str(STORE)],
                open_flags=info,routes_fd=fds[str(routes)],initial=eng.initial_stats)


def route_range(file, offset, count):
    with file.open('rb') as f:
        f.seek(offset)
        data = f.read()
    rows = [list(map(int,s.split(b','))) for s in data.splitlines()]
    check(len(rows)==count*43 and all(len(r)==9 and r[0]==i%43 and
          len(set(r[3:]))==6 and all(0<=x<256 for x in r[3:]) for i,r in enumerate(rows)),
          'incomplete expert trace')
    return rows


def logits(eng,path,first):
    a = eng.dump_logits(path)
    check(a.shape==(129280,) and np.isfinite(a).all() and int(a.argmax())==first,'logits vs greedy')
    return sha(path)


def run_pair(eng, root, routes, row, tok, state, index):
    name = row['id']
    ids = row['ids']
    case = root/name
    case.mkdir()
    kv = case/'initial.kv'
    eng.save_kv(kv)
    out = dict(id=name,kv_sha256=sha(kv),arms={})
    first_key = None
    first_route = None
    actions: list[bool] = []
    for turn in (0,1):
        eng.clear_patches()
        check(eng.load_kv(kv)==len(ids)-1,'snapshot position')
        eng.load_patch(PATCH)
        start = eng.stats()
        check(start['patches']==1,'bad patch count')
        offset = routes.stat().st_size
        log(name,'live' if state is not None and not turn else 'paired',turn+1,'of 2')

        def choose(key):
            nonlocal first_key
            if turn:
                check(first_key is not None and key.tobytes()==first_key.tobytes(),'different paired activations')
                action = not actions[0]
            else:
                first_key = key.copy()
                if state is None:
                    action = bool(index%2)
                else:
                    before = time.perf_counter_ns()
                    scores = decide(state,key)
                    out['controller_ns'] = time.perf_counter_ns()-before
                    out['scores'] = scores
                    action = scores['spin']>0.
            actions.append(action)
            return action

        t = time.monotonic()
        first,keys = eng.generate(ids[-1],1,choose)
        dt = time.monotonic()-t
        label = 'on' if actions[turn] else 'off'
        keypath = case/(label+'.key')
        keys[0].tofile(keypath)
        h = logits(eng,case/(label+'.f32'),first[0])
        log(name,label,'decision recorded; generating remaining 5')
        t = time.monotonic()
        rest,_ = eng.generate(first[0],5,lambda key:actions[turn])
        dt += time.monotonic()-t
        end = eng.stats()
        hits = end['patch_hits']-start['patch_hits']
        check(hits==int(actions[turn])*6 and end['pos']==len(ids)+5,'hits or KV length')
        trace = route_range(routes,offset,6)
        if first_route is None:
            first_route = trace[:43]
        check(trace[:43]==first_route,'route mismatch before first decision')
        generated = first+rest
        text = tok.decode(generated)
        opening,phrase = grade(row['noun'],row['verb'],text)
        out['arms'][label] = dict(ids=generated,text=text,opening=opening,phrase=phrase,
            seconds=dt,hits=hits,logits_sha256=h,key_sha256=sha(keypath),route_offset=offset)
        put(case/(label+'.json'),out['arms'][label])
        log(name,label,'hits',hits,'seconds',round(dt,2),'answer',repr(text))
    eng.clear_patches()
    check(eng.stats()['patches']==0 and eng.load_kv(kv)==len(ids)-1,'clear failed')
    offset = routes.stat().st_size
    reply = eng.cmd('GEN 1 '+str(ids[-1]))
    check(reply=='OK '+str(out['arms']['off']['ids'][0]),'rollback token')
    h = logits(eng,case/'clear.f32',out['arms']['off']['ids'][0])
    check(h==out['arms']['off']['logits_sha256'] and route_range(routes,offset,1)==first_route,
          'rollback scores or routes')
    out.update(first_action=actions[0],cleared_sha256=h,cleared_route_offset=offset)
    put(case/'pair.json',out)
    log(name,'verified pair + cleared logits',index+1,'/ 16')
    return out,first_key


def train(root,dev):
    x = np.stack([k for r,k in dev])
    y = np.array([int(r['arms']['on']['opening'] and not r['arms']['off']['opening']) for r,k in dev])
    state = fit(x,y)
    save(state,root/'gates.npz')
    scores = {r['id']:decide(state,k) for r,k in dev}
    put(root/'frozen.json',dict(utc=utc(),sha256=sha(root/'gates.npz'),
        dev_labels=y.tolist(),dev_scores=scores))
    log('FIT SEALED',sha(root/'gates.npz'),'positive labels',int(y.sum()),'of',len(y))
    return state


def run(root):
    os.umask(0o077)
    root.mkdir(parents=True,exist_ok=False)
    check(not any(c.isspace() for c in str(root)) and len(str(root))<180,'use short plain path')
    torch.set_num_threads(1)
    before = manifest()
    tok = load_tokenizer(TOK)
    prompts = prepare(tok)
    plan = dict(time=utc(),hostname=platform.node(),arch=platform.machine(),version=platform.release(),
                numpy=np.__version__,torch=str(torch.__version__),inputs=before,cases=prompts,
                max_new=6,mode='greedy, no tools, no EOS stop',policies=NAMES)
    put(root/'plan.json',plan)
    routes = root/'routes.csv'
    log('PLAN',sha(root/'plan.json'),'inputs',[len(p['ids']) for p in prompts])
    eng = Gated(STORE,routes,2048)
    try:
        proof = engine_proof(eng,routes)
        put(root/'device.json',proof)
        log('PID',eng.proc.pid,'ROUTES',routes)
        dev: list[tuple] = []
        state = None
        prev = None
        for i,row in enumerate(prompts):
            if row['split']=='test' and state is None:
                check(len(dev)==8,'wrong development count')
                state = train(root,dev)
            noun = row['noun']
            prefix_file = root/(noun+'.kv')
            prefix = os.path.commonprefix([r['ids'][:-1] for r in prompts if r['noun']==noun])
            eng.clear_patches()
            if prev!=noun:
                eng.reset()
                log(noun,'fresh prefill',len(prefix),'positions')
                eng.prefill_only(prefix)
                eng.save_kv(prefix_file)
                prev = noun
            check(eng.load_kv(prefix_file)==len(prefix),'prefix restore')
            tail = row['ids'][len(prefix):-1]
            log(row['id'],'suffix prefill',len(tail),'positions')
            eng.prefill_only(tail)
            result,key = run_pair(eng,root,routes,row,tok,state,i)
            if state is None:
                dev.append((result,key))
        last = eng.stats()
    finally:
        eng.close()
    check(eng.proc.returncode==0 and manifest()==before,'engine failure or input drift')
    put(root/'complete.json',dict(end=utc(),exit_code=eng.proc.returncode,stats=last,
        routes_sha256=sha(routes),plan_sha256=sha(root/'plan.json'),gate_sha256=sha(root/'gates.npz')))
    log('COMPLETE',root)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    args = parser.parse_args()
    run(args.output.resolve())
