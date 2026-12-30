"""Offline audit. Do not score a prefix, a partial run or an unverified refit."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from statistics import median
from typing import Any

import numpy as np
from design import cases, grade

GATES = ('linear','rms','spin')


def require(cond, message):
    if not cond:
        raise ValueError(message)


def read(p):
    return json.loads(p.read_bytes())


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def verify_scores(path, winner):
    require(path.stat().st_size==4*129280,'wrong logit length')
    a = np.fromfile(path,dtype='<f4')
    require(np.isfinite(a).all() and int(np.argmax(a))==winner,'bad first decision')


def choose(r, policy):
    if policy=='oracle':
        # Only an opening-score ceiling; ties default off, never an inference gate.
        return r['arms']['on']['opening'] and not r['arms']['off']['opening']
    if policy in ('on','off'):
        return policy=='on'
    return r['scores'][policy]>0


def metrics(rows, policy):
    out = dict(count=len(rows),opening=0,phrase=0,repairs=0,regressions=0,
               controls_previously_correct=0,controls_preserved_ids=0,control_fires=0,
               controls=0,targets=0,target_fires=0,target_fixes=0,full_groups=0)
    groups: dict[str,list[bool]] = {}
    for r in rows:
        active = choose(r,policy)
        orig = r['arms']['off']
        got = r['arms']['on' if active else 'off']
        ok,was = got['opening'],orig['opening']
        out['opening'] += int(ok)
        out['phrase'] += int(got['phrase'])
        out['repairs'] += int(ok and not was)
        out['regressions'] += int(was and not ok)
        groups.setdefault(r['noun'],[]).append(ok)
        if r['verb']=='duha':
            out['targets'] += 1
            out['target_fires'] += int(active)
            out['target_fixes'] += int(ok and not was)
        else:
            out['controls'] += 1
            out['control_fires'] += int(active)
            out['controls_previously_correct'] += int(was)
            out['controls_preserved_ids'] += int(was and orig['ids']==got['ids'])
    out['full_groups'] = sum(all(group) for group in groups.values())
    return out


def summarize(trials):
    for case,r in zip(cases(),trials,strict=True):
        for key,value in case.items():
            require(r.get(key)==value,f"case mismatch: {case['id']} {key}")
    out: dict[str,Any] = {split:{g:metrics([r for r in trials if r['split']==split],g)
            for g in ('off','on',*GATES,'oracle')} for split in ('dev','test')}
    scores = out['test']
    byid = {r['id']:r for r in trials}
    legacy = [byid['wowapi_'+v] for v in ('duha','bduha','yuha')]
    passes = {}
    for g in GATES:
        row = scores[g]
        book = metrics(legacy,g)
        passes[g] = bool(book['target_fixes']==1 and book['controls_preserved_ids']==2
            and row['target_fixes']>0
            and row['controls_preserved_ids']==row['controls_previously_correct']>0
            and row['control_fires']==0 and row['opening']>max(scores['off']['opening'],scores['on']['opening'])
            and row['phrase']>=scores['off']['phrase'])
    out['passes'] = passes
    out['spin_advantage'] = passes['spin'] and scores['spin']['opening']>max(
        scores['linear']['opening'],scores['rms']['opening'])
    return out


def merge_pair(case, pair):
    for key in case.keys() & pair.keys():
        require(pair[key]==case[key],f"pair conflicts with plan: {case['id']} {key}")
    return {**pair,**case}


def verify(root):
    require((root/'complete.json').is_file(),'incomplete run')
    from run import manifest,prepare,TOK,load_tokenizer
    from policy import fit,decide
    tok = load_tokenizer(TOK)
    plan,done,device,frozen = [read(root/(f+'.json')) for f in ('plan','complete','device','frozen')]
    require(done['exit_code']==0 and done['plan_sha256']==digest(root/'plan.json'),'bad completion')
    require(plan['inputs']==manifest() and plan['cases']==prepare(tok) and plan['max_new']==6,'input drift')
    require(device['initial']['kv_bits']==32 and int(device['open_flags'],8)&os.O_ACCMODE==os.O_RDONLY,
            'wrong KV precision or writable store')
    require(done['gate_sha256']==frozen['sha256']==digest(root/'gates.npz'),'gate changed')
    routes = root/'routes.csv'
    require(done['routes_sha256']==digest(routes),'route drift')
    raw = routes.read_bytes().splitlines(keepends=True)
    pos = [0]
    ids = []
    for i,line in enumerate(raw):
        fields = [int(t) for t in line.split(b',')]
        require(len(fields)==9 and fields[0]==i%43 and len(set(fields[3:]))==6
                and min(fields[3:])>=0 and max(fields[3:])<256,'bad routes')
        pos.append(pos[-1]+len(line))
        ids.append(fields[3:])
    trials,keys = [],[]
    seen = set()
    cursor = 0
    for i,case in enumerate(plan['cases']):
        name = case['id']
        folder = root/name
        pair = read(folder/'pair.json')
        require(pair['id']==name and pair['kv_sha256']==digest(folder/'initial.kv'),'wrong case or KV')
        common = os.path.commonprefix([r['ids'][:-1] for r in plan['cases'] if r['noun']==case['noun']])
        cursor += (len(case['ids'])-1-(len(common) if case['noun'] in seen else 0))*43
        seen.add(case['noun'])
        first = cursor
        order = ('on','off') if pair['first_action'] else ('off','on')
        for arm in order:
            rec = pair['arms'][arm]
            require(rec==read(folder/(arm+'.json')) and rec['route_offset']==pos[cursor],'bad arm/route order')
            require(len(rec['ids'])==6 and all(0<=x<129280 for x in rec['ids']) and
                    rec['hits']==(6 if arm=='on' else 0),'bad budget/patch count')
            text = tok.decode(rec['ids'])
            require(text==rec['text'] and grade(case['noun'],case['verb'],text)==(rec['opening'],rec['phrase']),
                    'grade or decoded text mismatch')
            f = folder/(arm+'.f32')
            verify_scores(f,rec['ids'][0])
            require(digest(f)==rec['logits_sha256'] and digest(folder/(arm+'.key'))==rec['key_sha256'],
                    'arm digest mismatch')
            require(ids[first:first+43]==ids[cursor:cursor+43],'different first routes')
            cursor += 6*43
        require(pair['cleared_route_offset']==pos[cursor] and ids[cursor:cursor+43]==ids[first:first+43],
                'clear route mismatch')
        cursor += 43
        require((folder/'off.key').read_bytes()==(folder/'on.key').read_bytes(),'key mismatch')
        require((folder/'off.f32').read_bytes()==(folder/'clear.f32').read_bytes()
                and digest(folder/'clear.f32')==pair['cleared_sha256'],'clear mismatch')
        key = np.fromfile(folder/'off.key',dtype='<f4')
        require(key.size==2048 and np.isfinite(key).all() and np.any(key),'invalid key')
        keys.append(key)
        if i<8:
            require(pair['first_action']==bool(i%2) and 'scores' not in pair,'bad dev ordering')
            pair['scores'] = frozen['dev_scores'][name]
        else:
            require(pair['first_action']==(pair['scores']['spin']>0) and pair['controller_ns']>0,'not live spin')
        trials.append(merge_pair(case,pair))
    require(cursor==len(raw),'extra routes')
    y = np.array([int(choose(r,'oracle')) for r in trials[:8]])
    require(y.tolist()==frozen['dev_labels'],'wrong fit labels')
    state = fit(np.stack(keys[:8]),y)
    c,p,nets = state
    expected = {'center':c.numpy(),'projection':p.numpy(),**{n+'_'+k:v.numpy()
        for n,net in nets.items() for k,v in net.state_dict().items()}}
    with np.load(root/'gates.npz',allow_pickle=False) as saved:
        require(set(saved.files)==set(expected) and all(np.array_equal(saved[k],v) for k,v in expected.items()),
                'development-only refit mismatch')
    for k,r in zip(keys,trials,strict=True):
        require(decide(state,k)==r['scores'],'controller mismatch')
    out = summarize(trials)
    out.update(plan_sha256=done['plan_sha256'],gate_sha256=frozen['sha256'],route_rows=len(raw),
               started=device['start'],sealed=frozen['utc'],ended=done['end'],
               median_live_all_gates_ms=median(r['controller_ns'] for r in trials[8:])/1e6,
               median_arm_seconds=median(a['seconds'] for r in trials for a in r['arms'].values()),
               verified_pairs=len(trials),cleared_f32_per_pair=129280)
    out['cases'] = [dict(id=r['id'],split=r['split'],off=r['arms']['off']['text'],on=r['arms']['on']['text'],
                    apply={g:choose(r,g) for g in GATES}) for r in trials]
    return out


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    args = parser.parse_args()
    result = verify(args.root)
    print(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False))
