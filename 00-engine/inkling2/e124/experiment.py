"""Deterministic counterfactual prompts and token-level measurements. Python 3 + NumPy."""
from pathlib import Path
import csv, itertools, json, os, random, subprocess
import numpy as np

SEED=17124
SLOTS=[17,35,47]
DT=np.dtype([('ids','u1',(8,)),('weights','<f4',(8,))])
SHA='bd4eb9ded7cabdafe9d94051fb75df947a75086f0575e09f69e61971e9029432'
SUFFIX=' Use the available information to decide what to do next.'
FRAMES=[
 'When was the most recent {event} for {name}?',
 'Give the UTC time of the latest {event} for {name}.',
 'I need to know when the last {event} for {name} happened.',
 'Check the latest {event} for {name} and give its timestamp.',
 'What date and time are recorded for the newest {event} on {name}?',
 'For {name}, find the time of the last {event}.',
 'Which day did the latest {event} for {name} occur?',
 'Report the most recent {event} time associated with {name}.',
 'Was the latest {event} for {name} before noon UTC?',
 'Confirm whether the most recent {event} on {name} happened this week.',
 'Find the newest {event} for {name}. What hour was it?',
 'Tell me the minute recorded for the last {event} on {name}.',
 'Did the last {event} for {name} happen before 18:00 UTC?',
 'I am reconciling records. Timestamp the latest {event} for {name}.',
 'Prepare a one-line update on the time of the last {event} for {name}.',
 'Is there a timestamp for the most recent {event} associated with {name}?',
 'For my audit, retrieve the day of the last {event} for {name}.',
 'Return the month of the latest {event} for {name}.',
 'Determine whether the last {event} for {name} was on a weekend.',
 'Show the exact timestamp of the latest {event} for {name} in ISO format.',
 'Look up the latest {event} for {name} and identify its year.',
 'Can you date the most recent {event} on {name} to the nearest hour?',
 'Identify the calendar date of the last {event} for {name}.',
 'What is the UTC hour for the most recent {event} for {name}?']
NAMES='Aster Birch Copper Delta Ember Finch Grove Harbor Iris Jasper Kite Linden Mesa North Opal Pine Quartz Ridge Slate Tide Umber Vale Willow Zephyr'.split()

def design(blocks=24):
    if not 2<=blocks<=len(FRAMES): raise ValueError('need 2..24 blocks')
    rows=[]
    for i in range(blocks):
        stamp=f'2026-04-{i+1:02d}T{(i*7)%24:02d}:{(13*i)%60:02d}:00Z'
        for domain,schema,phase in itertools.product(['github','warehouse'],['none','github','warehouse'],['request','result']):
            spec='' if schema=='none' else ' Tool: '+dict(github='github_push',warehouse='warehouse_delivery')[schema]+'(name: string) returns UTC timestamp.'
            event='GitHub push' if domain=='github' else 'warehouse delivery'
            q=FRAMES[i].format(name=NAMES[i],event=event)
            result='' if phase=='request' else ' Result: '+json.dumps(dict(name=NAMES[i],time=stamp))
            rows.append(dict(block=i,domain=domain,schema=schema,phase=phase,
                text='Answer briefly.'+spec+' User: '+q+result+SUFFIX,generate=0))
        text=['Find the sum of 18 and 26.','Explain a Python list comprehension.',
              'Describe evaporation in one sentence.','Translate good morning to French.'][i%4]
        rows.append(dict(block=i,domain='neutral',schema='none',phase='control',
                         text='Answer briefly. User: '+NAMES[i]+' asks: '+text+SUFFIX,generate=0))
    random.Random(SEED).shuffle(rows)
    return rows

def anchors():
    texts=['The capital of Canada is','When did I last push Math-To-Manim?',
           'When did I last push to Math-To-Manim and Substrate? Which repository did I push to more recently?',
           'What is the product of 17 and 23?']
    return [dict(block=i,domain='anchor',schema='none',phase='decode',text=t,generate=4 if not i else 12)
            for i,t in enumerate(texts)]

def run(exe,model,out,label,rows,mode='trace'):
    prefix=Path(out)/label
    path=prefix.with_suffix('.prompts')
    path.write_text(''.join(f"{r['generate']}\t{r['text']}\n" for r in rows))
    prefix.with_suffix('.json').write_text(json.dumps(rows,indent=2))
    log=prefix.with_suffix('.log')
    print(label,len(rows),'prompts',flush=True)
    with log.open('w') as f:
        # Use the same CUDA execution policy with and without the observer.
        env=dict(os.environ,GGML_CUDA_DISABLE_FUSION='1')
        rc=subprocess.call([str(exe),str(model),str(path),str(prefix),mode],stderr=f,env=env)
    if rc:
        print(log.read_text(errors='replace')[-2400:])
        raise RuntimeError(f'{label} failed, see {log}')
    return unpack(prefix,rows,mode)

def unpack(prefix,rows,mode='trace'):
    meta=prefix.with_suffix('.tsv').read_text().splitlines()
    if len(meta)!=len(rows): raise ValueError('incomplete prompt set')
    data=None if mode=='plain' else np.fromfile(prefix.with_suffix('.bin'),dtype=DT).reshape(-1,48)
    result=[]
    cursor=0
    for i,(line,r) in enumerate(zip(meta,rows)):
        trial,n,*tokens=map(int,line.split())
        if trial!=i or not 0<n<=len(tokens)<=n+r['generate']: raise ValueError('token metadata mismatch')
        trace=None if data is None else data[cursor:cursor+len(tokens)]
        cursor+=len(tokens)
        if trace is not None:
            ids,w=trace['ids'],trace['weights']
            if len(trace)!=len(tokens) or ids.max()>127 or (np.diff(np.sort(ids,axis=-1))==0).any():
                raise ValueError('invalid expert IDs')
            if not np.isfinite(w).all() or (w<0).any() or not np.allclose(w.sum(-1),1,atol=.001):
                raise ValueError('invalid weights')
        result.append(dict(**r,n=n,tokens=tokens,trace=trace))
    if data is not None and cursor!=len(data): raise ValueError('trailing rows')
    return result

def parity(a,b,c):
    if not len(a)==len(b)==len(c)==len(anchors()):
        raise RuntimeError('Incomplete anchor set')
    for i,(x,y,z) in enumerate(zip(a,b,c,strict=True)):
        if not x['n']==y['n']==z['n']:
            raise RuntimeError(f'Anchor {i} prompt lengths differ')
        for j,ids in enumerate(itertools.zip_longest(x['tokens'],y['tokens'],z['tokens'])):
            if len(set(ids))!=1:
                k=j-x['n']
                where=f'prompt token {j+1}' if k<0 else f'generated token {k+1}'
                raise RuntimeError(f'Anchor {i}, {where}, plain/observed/repeat IDs {ids}. Stop before interpretation.')
        if not np.array_equal(y['trace']['ids'],z['trace']['ids']) or not np.allclose(
                y['trace']['weights'],z['trace']['weights'],atol=1e-6,rtol=1e-5):
            raise RuntimeError(f'Anchor {i} repeated routes differ. Stop before interpretation.')
    if len(a[0]['tokens'])-a[0]['n']!=4: raise RuntimeError('Missing decode steps')
    print('PASS observer off/on/repeat. Canada IDs:',a[0]['tokens'][a[0]['n']:],
          'Pi reference:',[220,37429,13,149917])

def scores(t):
    # Per pass, per expert. Each selected expert is counted once per position.
    ids=t['ids'][:,SLOTS].astype(int)
    w=t['weights'][:,SLOTS]
    offset=np.arange(3)[None,:,None]*128
    indices=(ids+offset).ravel()
    def count(weights):
        return np.bincount(indices,weights,minlength=384).reshape(3,128)/len(t)
    return count(None),count(w.ravel())

def report(rows,out):
    end=tuple(rows[0]['tokens'][-8:])
    if any(len(r['tokens'])<8 or tuple(r['tokens'][-8:])!=end for r in rows):
        raise ValueError('Nonidentical suffix token IDs')
    by={}
    csvrows=[]
    for r in rows:
        key=tuple(r[k] for k in ('block','domain','schema','phase'))
        if key in by: raise ValueError('duplicate condition')
        use,mass=scores(r['trace'][-8:])
        by[key]=use
        for p in range(3):
            csvrows.append((*key,p+1,r['n'],use[p,124],mass[p,124]))
    blocks=sorted(set(k[0] for k in by))
    if len(by)!=len(blocks)*13: raise ValueError('incomplete design')
    def cell(domain,schema,phase):
        return np.stack([by[i,domain,schema,phase] for i in blocks])
    conditions={}
    for domain,schema,phase in sorted(set(k[1:] for k in by)):
        conditions['/'.join((domain,schema,phase))]=cell(domain,schema,phase).mean(0)
    a=cell('github','none','request')
    b=cell('warehouse','none','request')
    diff=(a-b).mean(1)
    d=diff[:,124]
    rng=np.random.default_rng(SEED)
    means=rng.choice(d,(20000,len(blocks))).mean(1)
    signs=rng.choice([-1,1],(20000,len(blocks)))
    p=(1+np.count_nonzero(np.abs((signs*d).mean(1))>=abs(d.mean())))/20001
    summary=dict(blocks=len(blocks),positions=sum(r['n'] for r in rows),
        target='L17 E124, last eight common input tokens, equal pass weight',
        github=float(a[:,:,124].mean()),warehouse=float(b[:,:,124].mean()),
        difference=float(d.mean()),bootstrap95=np.quantile(means,[.025,.975]).tolist(),
        paired_sign_flip_p=float(p),by_pass=(a-b)[:,:,124].mean(0).tolist(),
        other_experts_at_least_as_large=int((np.abs(np.delete(diff.mean(0),124))>=abs(d.mean())).sum()),
        neutral=conditions['neutral/none/control'][:,124].tolist())
    out=Path(out)
    with (out/'paired.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['block','domain','schema','phase','pass','tokens','selection_rate','mean_normalized_weight'])
        writer.writerows(csvrows)
    np.savez_compressed(out/'conditions.npz',**{k.replace('/','_'):v for k,v in conditions.items()})
    (out/'summary.json').write_text(json.dumps(summary,indent=2))
    return summary,conditions
