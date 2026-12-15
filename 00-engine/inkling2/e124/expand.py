"""Execute in the same Colab namespace after the 52-prompt pilot, without a rebuild."""
import os
if manifest.get('cuda_disable_fusion') is not True:
    raise RuntimeError('Expected a pilot validated with CUDA fusion disabled')
# The original pilot module inherits this flag from the notebook.
os.environ['GGML_CUDA_DISABLE_FUSION']='1'
if blocks != 4 or len(study) != 52 or summary['blocks'] != 4:
    raise RuntimeError('Complete the four-block pilot before expanding')
if not (out/'summary.json').exists() or validated!=(digest(exe),exp.SHA):
    raise RuntimeError('Missing validation or changed binary')
if query('nvidia-smi','-i','0','--query-gpu=name','--format=csv,noheader').strip()!=manifest['gpu'].split(',')[0].strip():
    raise RuntimeError('Device changed. Restart from allocation checks.')
pilot_dir=out
out=Path(tempfile.mkdtemp(dir=root,prefix='full-'))
for item in pilot_dir.iterdir():
    if item.name.split('.')[0] in ('plain','observed','repeat','design','manifest') and item.name!='design.json':
        shutil.copy2(item,out/item.name)
blocks=24
design=exp.design(blocks)
manifest=dict(manifest,blocks=blocks,expanded_from_pilot=True)
(out/'manifest.json').write_text(json.dumps(manifest,indent=2))
(out/'design.json').write_text(json.dumps(design,indent=2))
print('Full 312-prompt replay on',manifest['gpu'],'new output',out)
assert validated==(digest(exe),exp.SHA)
print('Example matched pair')
for r in design:
    if r['block']==0 and r['schema']=='none' and r['phase']=='request': print(r['text'])
study=exp.run(exe,model,out,'study',design)
summary,conditions=exp.report(study,out)
print(json.dumps(summary,indent=2))
print('Selection difference in percentage points:',round(summary['difference']*100,2))
if blocks<24: print('PILOT: debug only. Do not interpret inferential statistics.')

import numpy as np
import matplotlib.pyplot as plt
labels=list(conditions)
rates=np.stack([conditions[k][:,124] for k in labels])
diff=conditions['github/none/request']-conditions['warehouse/none/request']
fig,(ax,bx)=plt.subplots(2,1,figsize=(12,10),height_ratios=[2.4,1],layout='constrained')
im=ax.imshow(100*rates,aspect='auto',cmap='Blues',vmin=0,vmax=100)
ax.set_xticks(range(3),['First pass','Second pass','Third pass'])
ax.set_yticks(range(len(labels)),[l.replace('/','  /  ') for l in labels])
for i,j in np.ndindex(rates.shape):
    ax.text(j,i,f'{rates[i,j]:.1%}',ha='center',va='center',color='white' if rates[i,j]>.5 else '#182a42')
ax.set_title('Layer 17, expert 124   /   selection rate on the common suffix',loc='left')
v=100*diff.mean(0)
bx.bar(np.arange(128),v,color=['#ad3821' if i==124 else '#59738c' for i in range(128)])
bx.axhline(0,color='#25354a',linewidth=.7)
bx.axvline(124,color='#ad3821',lw=.8,ls=':')
bx.set(xlim=(-1,128),xlabel='Expert ID   /   E124 highlighted',ylabel='Percentage points')
bx.set_title('GitHub minus warehouse   /   no tool description or result',loc='left')
fig.savefig(out/'routing.png',dpi=160,bbox_inches='tight')
plt.show()
# Exploratory contrasts use matched differences within a block, averaging other factors as specified.
import pandas as pd
paired=pd.read_csv(out/'paired.csv')
piv=paired[paired.domain!='neutral'].pivot(index='block',columns=['domain','schema','phase','pass'],values='selection_rate')
def effect(domain=None,schema=None,phase=None,visit=None):
    cols=[k for k in piv if all(v is None or k[i]==v for i,v in enumerate((domain,schema,phase,visit)))]
    return piv[cols].mean(axis=1).to_numpy()
effects={
    'Primary | GitHub - warehouse, no schema, request': effect('github','none','request')-effect('warehouse','none','request'),
    'Subject | GitHub - warehouse, all contexts': effect('github')-effect('warehouse'),
    'Tool wording | GitHub - warehouse schema': effect(schema='github')-effect(schema='warehouse'),
    'Tool presence | any schema - absent': (effect(schema='github')+effect(schema='warehouse'))/2-effect(schema='none'),
    'Result | present - absent': effect(phase='result')-effect(phase='request'),
    'Loop | pass 3 - pass 1': effect(visit=3)-effect(visit=1)}
assert np.isclose(next(iter(effects.values())).mean(),summary['difference'])
rng=np.random.default_rng(exp.SEED)
indices=rng.integers(0,blocks,size=(20000,blocks))
contrasts=[]
for name,d in effects.items():
    lo,hi=np.percentile(d[indices].mean(axis=1),[2.5,97.5])
    contrasts.append([name,100*d.mean(),100*lo,100*hi])
table=pd.DataFrame(contrasts,columns=['Comparison','Difference (pp)','Low','High'])
table.to_csv(out/'contrasts.csv',index=False)
print('Prompt-block intervals, unadjusted. Only the first contrast is primary.')
print(table.round(2).to_string(index=False))
for k in ['neutral/none/control','github/none/request','warehouse/none/request']:
    s=conditions[k].mean(0)
    print(k, 'E124 rate',round(s[124],4),'rank range including ties',1+int((s>s[124]).sum()),'to',int((s>=s[124]).sum()))

import runpy
expert_table=runpy.run_path(str(src/'expert_map.py'))['atlas'](study,out)
shutil.copy2(src/'expert_map.py',out/'expert_map.py')

from google.colab import files
shutil.copy2(src/'experiment.py',out/'experiment.py')
shutil.copy2(src/'probe.cpp',out/'probe.cpp')
archive=shutil.make_archive(str(root/'Substrate-E124-full'),'zip',out)
print(archive,Path(archive).stat().st_size,'bytes')
files.download(archive)
