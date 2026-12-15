"""Exploratory maps of all looped layers from validated E124 study rows."""
from pathlib import Path
import numpy as np

# Logical slots in storage order, indexed by pass and physical layer minus six.
SLOTS = np.array([range(6,18), range(24,36), range(36,48)])

def aggregate(rows):
    counts = np.zeros((3,12,128), dtype=np.int64)
    mass = np.zeros_like(counts, dtype=float)
    offset = 128*np.arange(36).reshape(1,3,12,1)
    n = 0
    for row in rows:
        t = row['trace']
        if t.shape != (row['n'],48) or row['n'] <= 0:
            raise ValueError('Expected input-only traces with 48 visits per position')
        ids = t['ids'][:,SLOTS]
        w = t['weights'][:,SLOTS]
        if ids.shape[1:] != (3,12,8) or ids.max()>127 or (np.diff(np.sort(ids,axis=-1))==0).any():
            raise ValueError('Invalid expert selection')
        if (w<0).any() or not np.allclose(w.sum(-1),1,atol=.001):
            raise ValueError('Invalid routing weights')
        ix = (ids+offset).ravel()
        counts += np.bincount(ix,minlength=counts.size).reshape(counts.shape)
        mass += np.bincount(ix,w.ravel(),minlength=counts.size).reshape(counts.shape)
        n += len(t)
    if not n or not (counts.sum(-1)==8*n).all():
        raise ValueError('Incomplete trace')
    return n,counts,mass/n

def atlas(rows,out):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    import pandas as pd
    out = Path(out)
    n,c,m = aggregate(rows)
    r = c/n
    layer,expert = np.indices((12,128))
    data = dict(layer=layer.ravel()+6,expert=expert.ravel())
    for i in range(3):
        for label,x in [('count',c),('rate',r),('mean_weight',m)]:
            data[f'{label}_{i+1}'] = x[i].ravel()
    df = pd.DataFrame(data)
    df['delta_pp'] = 100*(df.rate_3-df.rate_1)
    df['early_only'] = (df.rate_1>.9)&(df.rate_2>.9)&(df.rate_3<.1)
    df['late_only'] = (df.rate_1<.1)&(df.rate_2<.1)&(df.rate_3>.9)
    df.to_csv(out/'expert-map.csv',index=False)
    print(f'{n:,} input positions | {len(df):,} layer-expert pairs | {c.sum():,} selections')
    print('L17 E124 counts',c[:,11,124].tolist(),'mean weights',m[:,11,124].round(6))
    print('Early only',int(df.early_only.sum()),'Late only',int(df.late_only.sum()))
    print('Largest absolute shifts (first 12, ties ordered by layer and ID)')
    print(df.loc[df.delta_pp.abs().nlargest(12).index,['layer','expert','rate_1','rate_2','rate_3','delta_pp']].round(4).to_string(index=False))
    fig,axes = plt.subplots(4,1,figsize=(18,13),layout='constrained')
    fig.suptitle(f'Inkling 2 Mini   /   Expert routing across three passes\n{len(rows)} prompts   |   {n:,} input positions   |   Gold outline marks L17 E124',fontsize=17)
    for i,ax in enumerate(axes):
        diff = i==3
        x = r[2]-r[0] if diff else r[i]
        im = ax.imshow(100*x,aspect='auto',interpolation='nearest',cmap='RdBu_r' if diff else 'Blues',vmin=-100 if diff else 0,vmax=100)
        ax.set_title('Pass 3 minus pass 1    /    blue = decrease, red = increase' if diff else f'Pass {i+1}    /    selection frequency',loc='left')
        ax.set_yticks(range(12),range(6,18))
        ax.set_xticks([*range(0,128,8),124])
        ax.set_ylabel('Physical layer')
        ax.add_patch(Rectangle((123.5,10.5),1,1,fill=False,color='#efa900',lw=2))
        fig.colorbar(im,ax=ax,pad=.01,aspect=16,label='pp' if diff else '%')
    axes[-1].set_xlabel('Expert ID within each layer')
    fig.savefig(out/'expert-map.png',dpi=180)
    plt.show()
    plt.close(fig)
    return df
