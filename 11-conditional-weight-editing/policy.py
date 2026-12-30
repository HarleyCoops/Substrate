"""One decision per answer; no strings, case IDs or labels at inference."""
from pathlib import Path
import sys
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'10-spinor-loop-pi5'))
from model import spin  # Phase 10 gyroscopic rotation and capped boost

NAMES = ('linear','rms','spin')


class Gate(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        self.out = nn.Linear(24,1,dtype=torch.float64)
        if kind != 'linear':
            self.field = nn.Linear(24,24,bias=False,dtype=torch.float64)

    def forward(self,x):
        s = x
        if self.kind != 'linear':
            for _ in range(3):
                b = self.field(s) + .5*x
                s = spin(s,b) if self.kind=='spin' else F.normalize(s+.5*b,dim=-1)
        return self.out(s).squeeze(-1)


def fit(keys, labels):
    if (keys.shape!=(8,2048) or labels.shape!=(8,) or not np.isfinite(keys).all()
            or set(labels.tolist())!={0,1}):
        raise ValueError('require eight finite development keys and two classes')
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    x = torch.as_tensor(keys,dtype=torch.float64)
    y = torch.as_tensor(labels,dtype=torch.float64)
    center = x.mean(0)
    # Preserve the training span. No PCA / centering on the test set.
    _,sigma,vt = torch.linalg.svd(x-center,full_matrices=False)
    basis = vt[sigma>sigma.max()*1e-10]
    if not len(basis):
        raise ValueError('degenerate training set')
    torch.manual_seed(1101)
    q,_ = torch.linalg.qr(torch.randn(24,len(basis),dtype=torch.float64))
    projection = basis.T @ q.T
    z = F.normalize((x-center)@projection,dim=-1)
    models = {}
    weights = torch.where(y==1, .5/y.sum(), .5/(1-y).sum())
    for name in NAMES:
        torch.manual_seed(1102)
        model = Gate(name)
        opt = torch.optim.AdamW(model.parameters(),lr=.02,weight_decay=.01)
        for _ in range(100):
            opt.zero_grad(set_to_none=True)
            loss = F.binary_cross_entropy_with_logits(model(z),y,weight=weights,reduction='sum')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
        models[name] = model.requires_grad_(False).eval()
    return center,projection,models


def save(state,path):
    c,p,nets = state
    ar = {name+'_'+key:t.numpy() for name,model in nets.items() for key,t in model.state_dict().items()}
    np.savez(path,center=c.numpy(),projection=p.numpy(),**ar)


@torch.no_grad()
def decide(state,key):
    if key.shape!=(2048,) or not np.isfinite(key).all():
        raise ValueError('bad activation')
    c,p,nets = state
    z = (torch.as_tensor(key,dtype=torch.float64)-c)@p
    if not z.norm()>1e-12:
        raise ValueError('no projected signal')
    z = F.normalize(z,dim=-1)
    scores = {name:float(net(z)) for name,net in nets.items()}
    if not np.isfinite(list(scores.values())).all():
        raise ValueError('nonfinite decision')
    return scores
