"""Train independent final checkpoints on the published book splits."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import time
import torch
from torch.nn import functional as F
from spinor98 import Books, PARAMS

T, BATCH, EPOCHS = 512, 4, 4


def chunks(data, size, device):
    ids = torch.tensor(list(data), device=device, dtype=torch.long)
    y = F.pad(ids,(0,-len(ids)%size),value=-100).view(-1,size)
    return y.clamp_min(0), y


@torch.no_grad()
def evaluate(net, test, size, depth, device):
    x,y = chunks(test,size,device)
    loss = correct = 0
    for a,b in zip(x.split(4096//size), y.split(4096//size)):
        logits = net(a,depth)
        loss += F.cross_entropy(logits.flatten(0,1),b.flatten(),reduction='sum').item()
        correct += (logits.argmax(-1)==b).sum().item()
    return dict(bpb=loss/len(test)/math.log(2),accuracy=correct/len(test),bytes=len(test))


def train(name, device, root):
    folder = root/name
    train_bytes, test = [(folder/(k+'.txt')).read_bytes() for k in ('train','heldout')]
    assert train_bytes and test and train_bytes != test
    assert not set(train_bytes.splitlines()).intersection(test.splitlines()).difference({b''})
    sha = lambda buf: hashlib.sha256(buf).hexdigest()
    torch.manual_seed(42)
    rng = random.Random(342)
    net = Books().to(device)
    x,y = chunks(train_bytes,T,device)
    opt = torch.optim.AdamW(net.parameters(),lr=.0006,weight_decay=.01,fused=device=='cuda')
    steps = math.ceil(len(x)/BATCH)*EPOCHS
    meta = dict(name=name,device=torch.cuda.get_device_name() if device=='cuda' else device,
                torch=str(torch.__version__),params=PARAMS,seed=42,train_sha256=sha(train_bytes),
                heldout_sha256=sha(test),train_bytes=len(train_bytes),context=T,batch=BATCH,
                epochs=EPOCHS,steps=steps,history=[],heldout={})
    print('START', meta,flush=True)
    start = time.monotonic()
    gen = torch.Generator().manual_seed(142)
    step = 0
    for epoch in range(EPOCHS):
        net.train()
        total = 0.
        for indices in torch.randperm(len(x),generator=gen).split(BATCH):
            step += 1
            ids = indices.to(device)
            target = y[ids]
            depth = rng.randint(2,7)
            lr = .0006*min(1.,step/min(40,.1*steps),.1+(steps-step)/(.3*steps))
            opt.param_groups[0]['lr'] = lr
            opt.zero_grad(set_to_none=True)
            logits = net(x[ids],depth,truncate=True)
            loss = F.cross_entropy(logits.flatten(0,1),target.flatten())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            total += loss.item()*int((target!=-100).sum())
            if step in (1,10) or step%100==0:
                print(name,step,steps,'bpb',round(loss.item()/math.log(2),4),
                      'seconds',round(time.monotonic()-start,2),flush=True)
        summary = dict(epoch=epoch+1,train_bpb=total/len(train_bytes)/math.log(2),
                       seconds=time.monotonic()-start)
        meta['history'].append(summary)
        print(name,summary,flush=True)
        torch.save(net.state_dict(),folder/'next.pt')
        (folder/'next.pt').replace(folder/'final.pt')
    net.eval()
    for size,depths in [(T,(1,3,6,12)),(64,(3,6))]:
        for depth in depths:
            res = evaluate(net,test,size,depth,device)
            if not math.isfinite(res['bpb']):
                raise ValueError('nonfinite score')
            meta['heldout'][f'{size}x{depth}'] = res
            print(name,size,depth,res,flush=True)
    meta['seconds_with_eval'] = time.monotonic()-start
    (folder/'results.json').write_text(json.dumps(meta,indent=2,allow_nan=False)+'\n')
    print('DONE',name,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('books',nargs='+',choices=('hvac','dakota'))
    parser.add_argument('--data',type=Path,default=Path('.'))
    parser.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    args=parser.parse_args()
    for book in args.books:
        train(book,args.device,args.data)
