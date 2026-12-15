"""Trace actual routing. Use a previous trace to advise the Linux page cache."""
import csv
import os
from collections import Counter
from pathlib import Path

def physical(slot):
    if not 0 <= slot < 48:
        raise ValueError("Invalid slot")
    return slot if slot < 24 else 6 + (slot-24)%12

def counts(path):
    frequency, visits = Counter(), Counter()
    with open(path, newline="") as f:
        for row in csv.reader(f):
            slot, batch, offset, *ids = map(int,row)
            layer = physical(slot)
            if not (0 <= offset < batch and len(ids)==len(set(ids))==8 and min(ids)>=0 and max(ids)<128):
                raise ValueError("Invalid router trace")
            visits[slot] += 1
            frequency.update((layer,k) for k in ids)
    if set(visits)!=set(range(48)) or len(set(visits.values()))!=1:
        raise ValueError("Expected equal samples from all 48 visits")
    return frequency, visits[0]

def directory(path):
    # Header only. Ignore tensor payloads. Support the little-endian GGUF v3 layout.
    with open(path,"rb") as f:
        size = os.fstat(f.fileno()).st_size
        def uint(n=4):
            data=f.read(n)
            if len(data)!=n: raise ValueError("Short GGUF header")
            return int.from_bytes(data,"little")
        def string():
            n=uint(8)
            if n>4096: raise ValueError("Bad GGUF key")
            return f.read(n).decode()
        def skip(kind,n=1):
            if kind==8:
                for _ in range(n):
                    length=uint(8)
                    f.seek(length,1)
            elif kind==9:
                if n!=1: raise ValueError("Nested GGUF array")
                sub,total=uint(),uint(8)
                if total>size or sub==9: raise ValueError("Invalid array")
                skip(sub,total)
            else:
                f.seek({0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}[kind]*n,1)
        if f.read(4)!=b"GGUF" or uint()!=3: raise ValueError("Expected GGUF v3")
        tensors, fields, alignment = uint(8),uint(8),32
        for _ in range(fields):
            key,kind=string(),uint()
            if key=="general.alignment" and kind==4:
                alignment=uint()
            else: skip(kind)
        entries=[]
        for _ in range(tensors):
            name=string()
            shape=tuple(uint(8) for _ in range(uint()))
            kind,offset=uint(),uint(8)
            entries.append((offset,name,shape,kind))
        start=(f.tell()+alignment-1)//alignment*alignment
    return start,size,sorted(entries)

def spans(path):
    start,size,entries=directory(path)
    ends=[x[0] for x in entries[1:]]+[size-start]
    result={}
    for (offset,name,shape,kind),end in zip(entries,ends):
        if not name.endswith((".ffn_gate_up_exps.weight",".ffn_down_exps.weight")): continue
        layer=int(name.split(".")[1])
        expected=(1152,2304,128) if name.endswith('down_exps.weight') else (2304,2304,128)
        if shape!=expected or not 0<=layer<24: raise ValueError(name)
        extent=end-offset
        if not (0<=offset<end<=size-start and extent%128==0): raise ValueError(name)
        # Pinned IQ2_XXS uses IQ2_XXS, IQ2_XS and IQ4_NL blocks for these projections.
        block,packed={16:(256,66),17:(256,74),20:(32,18)}[kind]
        stride=shape[0]*shape[1]//block*packed
        if stride*128!=extent: raise ValueError("Unexpected padding or expert stride: "+name)
        for expert in range(128):
            result.setdefault((layer,expert),[]).append((start+offset+expert*stride,stride))
    if len(result)!=24*128 or any(len(r)!=2 for r in result.values()):
        raise ValueError("Expected two expert projections per layer")
    return result

def update(freq, prior):
    # Equal weight to the latest session and earlier history as a whole.
    scale=(0.5 if prior else 1.0)/sum(freq.values())
    scores=Counter({k:scale*n for k,n in freq.items()})
    for layer,expert,value in prior:
        if not (0<=layer<24 and 0<=expert<128 and 0<=value<=1):
            raise ValueError("Invalid profile")
        scores[layer,expert]+=0.5*value
    return scores

def plan(freq, ranges, budget, page):
    selected={}
    for key in sorted(freq,key=lambda k:(-freq[k]/sum(n for _,n in ranges[k]),k)):
        aligned=[(p//page*page, ((p+n+page-1)//page-p//page)*page) for p,n in ranges[key]]
        cost=sum(n for _,n in aligned)
        if cost<=budget:
            selected[key]=aligned
            budget-=cost
    return selected

def advise(path,selected):
    with open(path,'rb') as f:
        for p,n in sorted(region for pair in selected.values() for region in pair):
            os.posix_fadvise(f.fileno(),p,n,os.POSIX_FADV_WILLNEED)
