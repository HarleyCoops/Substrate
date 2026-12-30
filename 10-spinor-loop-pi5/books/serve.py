"""Local and Hugging Face CPU inference for the two byte models."""
import json
import os
import threading
import time
from pathlib import Path
from typing import Literal
import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field
from safetensors.torch import load_file
from spinor98 import Books, PARAMS

HERE = Path(__file__).resolve().parent
ROOT = Path(os.getenv('BOOK_WEIGHTS', HERE))
torch.set_num_threads(int(os.getenv('BOOK_THREADS','1')))
models = {}
reports = {}
lock = threading.Lock()
for name in ['dakota','hvac']:
    weights = ROOT/name/'model.safetensors'
    if weights.exists():
        net = Books()
        net.load_state_dict(load_file(weights))
        models[name] = net.eval()
        reports[name] = json.loads((ROOT/name/'results.json').read_text())
if not models:
    raise RuntimeError('Set BOOK_WEIGHTS to a directory with dakota/ or hvac/ model.safetensors and results.json')
app = FastAPI(title='Substrate · Spinor Books', version='1.0')


class Request(BaseModel):
    book: Literal['dakota', 'hvac']
    text: str = Field(min_length=1,max_length=512)
    loops: Literal[1,3,6,12] = 3
    generate: int = Field(default=0,ge=0,le=48)


@app.get('/',response_class=HTMLResponse)
def index():
    return (HERE/'index.html').read_text()


@app.get('/health')
def health():
    return dict(books=list(models),params_each=PARAMS,device='cpu',reports=reports)


@app.post('/predict')
@torch.inference_mode()
def predict(req: Request):
    if req.book not in models:
        raise HTTPException(404,'This checkpoint is not loaded')
    try:
        prompt = req.text.encode('utf-8')
    except UnicodeError:
        raise HTTPException(422,'Invalid UTF-8')
    if len(prompt)+max(1,req.generate)>512:
        raise HTTPException(422,'Prompt and requested continuation must fit in 512 UTF-8 bytes')
    if not lock.acquire(blocking=False):
        raise HTTPException(429,'A prediction is running. Try again shortly.')
    try:
        model = models[req.book]
        start = time.perf_counter()
        data = list(prompt)
        for i in range(max(1,req.generate)):
            # The model scores each target from the preceding bytes only.
            logits = model(torch.tensor([data+[0]]),req.loops)[0,-1]
            probs = logits.softmax(-1)
            if i == 0:
                top = [dict(byte=j,probability=float(probs[j])) for j in probs.topk(8).indices.tolist()]
            if req.generate:
                data.append(int(logits.argmax()))
        out = bytes(data[len(prompt):])
        return dict(top=top,completion=out.decode(errors='replace'),bytes=list(out),
                    seconds=round(time.perf_counter()-start,4),loops=req.loops,book=req.book)
    finally:
        lock.release()
