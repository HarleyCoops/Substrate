"""Reuse a single patch's causal readout for up to four greedy bytes."""
import torch
from spinor98 import E


@torch.inference_mode()
def decode(model, prompt, depth, count):
    """One request at a time per model. The caller serializes access to the readout hook."""
    data = list(prompt)
    logits = None
    base = None

    def capture(module, inputs, output):
        nonlocal base
        base = output[0,-1].reshape(4,E)

    for _ in range(max(1,count)):
        slot = len(data)%4
        if base is None or slot==0:
            # The unpatch projection depends only on fully preceding patches.
            handle = model.unpatch.register_forward_hook(capture)
            try:
                scores = model(torch.tensor([data+[0]]),depth)[0,-1]
            finally:
                handle.remove()
        else:
            value = base[slot]
            e = model.emb(torch.tensor(data[-slot:]))
            for j in range(slot):
                value = value + model.intra[slot*(slot-1)//2+j](e[j])
            scores = model.lm(value)
        if logits is None:
            logits = scores.clone()
        if count:
            data.append(int(scores.argmax()))
    return logits.softmax(-1),bytes(data[len(prompt):])
