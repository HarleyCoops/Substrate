"""Compare greedy bytes with a full forward pass at every step."""
import sys
from pathlib import Path
from safetensors.torch import load_file
import torch
from decode import decode
from spinor98 import Books


@torch.inference_mode()
def check(folder):
    torch.set_num_threads(1)
    model = Books()
    model.load_state_dict(load_file(folder/'model.safetensors'))
    model.eval()
    for text,depth in [('book = ',3),('What is the dew point?',3),('air ',1),('waŋ',6)]:
        prompt = text.encode()
        data = list(prompt)
        probs,out=decode(model,prompt,depth,8)
        for i in range(8):
            scores = model(torch.tensor([data+[0]]),depth)[0,-1]
            if i==0:
                torch.testing.assert_close(probs,scores.softmax(-1))
            data.append(int(scores.argmax()))
        assert out==bytes(data[len(prompt):]),(text,out,data)
    assert not model.unpatch._forward_hooks
    print(folder.name,'32/32 greedy bytes match',flush=True)


if __name__=='__main__':
    for arg in sys.argv[1:]:
        check(Path(arg))
