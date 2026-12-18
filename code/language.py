"""Fixed-split character language modeling. The corpus is fetched once per host."""
import hashlib
import math
from pathlib import Path
import tempfile
import urllib.request

import numpy as np
import torch
from torch.nn import functional as F

URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
SHA = "86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed"


def corpus():
    path = Path(__file__).resolve().parents[1]/".cache/tinyshakespeare.txt"
    if path.exists():
        data = path.read_bytes()
    else:
        with urllib.request.urlopen(URL, timeout=60) as response:
            data = response.read()
    if hashlib.sha256(data).hexdigest() != SHA:
        raise ValueError(f"Tiny Shakespeare checksum mismatch. Check {path}")
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as f:
            f.write(data)
        Path(f.name).replace(path)
    return data.decode("utf-8")


class Shakespeare:
    name = "shakespeare"
    def __init__(self):
        text = corpus()
        tokens = {ch:i for i,ch in enumerate(sorted(set(text)))}
        self.vocab = self.n_out = len(tokens)
        ids = np.fromiter(map(tokens.__getitem__,text),dtype=np.int64)
        self.train, self.val, self.test = np.split(ids,[len(ids)*9//10,len(ids)*19//20])

    def batch(self, batch, length, rng):
        starts = rng.integers(0,len(self.train)-length,size=batch)
        seq = torch.from_numpy(self.train[starts[:,None]+np.arange(length+1)])
        return seq[:,:-1],seq[:,1:],{}


class PositionEmbedding(torch.nn.Module):
    """Give every model the same form of parameter-free positional signal for LM."""
    def __init__(self, embedding, length):
        super().__init__()
        self.embedding = embedding
        d = embedding.embedding_dim
        angles = torch.arange(length)[:,None] * (10000. ** (-torch.arange(0,d,2)/d))
        self.register_buffer("position",torch.stack([angles.sin(),angles.cos()],-1).flatten(1))

    def forward(self, x):
        return self.embedding(x) + self.position[:x.shape[1]]


@torch.no_grad()
def score_text(model, ids, length, batch):
    """Score every transition exactly once, including the final short context."""
    model.eval()
    device = next(model.parameters()).device
    total = correct = 0
    n = len(ids)-1
    for i in range(0,n,length*batch):
        size = min(length*batch,n-i)
        seq = torch.as_tensor(ids[i:i+size+1],device=device)
        pad = (-size)%length
        x = F.pad(seq[:-1],(0,pad)).reshape(-1,length)
        logits = model(x).flatten(0,1)[:size]
        total += F.cross_entropy(logits,seq[1:],reduction="sum").item()
        correct += (logits.argmax(-1)==seq[1:]).sum().item()
    model.train()
    return dict(nll=total/n, perplexity=math.exp(total/n), bits_per_char=total/n/math.log(2),
                token_acc=correct/n, scored_tokens=n)


if __name__=="__main__":
    print("Verified Tiny Shakespeare:",len(corpus()),"characters")
