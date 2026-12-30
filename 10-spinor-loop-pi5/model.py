"""Reference for the small Pi ablation. All states have unit L2 length."""
import math

import torch

from torch import nn
from torch.nn import functional as F

VMAX = 0.8 / (1 + math.sqrt(1 - 0.4**2))  # Eq 3.9, not 0.40 itself
WIDTH, HEADS, DH, T = 24, 3, 8, 64
ARMS = ('rms_swiglu', 'rms_bilinear', 'spin_bilinear')
ROOT_D = math.sqrt(WIDTH)


def rope():
    phase = torch.arange(T)[:, None] * (10000.0 ** (-torch.arange(0, DH, 2, dtype=torch.double)/DH))
    return torch.stack((phase.cos(), phase.sin()), dim=-1)


class Loop(nn.Module):
    """Three matched arms. Scale-only unit residuals stored in sphere coordinates."""
    def __init__(self, arm, seed):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(arm)
        self.arm = arm
        self.bilinear = arm != ARMS[0]
        torch.manual_seed(seed)
        d, f = WIDTH, 60 if self.bilinear else 68
        self.emb = nn.Embedding(256, d)
        self.readout = nn.Linear(d, 256, bias=False)
        self.qkv = nn.Linear(d, 3*d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        self.up = nn.Linear(d, 2*f, bias=False)
        self.down = nn.Linear(f, d, bias=False)
        self.skip = nn.Linear(d, d, bias=False) if self.bilinear else None
        self.register_buffer('rot', rope())
        self.register_buffer('mask', torch.ones(T, T, dtype=torch.bool).triu(1))

    def update(self, s, b):
        if self.arm == ARMS[2]:
            return spin(s, b)
        return F.normalize(s + 0.5*b, dim=-1)

    def forward(self, ids, loops, *, anchored=False, truncate=False):
        batch, length = ids.shape
        if not 1 <= length <= T or not 1 <= loops <= 64:
            raise ValueError('unsupported shape or depth')
        s = F.normalize(self.emb(ids), dim=-1)
        anchor = s
        cos, sin = self.rot[:length].to(s).repeat_interleave(2, dim=1).unbind(-1)

        def project(x):
            x = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-8)
            return cos*x + sin*J(x)

        def step(s):
            q, k, v = self.qkv(ROOT_D*s).view(batch, length, 3, HEADS, DH).permute(2, 0, 3, 1, 4)
            scores = (project(q) @ project(k).transpose(-1, -2)) / math.sqrt(DH)
            attn = scores.masked_fill(self.mask[:length, :length], -torch.inf).softmax(-1)
            value = (attn @ v).transpose(1, 2).reshape(batch, length, WIDTH)
            s = self.update(s, self.o(value) / ROOT_D)
            g, h = self.up(ROOT_D*s).chunk(2, dim=-1)
            if self.skip is not None:
                field = self.skip(s) + self.down(g*h) * (0.5/ROOT_D)
            else:
                field = self.down(F.silu(g)*h) / ROOT_D
            if anchored:
                field = field + 0.5*anchor
            return self.update(s, field)

        if truncate:
            if loops < 2 or not anchored:
                raise ValueError('truncated training requires a live anchor and two or more loops')
            with torch.no_grad():
                for _ in range(loops - 2):
                    s = step(s)
            s = s.detach()
            loops = 2
        for _ in range(loops):
            s = step(s)
        return self.readout(ROOT_D*s)

    @torch.no_grad()
    def export(self):
        # Row-major. Fold fixed scale factors into weights, never into activations.
        mats = [F.normalize(self.emb.weight.double(), dim=-1), self.qkv.weight.double()*ROOT_D,
                self.o.weight.double()/ROOT_D, self.up.weight.double()*ROOT_D,
                self.down.weight.double()*((0.5 if self.bilinear else 1.)/ROOT_D)]
        if self.skip is not None:
            mats.append(self.skip.weight.double())
        mats.append(self.readout.weight.double()*ROOT_D)
        return torch.cat([m.flatten() for m in mats]).numpy().astype('<f8')


def J(x):
    return torch.stack((-x[..., 1::2], x[..., ::2]), dim=-1).flatten(-2)


def spin(s, b):
    """Eqs 3.1, 3.5, 3.6: gyro then boost. gamma*dt=1/2, omega*dt=1/8."""
    n = b.square().sum(-1, keepdim=True)
    bs = (b*s).sum(-1, keepdim=True)
    jb = J(b)
    u = n*s - b*bs - jb*(jb*s).sum(-1, keepdim=True)
    a = (1/16) * torch.rsqrt(n + 1e-12)
    r = s + (2*a / (1+(a*n).square())) * (J(u) - (a*n)*u)
    scale = torch.rsqrt(16 + n / VMAX**2)
    pp = scale.square()*n
    p0 = 1 + pp/4
    # The rotation fixes b, so b.r = b.s.
    dot = scale*bs
    return ((p0.square()-pp)*r + (2*scale*(dot+p0))*b) / (p0.square()+pp+2*p0*dot)
