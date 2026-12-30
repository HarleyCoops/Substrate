"""Substrate's 9.8M byte model. A PyTorch interpretation of the E2 Huginn draft."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from model import spin, J  # shared phase 10 math, copied beside this file for packaging

D, H, K, FF, E = 384, 6, 64, 960, 128
ROOT = math.sqrt(D)
PARAMS = 9_801_825


def matrix_weights(diag, cross, survival, beta, coupling, causal):
    """Real Pauli coordinates of Z^(-1/2) W Z^(-1/2), eqs. 5.9-11."""
    def pair(v):
        return v[:, 0::2], v[:, 1::2]

    p, q = pair(diag * beta)
    u, v = pair(cross)
    b1, b2 = pair(beta.unsqueeze(0))
    scale = 0.5 * (b1 * b2).sqrt()
    kx, ky = coupling.tanh().unbind(0)
    x = scale * kx * (u + v)
    y = scale * ky * (u - v)
    z = 0.5 * (p - q)
    m = 0.5 * (p + q)
    # Bound the exponent by subtracting a common row maximum.
    radius = (x*x + y*y + z*z + 1e-12).sqrt()
    shift = (m + radius).masked_fill(~causal, -torch.inf).amax(-1, keepdim=True).detach()
    exp = (m - shift).masked_fill(~causal, -torch.inf).exp()
    t = exp * radius.cosh()
    f = exp * radius.sinh() / radius
    l, r = pair(survival)
    a, b = (t + f*z)*l, (t - f*z)*r
    w = 0.5 * (a + b)
    f = f * (l*r).sqrt()
    x, y, z = x*f, y*f, 0.5*(a-b)
    s, i, j, k = [h.sum(-1, keepdim=True) for h in (w, x, y, z)]
    det = (s*s - i*i - j*j - k*k).clamp_min(1e-12)
    d = det.sqrt()
    dot = i*x + j*y + k*z
    a0 = (s*w - dot)/det
    c = (dot/(s+d) - w)/det
    ax, ay, az = x/d + c*i, y/d + c*j, z/d + c*k
    return a0+az, a0-az, ax, ay


def interleave(a, b):
    return torch.stack((a, b), 2).flatten(1, 2)


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv = nn.Linear(D, 3*D, bias=False)
        self.out = nn.Linear(D, D, bias=False)
        self.up = nn.Linear(D, 2*FF, bias=False)
        self.down = nn.Linear(FF, D, bias=False)
        self.skip = nn.Linear(D, D, bias=False)
        # Learn relative plane gains and per-head value gains, initialized to unity.
        self.gains = nn.Parameter(torch.ones(2, H, 1, K//2))
        self.vgain = nn.Parameter(torch.ones(H, 1, 1))
        self.delta = nn.Parameter(torch.full((H, 1, K//2), -8.))
        self.gamma = nn.Parameter(torch.full((H, 1, 1), -8.))
        self.damping = nn.Parameter(torch.full((H, 1, 1), -6.))
        self.temp = nn.Parameter(torch.zeros(H, 1, 1))
        self.kappa = nn.Parameter(torch.full((2, H//2, 1, 1), .05))
        self.step = nn.Parameter(torch.zeros(2))
        freq = torch.tensor([1., 1., .25, .25, 0., 0.])[:, None, None]
        self.register_buffer('omega', freq * 10000.**(-torch.arange(K//2)*2./K))

    def transport(self, pos):
        phase = self.omega * pos
        rate = F.softplus(self.gamma) + 2*F.softplus(self.damping)*self.omega + F.softplus(self.delta)
        # Bounded log scale keeps split exponential factors representable.
        log = -.5 * rate.clamp_max(.025) * pos
        return (phase.cos().repeat_interleave(2, -1), phase.sin().repeat_interleave(2, -1),
                log.exp(), (-log).exp(), 8*(1+.4*self.temp.tanh()))

    def attention(self, s, tables, causal):
        batch, n, _ = s.shape
        q, k, v = self.qkv(ROOT*s).view(batch, n, 3, H, K).permute(2, 0, 3, 1, 4)
        cos, sin, forward, reverse, beta = tables
        def unit(t, gain):
            return F.normalize(t * gain.repeat_interleave(2, -1), dim=-1, eps=1e-6)
        def rot(t):
            return t*cos + J(t)*sin
        k = unit(k, self.gains[1])
        power = k.reshape(batch,H,n,K//2,2).square().sum(-1)
        power = (power + 1e-4/(K//2))/(1+1e-4)
        survival = (forward.square() @ (power * reverse.square()).transpose(-1,-2)).clamp_min(1e-15)
        q = rot(unit(q, self.gains[0]))
        key = (rot(k)*reverse.repeat_interleave(2, -1)).transpose(-1,-2)
        scale = forward.repeat_interleave(2, -1)
        diag = ((q*scale) @ key) * survival.rsqrt()
        # Cross score for receiving key h uses the OTHER query and h's transport.
        flipped = interleave(q[:,1::2], q[:,0::2])
        cross = ((flipped*scale) @ key) * survival.rsqrt()
        cross = interleave(cross[:,1::2], cross[:,0::2])
        a, b, x, y = matrix_weights(diag, cross, survival, beta, self.kappa, causal)
        v = v*self.vgain
        va, vb = v[:,0::2], v[:,1::2]
        h = interleave(a@va + x@vb - y@J(vb), b@vb + x@va + y@J(va))
        return self.out(h.transpose(1,2).reshape(batch,n,D))/ROOT

    def forward(self, s, tables, causal, anchor=None):
        a, b = self.step.exp().unbind()
        s = spin(s, a*self.attention(s, tables, causal))
        g, h = self.up(ROOT*s).chunk(2,-1)
        field = self.skip(s) + self.down(g*h)*(.5/ROOT)
        if anchor is not None:
            field = field + anchor
        return spin(s, b*field)


class Books(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(256,E)
        self.conv = nn.Conv1d(E,E,5,groups=E)
        self.stem = nn.Linear(E*4,D,bias=False)
        self.blocks = nn.ModuleList(Block() for _ in range(5))
        self.bridge = nn.Parameter(torch.zeros(H,K,K))
        self.anchor = nn.Parameter(torch.tensor(0.))
        self.bos = nn.Parameter(torch.randn(D)/ROOT)
        self.unpatch = nn.Linear(D,4*E,bias=False)
        self.intra = nn.ModuleList(nn.Linear(E,E,bias=False) for _ in range(6))
        self.lm = nn.Linear(E,256,bias=False)
        if sum(p.numel() for p in self.parameters()) != PARAMS:
            raise RuntimeError('architecture mismatch')

    def orthogonal(self):
        skew = .5*(self.bridge-self.bridge.transpose(-1,-2))
        eye = torch.eye(K,device=skew.device,dtype=skew.dtype)
        return torch.linalg.solve(eye-skew, eye+skew)

    def encode(self, ids, loops=3, truncate=False):
        """Return causal four-byte patch states and padded byte embeddings."""
        batch, length = ids.shape
        if not (0 < length <= 4096 and 1 <= loops <= 12) or (truncate and loops < 2):
            raise ValueError('invalid length or depth')
        e = self.emb(F.pad(ids,(0,-length%4)))
        n = e.size(1)//4
        conv = self.conv(F.pad(e.transpose(1,2),(4,0))).transpose(1,2)
        s = F.normalize(self.stem(conv.reshape(batch,n,4*E)),dim=-1)
        pos = torch.arange(n,device=s.device,dtype=s.dtype)[:,None]
        causal = pos >= pos.T
        tables = [layer.transport(pos) for layer in self.blocks]
        s = self.blocks[0](s,tables[0],causal)
        anchor = self.anchor.sigmoid()*s
        bridge = self.orthogonal()
        def cycle(state):
            for j in (1,2,3):
                state = self.blocks[j](state,tables[j],causal,anchor)
            parts = state.reshape(batch,n,H,K).transpose(1,2)
            return (parts @ bridge).transpose(1,2).reshape(batch,n,D)
        if truncate:
            with torch.no_grad():
                for _ in range(loops-2):
                    s = cycle(s)
            s = s.detach()
            loops = 2
        for _ in range(loops):
            s = cycle(s)
        s = self.blocks[4](s,tables[4],causal)
        return s, e

    def forward(self, ids, loops=3, truncate=False):
        """Predict byte i from bytes strictly before i. ids includes the target byte."""
        s, e = self.encode(ids, loops, truncate)
        batch, length = ids.shape
        n = s.size(1)
        prev = torch.cat([self.bos.expand(batch,1,D),s[:,:-1]],1)
        base = self.unpatch(ROOT*prev).view(batch,n,4,E)
        slots = e.view(batch,n,4,E)
        parts = []
        for i in range(4):
            value = base[:,:,i]
            for j in range(i):
                value = value + self.intra[i*(i-1)//2+j](slots[:,:,j])
            parts.append(value)
        return self.lm(torch.stack(parts,2).reshape(batch,4*n,E)[:,:length])
