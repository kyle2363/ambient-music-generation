"""Bidirectional diffusion transformer over VAE latents. Pre-RMSNorm, RoPE and
SwiGLU blocks as in the AR model, with per-position noise-level modulation
(adaLN scale/shift/gate) so a clean prefix (noise level 0) and noisy positions
share one window. A sinusoidal absolute position embedding is added to the
input: RoPE alone is translation-invariant, so from pure noise the model could
not place window-level structure (e.g. a song's start at frame 0)."""
from __future__ import annotations

from dataclasses import dataclass, asdict
import math

import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from src.ar.model import RMSNorm, rotate


@dataclass(frozen=True)
class LDModelConfig:
    latent_dim: int = 64
    d_model: int = 384
    n_layers: int = 8
    n_heads: int = 6
    ff_hidden: int = 1152
    rope_theta: float = 10000.0

    def to_dict(self):
        return asdict(self)


def rope(x, theta):
    """src.ar.model.rotate, recomputed in the backward pass while training: it
    works in float32, and keeping those copies of q and k for every layer cost
    several GB at 60 s windows. The result is identical."""
    if torch.is_grad_enabled() and x.requires_grad:
        return checkpoint(rotate, x, 0, theta, use_reentrant=False)
    return rotate(x, 0, theta)


def noise_embedding(t, dim):
    """t in [0, 1], any shape -> [..., dim] sinusoidal features."""
    half = dim//2
    freq = torch.exp(-math.log(10000.)*torch.arange(half, device=t.device, dtype=torch.float32)/half)
    angle = (t.float()*1000.)[..., None]*freq
    return torch.cat((angle.sin(), angle.cos()), -1)


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        d = cfg.d_model
        self.cfg, self.head_dim = cfg, d//cfg.n_heads
        self.norm1, self.norm2 = RMSNorm(d), RMSNorm(d)
        self.qkv = nn.Linear(d, 3*d, bias=False)
        self.out = nn.Linear(d, d, bias=False)
        self.gate = nn.Linear(d, cfg.ff_hidden, bias=False)
        self.up = nn.Linear(d, cfg.ff_hidden, bias=False)
        self.down = nn.Linear(cfg.ff_hidden, d, bias=False)
        self.modulation = nn.Linear(d, 6*d)
        nn.init.zeros_(self.modulation.weight)
        nn.init.zeros_(self.modulation.bias)

    def forward(self, x, c):
        b, t, d = x.shape
        shift1, scale1, gate1, shift2, scale2, gate2 = self.modulation(c).chunk(6, -1)
        h = self.norm1(x)*(1+scale1)+shift1
        q, k, v = self.qkv(h).view(b, t, 3, self.cfg.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k = rope(q, self.cfg.rope_theta), rope(k, self.cfg.rope_theta)
        attn = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, t, d)
        x = x + (1+gate1)*self.out(attn)
        h = self.norm2(x)*(1+scale2)+shift2
        return x + (1+gate2)*self.down(F.silu(self.gate(h))*self.up(h))


class LatentDiT(nn.Module):
    def __init__(self, config: LDModelConfig):
        super().__init__()
        self.config = config
        d = config.d_model
        self.inp = nn.Linear(config.latent_dim, d)
        self.noise = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, d))
        self.blocks = nn.ModuleList(Block(config) for _ in range(config.n_layers))
        self.norm = RMSNorm(d)
        self.final_mod = nn.Linear(d, 2*d)
        self.head = nn.Linear(d, config.latent_dim)
        for layer in (self.final_mod, self.head):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, x, t):
        """x [B, T, latent_dim] noisy latents, t [B, T] noise level per position -> velocity."""
        c = self.noise(noise_embedding(t, self.config.d_model).to(x.dtype))
        position = noise_embedding(torch.arange(x.size(1), device=x.device)/1000., self.config.d_model)
        h = self.inp(x)+c+position.to(x.dtype)
        for block in self.blocks:
            h = block(h, c)
        shift, scale = self.final_mod(c).chunk(2, -1)
        return self.head(self.norm(h)*(1+scale)+shift)
