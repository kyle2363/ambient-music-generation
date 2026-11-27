from __future__ import annotations

from dataclasses import dataclass
import math

import torch
from torch import nn
import torch.nn.functional as F

from .config import ModelConfig


@dataclass
class KVCache:
    layers: list[tuple[torch.Tensor, torch.Tensor]]
    position: int


class RMSNorm(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        normalized = x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + 1e-6)
        return normalized.to(x.dtype) * self.weight


def rotate(x, offset, theta):
    dim = x.size(-1)
    with torch.autocast(x.device.type, enabled=False):
        freq = theta ** (-torch.arange(0, dim, 2, device=x.device, dtype=torch.float32) / dim)
        phases = torch.outer(torch.arange(offset, offset+x.size(2), device=x.device).float(), freq)
        a, b = x.float()[..., 0::2], x.float()[..., 1::2]
        return torch.stack((a*phases.cos()-b*phases.sin(), a*phases.sin()+b*phases.cos()), -1).flatten(-2).to(x.dtype)


class Attention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.head_dim = cfg.d_model // cfg.n_heads
        self.q = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.kv = nn.Linear(cfg.d_model, 2*cfg.n_kv_heads*self.head_dim, bias=False)
        self.out = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x, position, past):
        b, t, d = x.shape
        q = self.q(x).view(b, t, self.cfg.n_heads, self.head_dim).transpose(1, 2)
        k, v = self.kv(x).chunk(2, -1)
        k = k.view(b, t, self.cfg.n_kv_heads, self.head_dim).transpose(1, 2)
        v = v.view_as(k.transpose(1, 2)).transpose(1, 2)
        q, k = rotate(q, position, self.cfg.rope_theta), rotate(k, position, self.cfg.rope_theta)
        if past is not None:
            k = torch.cat((past[0], k), 2)
            v = torch.cat((past[1], v), 2)
        present = (k, v)
        # Explicit repeat: Windows builds lack flash attention and the memory-efficient
        # kernel rejects enable_gqa, which would fall back to the O(T^2) math path.
        repeat = self.cfg.n_heads // self.cfg.n_kv_heads
        kr, vr = k.repeat_interleave(repeat, 1), v.repeat_interleave(repeat, 1)
        mask = None
        causal = position == 0
        if position and t > 1:
            mask = (torch.arange(k.size(2), device=x.device)[None, :] <=
                    position + torch.arange(t, device=x.device)[:, None])
        result = F.scaled_dot_product_attention(q, kr, vr, attn_mask=mask, is_causal=causal)
        return self.drop(self.out(result.transpose(1, 2).contiguous().view(b, t, d))), present


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.norm1, self.norm2 = RMSNorm(cfg.d_model), RMSNorm(cfg.d_model)
        self.attention = Attention(cfg)
        self.gate = nn.Linear(cfg.d_model, cfg.ff_hidden, bias=False)
        self.up = nn.Linear(cfg.d_model, cfg.ff_hidden, bias=False)
        self.down = nn.Linear(cfg.ff_hidden, cfg.d_model, bias=False)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x, position, past):
        attention, present = self.attention(self.norm1(x), position, past)
        x = x + attention
        h = self.norm2(x)
        return x + self.drop(self.down(F.silu(self.gate(h))*self.up(h))), present


class AudioAR(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.embeddings = nn.ModuleList([nn.Embedding(config.vocab_size+1, config.d_model)
                                         for _ in range(config.n_codebooks)])
        self.blocks = nn.ModuleList([Block(config) for _ in range(config.n_layers)])
        self.norm = RMSNorm(config.d_model)
        self.heads = nn.ModuleList([nn.Linear(config.d_model, config.vocab_size, bias=False)
                                    for _ in range(config.n_codebooks)])
        self.drop = nn.Dropout(config.dropout)
        if config.time_conditioning:
            from .conditioning import N_ELAPSED, N_REMAINING
            self.elapsed_embedding = nn.Embedding(N_ELAPSED, config.d_model)
            self.remaining_embedding = nn.Embedding(N_REMAINING, config.d_model)
        self.apply(self._initialize)
        for block in self.blocks:
            nn.init.normal_(block.attention.out.weight, std=0.02/math.sqrt(2*config.n_layers))
            nn.init.normal_(block.down.weight, std=0.02/math.sqrt(2*config.n_layers))

    @staticmethod
    def _initialize(module):
        if isinstance(module, (nn.Embedding, nn.Linear)):
            nn.init.normal_(module.weight, std=0.02)

    def forward(self, tokens: torch.Tensor, cache: KVCache | None = None, *, use_cache=False,
                input_bias: torch.Tensor | None = None, time_buckets=None):
        """time_buckets: (elapsed, remaining) int64 [batch, steps], required exactly
        when the model was built with time conditioning."""
        if tokens.ndim != 3 or tokens.size(-1) != self.config.n_codebooks or tokens.dtype != torch.long:
            raise ValueError('Delayed tokens must be int64 [batch, steps, codebooks]')
        position = cache.position if cache else 0
        if tokens.size(1) <= 0 or position + tokens.size(1) > self.config.max_seq_len:
            raise ValueError('Input exceeds checkpoint context or is empty')
        if cache and (len(cache.layers) != len(self.blocks) or any(k.size(2) != position or v.shape != k.shape
                                                                                for k, v in cache.layers)):
            raise ValueError('Malformed KV cache')
        x = sum(e(tokens[:, :, i]) for i, e in enumerate(self.embeddings)) / math.sqrt(self.config.n_codebooks)
        if input_bias is not None:
            if input_bias.shape != x.shape or not bool(torch.isfinite(input_bias).all()):
                raise ValueError('Input conditioning must be finite [batch, steps, width]')
            x = x + input_bias
        if self.config.time_conditioning:
            if time_buckets is None:
                raise ValueError('This model is time-conditioned; time_buckets are required')
            elapsed, remaining = time_buckets
            if elapsed.shape != tokens.shape[:2] or remaining.shape != tokens.shape[:2]:
                raise ValueError('time_buckets must be [batch, steps]')
            x = x + self.elapsed_embedding(elapsed) + self.remaining_embedding(remaining)
        elif time_buckets is not None:
            raise ValueError('time_buckets given to a model without time conditioning')
        x = self.drop(x)
        present = []
        for i, block in enumerate(self.blocks):
            x, kv = block(x, position, cache.layers[i] if cache else None)
            if use_cache:
                present.append(kv)
        logits = torch.stack([head(self.norm(x)) for head in self.heads], 2)
        return (logits, KVCache(present, position+tokens.size(1))) if use_cache else logits
