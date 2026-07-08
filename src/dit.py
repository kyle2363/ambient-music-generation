"""
dit.py — DiT (Diffusion Transformer) for latent audio generation.

Bidirectional GQA Transformer with AdaLN-zero modulation (DiT-2 style),
trained as an ε-prediction denoiser over a Karras σ schedule.

Reuses RMSNorm, RotaryEmbedding, and FeedForward (SwiGLU) from model.py.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .model import RMSNorm, RotaryEmbedding, FeedForward


@dataclass
class DiTConfig:
    latent_dim: int = 512          # AE latent dimension (auto-detected from checkpoint)
    d_model: int = 1024            # transformer width (matches typical AE latent_dim)
    n_heads: int = 16
    n_kv_heads: int = 8            # GQA ratio = 2:1 (divides n_heads evenly)
    n_layers: int = 12
    d_ff: int = 4096               # SwiGLU hidden = int(2/3 * 4096) = 2730
    dropout: float = 0.05
    max_seq_len: int = 8192
    rope_theta: float = 10000.0
    sigma_min: float = 0.002
    sigma_max: float = 80.0
    sigma_loc: float = -1.4        # LogNormal mean for train σ
    sigma_scale: float = 1.0       # LogNormal scale


# ---------------------------------------------------------------------------
#  Timestep embedding — EDM-style (log σ / 4)
# ---------------------------------------------------------------------------

class TimestepEmbedding(nn.Module):
    """Sinusoidal embedding of noise level σ, followed by an MLP."""

    def __init__(self, dim: int, max_period: float = 10000.0):
        super().__init__()
        self.dim = dim
        self.max_period = max_period
        half = dim // 2
        self.register_buffer("freqs", 1.0 / (max_period ** (torch.arange(half).float() / half)))
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim, bias=True),
            nn.SiLU(),
            nn.Linear(dim, dim, bias=True),
        )

    def forward(self, sigma: torch.Tensor) -> torch.Tensor:
        # sigma: [B] — noise level per sample
        t = sigma.log() / 4.0                              # c_noise(σ)
        args = t.unsqueeze(-1) * self.freqs.unsqueeze(0)  # [B, half]
        emb = torch.cat([args.sin(), args.cos()], dim=-1)  # [B, dim]
        return self.mlp(emb)


# ---------------------------------------------------------------------------
#  Bidirectional self-attention (no KV-cache, non-causal)
# ---------------------------------------------------------------------------

class SelfAttention(nn.Module):
    """GQA self-attention with RoPE, no KV-cache, bidirectional mask."""

    def __init__(self, d_model: int, n_heads: int, n_kv_heads: int, dropout: float):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = d_model // n_heads
        self.n_rep = n_heads // n_kv_heads

        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.kv_proj = nn.Linear(d_model, 2 * n_kv_heads * self.head_dim, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=True)
        self.attn_drop = nn.Dropout(dropout)
        self.resid_drop = nn.Dropout(dropout)

    def forward(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> torch.Tensor:
        B, T, C = x.shape

        q = self.q_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        kv = self.kv_proj(x)
        k, v = kv.split(self.n_kv_heads * self.head_dim, dim=-1)
        k = k.view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)

        # RoPE on q and k
        cos_exp = cos.unsqueeze(0).unsqueeze(0)     # [1, 1, T, half]
        sin_exp = sin.unsqueeze(0).unsqueeze(0)
        q = RotaryEmbedding.apply_rope(q, cos_exp, sin_exp)
        k = RotaryEmbedding.apply_rope(k, cos_exp, sin_exp)

        # GQA: repeat kv heads to match q heads
        k = torch.cat([k] * self.n_rep, dim=1)
        v = torch.cat([v] * self.n_rep, dim=1)

        dropout_p = self.attn_drop.p if self.training else 0.0
        out = F.scaled_dot_product_attention(q, k, v, is_causal=False, dropout_p=dropout_p)

        out = out.transpose(1, 2).contiguous().view(B, T, C)
        out = self.resid_drop(self.proj(out))
        return out


# ---------------------------------------------------------------------------
#  DiT Block  —  AdaLN-zero + Self-Attention + FeedForward
# ---------------------------------------------------------------------------

class DiTBlock(nn.Module):
    """Transformer block with AdaLN-zero modulation (DiT-2 style).

    Each block receives a conditional embedding `c` (from the timestep MLP)
    and uses it to predict scale/shift/gate for both attention and feed-forward
    pathways.  All gate weights are zero-initialised so the block starts as
    identity.
    """

    def __init__(self, config: DiTConfig, rope: RotaryEmbedding):
        super().__init__()
        self.rope = rope
        self.d_model = config.d_model

        self.norm1 = RMSNorm(config.d_model)
        self.attn = SelfAttention(config.d_model, config.n_heads, config.n_kv_heads, config.dropout)
        self.norm2 = RMSNorm(config.d_model)
        self.ff = FeedForward(config.d_model, config.d_ff, config.dropout)

        # AdaLN-zero modulation — 6 × d_model outputs (scale1, shift1, gate1,
        # scale2, shift2, gate2)
        self.adaLN = nn.Sequential(
            nn.SiLU(),
            nn.Linear(config.d_model, 6 * config.d_model, bias=True),
        )
        # Zero-init so gates are 0 at init → block = identity
        nn.init.zeros_(self.adaLN[1].weight)
        nn.init.zeros_(self.adaLN[1].bias)

    def forward(
        self, x: torch.Tensor, c: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> torch.Tensor:
        # c: [B, d_model] — conditioning (timestep + metadata embed)
        mod = self.adaLN(c)                                     # [B, 6*d]
        scale1, shift1, gate1, scale2, shift2, gate2 = \
            mod.chunk(6, dim=-1)                                # each [B, d]
        scale1 = scale1.clamp(-10, 10)
        shift1 = shift1.clamp(-10, 10)
        gate1  = gate1.clamp(-10, 10)
        scale2 = scale2.clamp(-10, 10)
        shift2 = shift2.clamp(-10, 10)
        gate2  = gate2.clamp(-10, 10)

        # Attention path with AdaLN
        h = self.norm1(x) * (1 + scale1.unsqueeze(1)) + shift1.unsqueeze(1)
        h = self.attn(h, cos, sin)
        h = h * gate1.unsqueeze(1)
        x = x + h

        # Feed-forward path with AdaLN
        h = self.norm2(x) * (1 + scale2.unsqueeze(1)) + shift2.unsqueeze(1)
        h = self.ff(h)
        h = h * gate2.unsqueeze(1)
        x = x + h

        return x


# ---------------------------------------------------------------------------
#  DiT  —  full diffusion transformer
# ---------------------------------------------------------------------------

class DiT(nn.Module):
    """Diffusion Transformer for latent space denoising (ε-prediction).

    Input ``[B, T, latent_dim]`` → predicted noise ``[B, T, latent_dim]``.
    Operates on normalized latents (unit variance via ``latent_scale``).

    Uses input/output linear projections to bridge between the AE's
    ``latent_dim`` and the transformer's ``d_model``.

    Parameters
    ----------
    config : DiTConfig
        Model hyperparameters.
    """

    def __init__(self, config: DiTConfig):
        super().__init__()
        self.config = config
        self.latent_dim = config.latent_dim
        d = config.d_model

        # Input/output projections (identity if latent_dim == d_model)
        if config.latent_dim != d:
            self.input_proj = nn.Linear(config.latent_dim, d, bias=False)
            self.output_proj = nn.Linear(d, config.latent_dim, bias=False)
        else:
            self.input_proj = nn.Identity()
            self.output_proj = nn.Identity()

        self.rope = RotaryEmbedding(d // config.n_heads,
                                     config.rope_theta, config.max_seq_len)

        # Timestep embedding
        self.t_embed = TimestepEmbedding(d)

        # Main transformer stack
        self.blocks = nn.ModuleList([
            DiTBlock(config, self.rope) for _ in range(config.n_layers)
        ])
        self.norm_f = RMSNorm(d)

    def forward(self, x: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
        """Denoise *x* at noise level *sigma*.

        Parameters
        ----------
        x : [B, T, latent_dim]
            Noisy latent (already normalized by latent_scale).
        sigma : [B] or [B, 1, 1] — noise level.

        Returns
        -------
        eps_pred : [B, T, latent_dim] — predicted noise.
        """
        B, T, _ = x.shape
        d = self.config.d_model

        # Project input to d_model
        x = self.input_proj(x)                                 # [B, T, d]

        # Timestep embedding
        if sigma.dim() == 1:
            sigma = sigma.view(B)
        c = self.t_embed(sigma)                                # [B, d]

        # RoPE
        cos, sin = self.rope(T, x.device)                      # [T, d//n_heads]

        # Blocks
        for block in self.blocks:
            x = block(x, c, cos, sin)

        x = self.norm_f(x)                                     # [B, T, d]
        x = self.output_proj(x)                                # [B, T, latent_dim]
        return x

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())
