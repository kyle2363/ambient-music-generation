"""
latent_ae.py — Latent Autoencoder for DAC code sequences.

Maps [B, T, 4] discrete DAC tokens → continuous latent [B, T/2, 1024]
→ reconstructed [B, T, 4, vocab] logits.  2× temporal compression.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .encode import CODEBOOK_SIZE, LM_N_CODEBOOKS


@dataclass
class LatentAEConfig:
    vocab_size: int = CODEBOOK_SIZE + 1   # 1025  (1024 codes + 1 BOS/PAD)
    n_codebooks: int = LM_N_CODEBOOKS     # 4
    d_model: int = 1280
    latent_dim: int = 1024
    downsample: int = 2                   # 2× temporal compression
    kl_beta: float = 1e-4
    dropout: float = 0.05
    n_blocks: int = 2                      # number of ResBlocks per encoder/decoder side


# ---------------------------------------------------------------------------
#  Normalisation for 1-D convolutions — RMSNorm over the channel axis
# ---------------------------------------------------------------------------

class ConvRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = x.pow(2).mean(dim=1, keepdim=True).add(self.eps).rsqrt()
        return x * rms * self.weight.view(1, -1, 1)


# ---------------------------------------------------------------------------
#  ResBlock (pre-norm, 1-D conv)
# ---------------------------------------------------------------------------

class ResBlock1D(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        self.norm = ConvRMSNorm(d_model)
        self.conv1 = nn.Conv1d(d_model, d_model, 3, padding=1, bias=False)
        self.conv2 = nn.Conv1d(d_model, d_model, 3, padding=1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.norm(x)
        x = F.silu(self.conv1(x))
        x = self.conv2(x)
        return x + residual


# ---------------------------------------------------------------------------
#  Down / Up blocks (each 2× temporal scale change)
# ---------------------------------------------------------------------------

class DownsampleBlock(nn.Module):
    def __init__(self, d_model: int, stride: int = 2):
        super().__init__()
        self.block = ResBlock1D(d_model)
        self.down = nn.Conv1d(d_model, d_model, 3, stride=stride, padding=1, bias=False) if stride > 1 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.block(x)
        x = self.down(x)
        return x


class UpsampleBlock(nn.Module):
    def __init__(self, d_model: int, stride: int = 2):
        super().__init__()
        if stride > 1:
            self.up = nn.ConvTranspose1d(d_model, d_model, 4, stride=stride, padding=1, bias=False)
        else:
            self.up = nn.Identity()
        self.block = ResBlock1D(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        x = self.block(x)
        return x


# ---------------------------------------------------------------------------
#  Latent Autoencoder
# ---------------------------------------------------------------------------

class LatentAE(nn.Module):
    """Discrete-token autoencoder with configurable temporal compression.

    Parameters
    ----------
    config : LatentAEConfig

    Forward
    -------
    tokens : [B, T, n_q]   long
        Returns
        -------
        logits : [B, T, n_q, vocab_size]
        mu : [B, T', latent_dim]
        logvar : [B, T', latent_dim]
        where T' ≈ T / downsample
    """

    def __init__(self, config: LatentAEConfig):
        super().__init__()
        self.config = config
        self.n_codebooks = config.n_codebooks
        self.vocab_size = config.vocab_size

        # --- Shared token embedding ---
        self.token_emb = nn.Embedding(config.vocab_size, config.d_model)

        # --- Encoder ---
        n_down = int(math.log2(config.downsample))
        enc_strides = [2] * n_down + [1] * (config.n_blocks - n_down)
        self.enc_blocks = nn.ModuleList([
            DownsampleBlock(config.d_model, stride=s) for s in enc_strides
        ])
        self.enc_norm = ConvRMSNorm(config.d_model)
        self.latent_proj = nn.Linear(config.d_model, 2 * config.latent_dim)

        # --- Decoder ---
        self.latent_unproj = nn.Linear(config.latent_dim, config.d_model)
        dec_strides = [1] * (config.n_blocks - n_down) + [2] * n_down
        self.dec_blocks = nn.ModuleList([
            UpsampleBlock(config.d_model, stride=s) for s in dec_strides
        ])
        self.dec_norm = ConvRMSNorm(config.d_model)
        self.heads = nn.ModuleList([
            nn.Linear(config.d_model, config.vocab_size, bias=False)
            for _ in range(config.n_codebooks)
        ])

    # -------------------------------------------------------------------
    #  Encode  —  discrete tokens  →  latent mu, logvar, sample
    # -------------------------------------------------------------------

    def encode(
        self, tokens: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, n_q = tokens.shape
        x = self.token_emb(tokens)                     # [B, T, n_q, d]
        x = x.sum(dim=-2) / math.sqrt(n_q)            # [B, T, d]
        x = x.transpose(1, 2)                           # [B, d, T]

        for block in self.enc_blocks:
            x = block(x)                                # [B, d, T/downsample]

        x = self.enc_norm(x).transpose(1, 2)           # [B, T/downsample, d]
        stats = self.latent_proj(x)                     # [B, T/downsample, 2*latent_dim]
        mu, logvar = stats.chunk(2, dim=-1)

        # Reparameterise
        std = (0.5 * logvar).exp()
        eps = torch.randn_like(std)
        z = mu + eps * std
        return mu, logvar, z

    # -------------------------------------------------------------------
    #  Decode  —  latent  →  discrete logits
    # -------------------------------------------------------------------

    def decode(self, z: torch.Tensor, T_target: int | None = None) -> torch.Tensor:
        x = self.latent_unproj(z)                       # [B, T/downsample, d]
        x = x.transpose(1, 2)                           # [B, d, T/downsample]

        for block in self.dec_blocks:
            x = block(x)                                # [B, d, T]

        x = self.dec_norm(x).transpose(1, 2)           # [B, T, d]

        if T_target is not None:
            x = x[:, :T_target]

        logits = torch.stack([
            h(x) for h in self.heads
        ], dim=2)                                       # [B, T, n_q, vocab]
        return logits

    # -------------------------------------------------------------------
    #  Full forward
    # -------------------------------------------------------------------

    def forward(
        self, tokens: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar, z = self.encode(tokens)
        T = tokens.size(1)
        logits = self.decode(z, T_target=T)
        return logits, mu, logvar

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


# ---------------------------------------------------------------------------
#  Loss
# ---------------------------------------------------------------------------

def ae_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    mu: torch.Tensor,
    logvar: torch.Tensor,
    kl_beta: float = 1e-4,
    ignore_index: int = CODEBOOK_SIZE,
    label_smoothing: float = 0.05,
    codebook_weights: tuple | list | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Combined cross-entropy + KL loss for the latent autoencoder.

    Parameters
    ----------
    logits : [B, T, n_q, vocab]
    targets : [B, T, n_q]   (pad positions = ignore_index)
    mu : [B, T', latent_dim]
    logvar : [B, T', latent_dim]
    codebook_weights : length-n_q tuple/list of per-codebook CE weights (default: equal)

    Returns
    -------
    total_loss, ce_loss, kl_loss  (all scalars)
    """
    n_q = logits.size(2)
    ce_total = 0.0
    for k in range(n_q):
        ce = F.cross_entropy(
            logits[:, :, k].reshape(-1, logits.size(-1)),
            targets[:, :, k].reshape(-1),
            ignore_index=ignore_index,
            label_smoothing=label_smoothing,
        )
        w = codebook_weights[k] if codebook_weights is not None else 1.0
        ce_total = ce_total + w * ce
    ce_loss = ce_total / n_q

    # KL (Gaussian prior)
    kl_per_pos = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp())
    kl_loss = kl_per_pos.sum(dim=-1).mean()

    total = ce_loss + kl_beta * kl_loss
    return total, ce_loss, kl_loss
