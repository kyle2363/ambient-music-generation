"""
model.py — Phase 2: Transformer language model for audio code prediction.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .encode import CODEBOOK_SIZE, LM_N_CODEBOOKS


# ============================================================================
#  Model config
# ============================================================================
@dataclass
class ModelConfig:
    vocab_size: int = CODEBOOK_SIZE + 1
    n_codebooks: int = LM_N_CODEBOOKS
    d_model: int = 512
    n_heads: int = 8
    n_kv_heads: int = 4
    n_layers: int = 8
    d_ff: int = 2048
    dropout: float = 0.1
    max_seq_len: int = 8192
    rope_theta: float = 10000.0
    tie_weights: bool = False


# ============================================================================
#  RMSNorm
# ============================================================================
class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = x.pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
        return x * rms * self.weight


# ============================================================================
#  Rotary Positional Embedding (RoPE)
# ============================================================================
class RotaryEmbedding(nn.Module):
    def __init__(self, dim: int, theta: float = 10000.0, max_seq_len: int = 2048):
        super().__init__()
        inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2).float() / dim))
        pos = torch.arange(max_seq_len).float()
        freqs = torch.outer(pos, inv_freq)
        self.register_buffer("cos_cached", freqs.cos())
        self.register_buffer("sin_cached", freqs.sin())

    def forward(self, seq_len: int, device):
        return self.cos_cached[:seq_len].to(device), self.sin_cached[:seq_len].to(device)

    @staticmethod
    def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        cos = cos.unsqueeze(0).unsqueeze(0)
        sin = sin.unsqueeze(0).unsqueeze(0)
        x1 = x[..., 0::2]
        x2 = x[..., 1::2]
        x_rotated = torch.empty_like(x)
        x_rotated[..., 0::2] = x1 * cos - x2 * sin
        x_rotated[..., 1::2] = x1 * sin + x2 * cos
        return x_rotated


# ============================================================================
#  Causal Self-Attention (GQA)
# ============================================================================
class CausalSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, n_kv_heads: int, dropout: float):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = d_model // n_heads
        self.n_rep = n_heads // n_kv_heads

        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.kv_proj = nn.Linear(d_model, 2 * n_kv_heads * self.head_dim, bias=False)
        self.proj = nn.Linear(d_model, d_model)
        self.attn_drop = nn.Dropout(dropout)
        self.resid_drop = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        rope: "RotaryEmbedding",
        cos, sin,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        B, T, C = x.shape

        q = self.q_proj(x)
        kv = self.kv_proj(x)
        k, v = kv.split(self.n_kv_heads * self.head_dim, dim=-1)

        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)

        dropout_p = self.attn_drop.p if self.training else 0.0

        if past_kv is not None:
            past_k, past_v = past_kv
            cos_new = cos.unsqueeze(0).unsqueeze(0)
            sin_new = sin.unsqueeze(0).unsqueeze(0)
            q = RotaryEmbedding.apply_rope(q, cos_new, sin_new)
            k = RotaryEmbedding.apply_rope(k, cos_new, sin_new)
            k = torch.cat([past_k, k], dim=2)
            v = torch.cat([past_v, v], dim=2)

            k_repeat = torch.cat([k] * self.n_rep, dim=1)
            v_repeat = torch.cat([v] * self.n_rep, dim=1)
            out = F.scaled_dot_product_attention(q, k_repeat, v_repeat, is_causal=False, dropout_p=dropout_p)
        else:
            cos_exp = cos.unsqueeze(0).unsqueeze(0)
            sin_exp = sin.unsqueeze(0).unsqueeze(0)
            q = RotaryEmbedding.apply_rope(q, cos_exp, sin_exp)
            k = RotaryEmbedding.apply_rope(k, cos_exp, sin_exp)

            k_repeat = torch.cat([k] * self.n_rep, dim=1)
            v_repeat = torch.cat([v] * self.n_rep, dim=1)
            out = F.scaled_dot_product_attention(q, k_repeat, v_repeat, is_causal=True, dropout_p=dropout_p)

        out = out.transpose(1, 2).contiguous().view(B, T, C)
        out = self.resid_drop(self.proj(out))
        return out, (k, v)


# ============================================================================
#  Feed-Forward (SwiGLU)
# ============================================================================
class FeedForward(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float):
        super().__init__()
        hidden = int((2 / 3) * d_ff)
        self.w1 = nn.Linear(d_model, hidden, bias=False)
        self.w3 = nn.Linear(d_model, hidden, bias=False)
        self.w2 = nn.Linear(hidden, d_model, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.silu(self.w1(x)) * self.w3(x)
        x = self.drop(x)
        x = self.w2(x)
        x = self.drop(x)
        return x


# ============================================================================
#  Transformer Block (pre-RMSNorm)
# ============================================================================
class TransformerBlock(nn.Module):
    def __init__(self, config: "ModelConfig", rope: "RotaryEmbedding"):
        super().__init__()
        self.norm1 = RMSNorm(config.d_model)
        self.attn = CausalSelfAttention(config.d_model, config.n_heads, config.n_kv_heads, config.dropout)
        self.norm2 = RMSNorm(config.d_model)
        self.ff = FeedForward(config.d_model, config.d_ff, config.dropout)
        self.rope = rope

    def forward(
        self,
        x: torch.Tensor,
        cos, sin,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        attn_out, present_kv = self.attn(self.norm1(x), self.rope, cos, sin, past_kv=past_kv)
        x = x + attn_out
        x = x + self.ff(self.norm2(x))
        return x, present_kv


# ============================================================================
#  Audio Language Model — parallel codebook prediction (no flattening)
# ============================================================================
class AudioLM(nn.Module):
    """Parallel-head transformer.

    Input tokens have shape ``[B, T, n_codebooks]`` (one code per codebook per
    frame). The embeddings of all n_codebooks at a frame are summed (scaled by
    1/sqrt(n_codebooks)) to form the per-frame transformer input.

    Output logits have shape ``[B, T, n_codebooks, vocab_size]``: one
    distribution per codebook per frame, predicted from the previous frames.

    For backward-compatibility a 2-D input ``[B, T]`` is treated as a single
    codebook (``n_codebooks = 1`` input slot) and produces a 4-D output.
    """

    def __init__(self, config: "ModelConfig"):
        super().__init__()
        self.config = config
        self.n_codebooks = config.n_codebooks
        self.rope = RotaryEmbedding(config.d_model // config.n_heads,
                                     config.rope_theta, config.max_seq_len)
        self.token_emb = nn.Embedding(config.vocab_size, config.d_model)
        self.drop = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList([
            TransformerBlock(config, self.rope) for _ in range(config.n_layers)
        ])
        self.ln_f = RMSNorm(config.d_model)
        # One head per codebook — predicts the next frame's code for that book.
        self.lm_heads = nn.ModuleList([
            nn.Linear(config.d_model, config.vocab_size, bias=False)
            for _ in range(self.n_codebooks)
        ])
        if config.tie_weights:
            for h in self.lm_heads:
                h.weight = self.token_emb.weight

    def forward(
        self,
        tokens: torch.Tensor,
        past_kvs: list | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, list]:
        if tokens.dim() == 2:
            tokens = tokens.unsqueeze(-1)  # [B, T, 1]
        x = self.token_emb(tokens)           # [B, T, n_q, d_model]
        # Sum across codebooks, scaled to keep magnitude stable as n_q grows.
        x = x.sum(dim=-2) / math.sqrt(self.n_codebooks)
        x = self.drop(x)

        if past_kvs is not None:
            past_len = 0
            if len(past_kvs) > 0 and past_kvs[0] is not None:
                past_len = past_kvs[0][0].size(2)
            T_new = tokens.size(1)
            cos_full, sin_full = self.rope(past_len + T_new, x.device)
            cos = cos_full[past_len:past_len + T_new]
            sin = sin_full[past_len:past_len + T_new]
            present_kvs = []
            for i, block in enumerate(self.blocks):
                pk = past_kvs[i] if i < len(past_kvs) else None
                x, pk_out = block(x, cos, sin, past_kv=pk)
                present_kvs.append(pk_out)
            x = self.ln_f(x)
            logits = torch.stack([head(x) for head in self.lm_heads], dim=2)
            return logits, present_kvs

        cos, sin = self.rope(tokens.size(1), x.device)
        for block in self.blocks:
            x, _ = block(x, cos, sin, past_kv=None)
        x = self.ln_f(x)
        logits = torch.stack([head(x) for head in self.lm_heads], dim=2)
        return logits

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


# ============================================================================
#  Loss function
# ============================================================================
def lm_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    ignore_index: int = -100,
    label_smoothing: float = 0.1,
) -> torch.Tensor:
    """Cross-entropy over parallel-head logits.

    logits:  [B, T, n_q, vocab]
    targets: [B, T, n_q]      (int64; pad positions = ignore_index)
    """
    loss = F.cross_entropy(
        logits.reshape(-1, logits.size(-1)),
        targets.reshape(-1),
        ignore_index=ignore_index,
        label_smoothing=label_smoothing,
    )
    return loss
