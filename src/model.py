"""
model.py — Phase 2: Transformer language model for audio code prediction.

============================================================================
  HOW TO USE THIS FILE
============================================================================
This is a SKELETON. Every function/class body is a `raise NotImplementedError`
followed by a detailed IMPLEMENTATION GUIDE in a triple-quoted block.
Read the guide, delete the `raise` line, and write your own code where the
guide says "YOUR CODE HERE".

Goal: a GPT-style Transformer decoder that learns next-token prediction
over EnCodec codes (flattened via the delay pattern). Unconditional — no
text conditioning.

Architecture (target ~40-80M params):
    - Vocab: CODEBOOK_SIZE (1024) + 1 for pad/bos token
    - d_model: 512
    - n_heads: 8
    - n_layers: 8
    - RoPE positional encoding (no learned positional embedding)
    - Causal self-attention
    - GeLU activation, pre-LayerNorm
    - Dropout 0.1

Run the test:
    .\\.venv\\Scripts\\python.exe -m pytest tests/test_model.py -s
============================================================================
"""

from __future__ import annotations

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
    """Configuration for the Transformer LM.

    ------------------------------------------------------------------
    IMPLEMENTATION GUIDE
    ------------------------------------------------------------------
    Use a dataclass (from dataclasses import dataclass) with these fields:

    vocab_size : int    = CODEBOOK_SIZE + 1   # 1024 codes + 1 pad/bos token
    n_codebooks: int    = LM_N_CODEBOOKS      # 4
    d_model    : int    = 512
    n_heads    : int    = 8
    n_layers   : int    = 8
    d_ff       : int    = 2048                # feed-forward inner dim (4x d_model)
    dropout    : float  = 0.1
    max_seq_len: int    = 4096                # max context (3012 flat tokens for 10s @ n_q=4)
    rope_theta : float  = 10000.0             # RoPE base frequency

    Why these values:
    - d_model=512, 8 layers, 8 heads is ~50M params — fits on 16GB VRAM
      with batch 8 + bf16 + grad accumulation for 753-token sequences.
    - RoPE (rotary positional embedding) lets us change clip length later
      without retraining. theta=10000 is the standard base.
    - vocab_size adds +1 for a special BOS/PAD token (id = CODEBOOK_SIZE).
      The delay-pattern pad positions use this token.
    """
    vocab_size: int = CODEBOOK_SIZE + 1
    n_codebooks: int = LM_N_CODEBOOKS
    d_model: int = 512
    n_heads: int = 8
    n_layers: int = 8
    d_ff: int = 2048
    dropout: float = 0.1
    max_seq_len: int = 4096
    rope_theta: float = 10000.0


# ============================================================================
#  Rotary Positional Embedding (RoPE)
# ============================================================================
class RotaryEmbedding(nn.Module):
    """Rotary positional embedding (RoPE) for rotational attention.

    RoPE rotates the query/key vectors in 2-D subspaces by an angle that
    depends on position, achieving relative positional encoding without
    learned parameters.

    ------------------------------------------------------------------
    IMPLEMENTATION GUIDE
    ------------------------------------------------------------------
    1. __init__(self, dim: int, theta: float = 10000.0, max_seq_len: int = 2048):
         - dim: the head dimension (d_model // n_heads), must be EVEN.
         - Precompute inverse frequencies:
             inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2).float() / dim))
           Shape: [dim // 2]
         - Precompute the cos/sin tables for positions 0..max_seq_len-1:
             pos = torch.arange(max_seq_len).float()
             freqs = torch.outer(pos, inv_freq)          # [max_seq_len, dim//2]
             self.cos_cached = freqs.cos()               # [max_seq_len, dim//2]
             self.sin_cached = freqs.sin()               # [max_seq_len, dim//2]
         - Register as buffers (not parameters): register_buffer

    2. forward(self, seq_len: int, device) -> (cos, sin):
         - Return cos_cached[:seq_len], sin_cached[:seq_len] moved to device.
         - These will be used by apply_rope() to rotate queries and keys.

    3. apply_rope(x, cos, sin):
         - x shape: [B, n_heads, T, head_dim]
         - Split x into pairs: x1 = x[..., 0::2], x2 = x[..., 1::2]
         - Rotate:  x_rotated[..., 0::2] = x1 * cos - x2 * sin
                    x_rotated[..., 1::2] = x1 * sin + x2 * cos
         - Return x_rotated (same shape as x).

    Tip: A simpler implementation that works identically:
         - Treat x as complex numbers: x_complex = torch.view_as_complex(x.reshape(..., -1, 2))
         - freqs = torch.cat([freqs, freqs], dim=-1)  # [T, head_dim]
         - rotate: x_complex * torch.exp(1j * freqs)
         - Convert back with view_as_real and reshape.
    """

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
#  Causal Self-Attention
# ============================================================================
class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention with RoPE.

    ------------------------------------------------------------------
    IMPLEMENTATION GUIDE
    ------------------------------------------------------------------
    __init__(self, d_model: int, n_heads: int, dropout: float):
      1. assert d_model % n_heads == 0
      2. self.n_heads = n_heads
      3. self.head_dim = d_model // n_heads
      4. self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
         (fused QKV projection — common in GPT implementations)
      5. self.proj = nn.Linear(d_model, d_model)
      6. self.attn_drop = nn.Dropout(dropout)
      7. self.resid_drop = nn.Dropout(dropout)

    forward(self, x: torch.Tensor, rope: RotaryEmbedding, cos, sin) -> torch.Tensor:
      1. B, T, C = x.shape
      2. qkv = self.qkv(x)                          # [B, T, 3*C]
         q, k, v = qkv.split(C, dim=-1)             # each [B, T, C]
      3. Reshape to heads:
         q = q.view(B, T, n_heads, head_dim).transpose(1, 2)  # [B, n_h, T, hd]
         k = k.view(B, T, n_heads, head_dim).transpose(1, 2)
         v = v.view(B, T, n_heads, head_dim).transpose(1, 2)
      4. Apply RoPE to q and k:
         q = RotaryEmbedding.apply_rope(q, cos, sin)
         k = RotaryEmbedding.apply_rope(k, cos, sin)
      5. Compute attention:
         att = (q @ k.transpose(-2, -1)) / math.sqrt(head_dim)  # [B, n_h, T, T]
      6. Causal mask:
         mask = torch.tril(torch.ones(T, T, dtype=torch.bool))
         att = att.masked_fill(~mask, float('-inf'))
      7. att = F.softmax(att, dim=-1)
         att = self.attn_drop(att)
      8. out = att @ v                               # [B, n_h, T, hd]
         out = out.transpose(1, 2).contiguous().view(B, T, C)
      9. out = self.resid_drop(self.proj(out))
      10. Return out.

    Alternative: use F.scaled_dot_product_attention with is_causal=True
    for a 2x speedup (Flash Attention path). But apply RoPE before passing
    q and k. Good optimization for later.
    """

    def __init__(self, d_model: int, n_heads: int, dropout: float):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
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
        qkv = self.qkv(x)
        q, k, v = qkv.split(C, dim=-1)
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        dropout_p = self.attn_drop.p if self.training else 0.0

        if past_kv is not None:
            past_k, past_v = past_kv
            cos_new = cos.unsqueeze(0).unsqueeze(0)
            sin_new = sin.unsqueeze(0).unsqueeze(0)
            q = RotaryEmbedding.apply_rope(q, cos_new, sin_new)
            k = RotaryEmbedding.apply_rope(k, cos_new, sin_new)
            k = torch.cat([past_k, k], dim=2)
            v = torch.cat([past_v, v], dim=2)
            out = F.scaled_dot_product_attention(q, k, v, is_causal=False, dropout_p=dropout_p)
        else:
            cos_exp = cos.unsqueeze(0).unsqueeze(0)
            sin_exp = sin.unsqueeze(0).unsqueeze(0)
            q = RotaryEmbedding.apply_rope(q, cos_exp, sin_exp)
            k = RotaryEmbedding.apply_rope(k, cos_exp, sin_exp)
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=dropout_p)

        out = out.transpose(1, 2).contiguous().view(B, T, C)
        out = self.resid_drop(self.proj(out))
        return out, (k, v)


# ============================================================================
#  Feed-Forward (MLP) block
# ============================================================================
class FeedForward(nn.Module):
    """Position-wise feed-forward network (GeLU + dropout).

    ------------------------------------------------------------------
    IMPLEMENTATION GUIDE
    ------------------------------------------------------------------
    __init__(self, d_model: int, d_ff: int, dropout: float):
      1. self.fc1 = nn.Linear(d_model, d_ff)
      2. self.fc2 = nn.Linear(d_ff, d_model)
      3. self.drop = nn.Dropout(dropout)
      4. Use nn.GELU() as the activation.

    forward(self, x) -> torch.Tensor:
      1. x = self.fc1(x)
      2. x = nn.GELU()(x)
      3. x = self.drop(x)
      4. x = self.fc2(x)
      5. x = self.drop(x)
      6. Return x.

    This is the standard 2-layer MLP. d_ff = 4 * d_model is typical.
    """

    def __init__(self, d_model: int, d_ff: int, dropout: float):
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)
        self.drop = nn.Dropout(dropout)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x



# ============================================================================
#  Transformer Block (pre-LayerNorm)
# ============================================================================
class TransformerBlock(nn.Module):
    """One Transformer decoder block: pre-LN + attention + residual, then
    pre-LN + MLP + residual.

    ------------------------------------------------------------------
    IMPLEMENTATION GUIDE
    ------------------------------------------------------------------
    __init__(self, config: ModelConfig, rope: RotaryEmbedding):
      1. self.ln1 = nn.LayerNorm(config.d_model)
      2. self.attn = CausalSelfAttention(config.d_model, config.n_heads, config.dropout)
      3. self.ln2 = nn.LayerNorm(config.d_model)
      4. self.ff = FeedForward(config.d_model, config.d_ff, config.dropout)
      5. self.rope = rope  (shared across all blocks — same positions)

    forward(self, x, cos, sin) -> torch.Tensor:
      1. x = x + self.attn(self.ln1(x), self.rope, cos, sin)   # pre-LN + residual
      2. x = x + self.ff(self.ln2(x))                          # pre-LN + residual
      3. Return x.

    Pre-LayerNorm is standard for stability when training small models
    from scratch (post-LN can be unstable without warmup).
    """

    def __init__(self, config: "ModelConfig", rope: "RotaryEmbedding"):
        super().__init__()
        self.ln1 = nn.LayerNorm(config.d_model)
        self.attn = CausalSelfAttention(config.d_model, config.n_heads, config.dropout)
        self.ln2 = nn.LayerNorm(config.d_model)
        self.ff = FeedForward(config.d_model, config.d_ff, config.dropout)
        self.rope = rope

    def forward(
        self,
        x: torch.Tensor,
        cos, sin,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        attn_out, present_kv = self.attn(self.ln1(x), self.rope, cos, sin, past_kv=past_kv)
        x = x + attn_out
        x = x + self.ff(self.ln2(x))
        return x, present_kv


# ============================================================================
#  Audio Language Model
# ============================================================================
class AudioLM(nn.Module):
    """GPT-style Transformer decoder for EnCodec code prediction.

    ------------------------------------------------------------------
    IMPLEMENTATION GUIDE
    ------------------------------------------------------------------
    __init__(self, config: ModelConfig):
      1. self.config = config
      2. self.rope = RotaryEmbedding(config.d_model // config.n_heads,
                                      config.rope_theta, config.max_seq_len)
      3. self.token_emb = nn.Embedding(config.vocab_size, config.d_model)
      4. self.drop = nn.Dropout(config.dropout)
      5. self.blocks = nn.ModuleList([
             TransformerBlock(config, self.rope) for _ in range(config.n_layers)
         ])
      6. self.ln_f = nn.LayerNorm(config.d_model)
      7. self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
         (Optionally tie weights: self.lm_head.weight = self.token_emb.weight
          — saves params and often helps small models. Try both.)

    forward(self, tokens: torch.Tensor) -> torch.Tensor:
      1. tokens: [B, T] long
      2. x = self.token_emb(tokens)                  # [B, T, d_model]
      3. x = self.drop(x)
      4. cos, sin = self.rope(T, x.device)
      5. for block in self.blocks: x = block(x, cos, sin)
      6. x = self.ln_f(x)
      7. logits = self.lm_head(x)                    # [B, T, vocab_size]
      8. Return logits.

    num_params(self) -> int:
      Return sum(p.numel() for p in self.parameters()).

    Causal mask: NOT needed explicitly if CausalSelfAttention builds its
    own causal mask. The model is causal because the attention is causal.

    BOS/PAD token: The special token id (CODEBOOK_SIZE) is used as both BOS
    (prepended) and PAD (for delay-pattern padding positions). During
    training the model learns to predict the first real code from BOS.
    """

    def __init__(self, config: "ModelConfig"):
        super().__init__()
        self.config = config
        self.rope = RotaryEmbedding(config.d_model // config.n_heads,
                                     config.rope_theta, config.max_seq_len)
        self.token_emb = nn.Embedding(config.vocab_size, config.d_model)
        self.drop = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList([
            TransformerBlock(config, self.rope) for _ in range(config.n_layers)
        ])
        self.ln_f = nn.LayerNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

    def forward(
        self,
        tokens: torch.Tensor,
        past_kvs: list | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, list]:
        x = self.token_emb(tokens)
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
            logits = self.lm_head(x)
            return logits, present_kvs

        cos, sin = self.rope(tokens.size(1), x.device)
        for block in self.blocks:
            x, _ = block(x, cos, sin, past_kv=None)
        x = self.ln_f(x)
        logits = self.lm_head(x)
        return logits

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


# ============================================================================
#  Loss function
# ============================================================================
def lm_loss(logits: torch.Tensor, targets: torch.Tensor, ignore_index: int = -100) -> torch.Tensor:
    """Standard cross-entropy loss for next-token prediction.

    Parameters
    ----------
    logits : torch.Tensor  shape [B, T, vocab_size]
    targets: torch.Tensor  shape [B, T]  dtype long
    ignore_index : int
        Token id to ignore in the loss (e.g. pad positions). Default -100.

    ------------------------------------------------------------------
    IMPLEMENTATION GUIDE
    ------------------------------------------------------------------
    1. Shift: in next-token prediction, logits at position t predict token
       at position t+1. So:
         logits = logits[:, :-1, :]        # [B, T-1, vocab]
         targets = targets[:, 1:]          # [B, T-1]
       (Skip this if the caller already shifted.)
       Actually: the standard GPT convention is that logits[t] already
       represents the prediction for token[t+1] (the model sees tokens[:t+1]
       and predicts tokens[t+1]). But our forward returns logits aligned with
       input positions. The trainer should pass tokens and shifted targets.
       To keep it flexible, just compute CE over all positions:
    2. loss = F.cross_entropy(
         logits.reshape(-1, logits.size(-1)),   # [B*T, vocab]
         targets.reshape(-1),                    # [B*T]
         ignore_index=ignore_index,
         label_smoothing=0.1,                    # matches architecture.md
       )
    3. Return loss (scalar tensor).

    label_smoothing=0.1 is recommended in the architecture doc to regularize
    a small model on a small dataset and avoid memorizing songs.
    """
    loss = F.cross_entropy(
         logits.reshape(-1, logits.size(-1)),   # [B*T, vocab]
         targets.reshape(-1),                    # [B*T]
         ignore_index=ignore_index,
         label_smoothing=0.1,                    # matches architecture.md
       )
    return loss
