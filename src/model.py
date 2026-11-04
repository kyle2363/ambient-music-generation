"""
model.py — Phase 2: Transformer language model for audio code prediction.
Delay-pattern single-token LM (MusicGen-style).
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
    d_model: int = 768
    n_heads: int = 12
    n_kv_heads: int = 6
    n_layers: int = 10
    d_ff: int = 6144
    dropout: float = 0.05
    max_seq_len: int = 8192
    rope_theta: float = 10000.0
    tie_weights: bool = False
    num_artists: int = 1
    use_melody_head: bool = True
    use_code_cond: bool = True

    @staticmethod
    def small() -> "ModelConfig":
        return ModelConfig(
            vocab_size=1025,
            n_codebooks=4,
            d_model=64,
            n_heads=4,
            n_kv_heads=4,
            n_layers=2,
            d_ff=256,
            dropout=0.0,
            max_seq_len=512,
            use_melody_head=False,
        )


def infer_model_config_from_sd(sd: dict) -> dict:
    """Infer d_model, n_heads, n_kv_heads, n_layers, d_ff, n_codebooks,
    and num_artists from a checkpoint state dict.

    This allows loading checkpoints whose config differs from the current
    code defaults (e.g. old d_ff=2816 checkpoints loaded with new d_ff=6144).
    """
    kwargs: dict = {}
    # d_model from token_emb or lm_head
    for key in ("token_emb.weight", "lm_head.weight"):
        if key in sd:
            kwargs["d_model"] = sd[key].shape[-1]
            break
    # d_ff from first feed-forward layer
    for key in sd:
        if key.endswith("ff.w1.weight"):
            hidden = sd[key].shape[0]
            d_ff_guess = int(hidden * 3 / 2)
            if int((2 / 3) * d_ff_guess) != hidden:
                d_ff_guess = int(hidden * 3 / 2) + 1
            if int((2 / 3) * d_ff_guess) != hidden:
                d_ff_guess = int(hidden * 3 / 2) - 1
            kwargs["d_ff"] = d_ff_guess
            break
    # n_heads + n_kv_heads from kv_proj + rope.inv_freq to validate head_dim
    d_model = kwargs.get("d_model", 768)
    # Determine actual head_dim from rope.inv_freq if available
    actual_head_dim = None
    for key in ("rope.inv_freq", *(f"blocks.{i}.rope.inv_freq" for i in range(20))):
        if key in sd:
            actual_head_dim = sd[key].shape[0] * 2
            break
    for key in sd:
        if key.endswith("attn.kv_proj.weight"):
            kv_dim = sd[key].shape[0]
            candidates = [12, 16, 8, 24, 6, 10, 20, 4, 2, 32]
            for nh in candidates:
                if d_model % nh != 0:
                    continue
                hd = d_model // nh
                if actual_head_dim is not None and hd != actual_head_dim:
                    continue
                if kv_dim % (2 * hd) != 0:
                    continue
                n_kv = kv_dim // (2 * hd)
                if nh % n_kv == 0:
                    kwargs["n_heads"] = nh
                    kwargs["n_kv_heads"] = n_kv
                    break
            # If no match found via head_dim, fall back to original logic
            if "n_heads" not in kwargs and actual_head_dim is None:
                for nh in candidates:
                    if d_model % nh != 0:
                        continue
                    hd = d_model // nh
                    if kv_dim % (2 * hd) != 0:
                        continue
                    n_kv = kv_dim // (2 * hd)
                    if nh % n_kv == 0:
                        kwargs["n_heads"] = nh
                        kwargs["n_kv_heads"] = n_kv
                        break
            break
    # n_codebooks from delay_emb or token_emb count
    if "delay_emb.weight" in sd:
        kwargs["n_codebooks"] = sd["delay_emb.weight"].shape[0]
    else:
        n_cb = max(int(k.split(".")[1]) for k in sd
                   if k.startswith("token_emb.")) + 1
        kwargs["n_codebooks"] = n_cb
    # n_layers from layer count (supports both "layers.N" and "blocks.N" prefixes)
    layer_indices = set()
    for key in sd:
        if "." in key:
            parts = key.split(".")
            if len(parts) >= 2 and parts[0] in ("layers", "blocks"):
                try:
                    layer_indices.add(int(parts[1]))
                except ValueError:
                    pass
    if layer_indices:
        kwargs["n_layers"] = max(layer_indices) + 1
    # num_artists from artist_emb
    if "artist_emb.weight" in sd:
        kwargs["num_artists"] = sd["artist_emb.weight"].shape[0]
    # use_code_cond from code_cond_emb presence
    if "code_cond_emb.0.weight" not in sd:
        kwargs["use_code_cond"] = False
    return kwargs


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
        self.register_buffer("inv_freq", inv_freq)
        self._max_seq_len = max_seq_len
        self._update_cache(max_seq_len)

    def _update_cache(self, seq_len: int):
        pos = torch.arange(seq_len, device=self.inv_freq.device).float()
        freqs = torch.outer(pos, self.inv_freq)
        self.register_buffer("cos_cached", freqs.cos(), persistent=False)
        self.register_buffer("sin_cached", freqs.sin(), persistent=False)

    def forward(self, seq_len: int, device):
        if seq_len > self.cos_cached.size(0):
            self._update_cache(seq_len)
        return self.cos_cached[:seq_len].to(device), self.sin_cached[:seq_len].to(device)

    @staticmethod
    def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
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
            out = F.scaled_dot_product_attention(q, k_repeat, v_repeat, is_causal=False, dropout_p=0.0)
        else:
            cos_exp = cos.unsqueeze(0).unsqueeze(0)
            sin_exp = sin.unsqueeze(0).unsqueeze(0)
            q = RotaryEmbedding.apply_rope(q, cos_exp, sin_exp)
            k = RotaryEmbedding.apply_rope(k, cos_exp, sin_exp)

            k_repeat = torch.cat([k] * self.n_rep, dim=1)
            v_repeat = torch.cat([v] * self.n_rep, dim=1)
            out = F.scaled_dot_product_attention(q, k_repeat, v_repeat, is_causal=True, dropout_p=0.0)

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
#  Audio Language Model — delay-pattern flat token stream
# ============================================================================
class AudioLM(nn.Module):
    """Single-token causal transformer with delay-pattern codebook interleaving.

    Input is a flat 1-D token stream built by ``delay_pattern.build_delay_input``.
    A learned per-slot embedding (``delay_emb``) is added to each position to
    indicate which codebook slot the token belongs to (position % n_codebooks).
    The single LM head predicts the next token in the stream.

    Output is ``[B, T, vocab_size]`` — one distribution per position.
    """

    def __init__(self, config: "ModelConfig"):
        super().__init__()
        self.config = config
        self.n_codebooks = config.n_codebooks
        self.rope = RotaryEmbedding(config.d_model // config.n_heads,
                                     config.rope_theta, config.max_seq_len)
        self.token_emb = nn.Embedding(config.vocab_size, config.d_model)
        self.delay_emb = nn.Embedding(config.n_codebooks, config.d_model)
        self.artist_emb = nn.Embedding(config.num_artists, config.d_model)
        self.drop = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList([
            TransformerBlock(config, self.rope) for _ in range(config.n_layers)
        ])
        self.ln_f = RMSNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        if config.tie_weights:
            self.lm_head.weight = self.token_emb.weight
        if config.n_codebooks > 1 and config.use_code_cond:
            self.code_cond_emb = nn.ModuleList([
                nn.Embedding(config.vocab_size, config.d_model)
                for _ in range(config.n_codebooks - 1)
            ])
        if config.use_melody_head:
            self.melody_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

    # -----------------------------------------------------------------------
    #  Transformer body
    # -----------------------------------------------------------------------
    def body_forward(self, tokens: torch.Tensor,
                     past_kvs: list | None = None,
                     artist_ids: torch.Tensor | None = None,
                     ) -> torch.Tensor | tuple[torch.Tensor, list]:
        """Run transformer body (embed + blocks + ln_f).

        Args:
            tokens: [B, T] flat token IDs.
            past_kvs: optional list of per-block (k, v) tuples for KV-cache.
            artist_ids: optional [B] long tensor of artist IDs for conditioning.

        Returns:
            ``h`` [B, T, d_model] when *past_kvs* is None, or
            ``(h, present_kvs)`` in cached mode.
        """
        if past_kvs is not None:
            past_len = 0
            if len(past_kvs) > 0 and past_kvs[0] is not None:
                past_len = past_kvs[0][0].size(2)
            T_new = tokens.size(1)
            x = self.token_emb(tokens)       # [B, T_new, d_model]
            slot_ids = (past_len + torch.arange(T_new, device=tokens.device)) % self.n_codebooks
            x = x + self.delay_emb(slot_ids)
            if artist_ids is not None:
                x = x + self.artist_emb(artist_ids).unsqueeze(1)
            x = self.drop(x)
            cos_full, sin_full = self.rope(past_len + T_new, x.device)
            cos = cos_full[past_len:past_len + T_new]
            sin = sin_full[past_len:past_len + T_new]
            present_kvs = []
            for i, block in enumerate(self.blocks):
                pk = past_kvs[i] if i < len(past_kvs) else None
                x, pk_out = block(x, cos, sin, past_kv=pk)
                present_kvs.append(pk_out)
            return self.ln_f(x), present_kvs

        x = self.token_emb(tokens)       # [B, T, d_model]
        slot_ids = torch.arange(tokens.size(1), device=tokens.device) % self.n_codebooks
        x = x + self.delay_emb(slot_ids)
        if artist_ids is not None:
            x = x + self.artist_emb(artist_ids).unsqueeze(1)
        x = self.drop(x)
        cos, sin = self.rope(tokens.size(1), x.device)
        for block in self.blocks:
            x, _ = block(x, cos, sin, past_kv=None)
        return self.ln_f(x)

    # -----------------------------------------------------------------------
    #  Full forward (body + lm_head)
    # -----------------------------------------------------------------------
    def forward(self, tokens: torch.Tensor,
                past_kvs: list | None = None,
                artist_ids: torch.Tensor | None = None,
                ) -> torch.Tensor | tuple[torch.Tensor, list]:
        if past_kvs is not None:
            h, present_kvs = self.body_forward(tokens, past_kvs=past_kvs,
                                                artist_ids=artist_ids)
            logits = self.lm_head(h)
            return logits, present_kvs
        h = self.body_forward(tokens, artist_ids=artist_ids)
        logits = self.lm_head(h)
        return logits

    def _add_codebook_cond(self, h: torch.Tensor,
                            input_tokens: torch.Tensor) -> torch.Tensor:
        """Add per-codebook conditioning to hidden states before lm_head.

        For each position p in ``h`` (predicting flat position p+1, slot s):
        if s > 0, sum ``code_cond_emb[j](input_tokens[:, p-j])``
        for j = 0..s-1, divided by sqrt(s).

        Args:
            h: [B, T, d_model] — hidden states from body_forward.
            input_tokens: [B, T] — the tokens fed to body_forward (flat[:, :-1]).

        Returns:
            Conditioned h (clone, not in-place).
        """
        B, T, D = h.shape
        n_q = self.n_codebooks
        if n_q <= 1 or not getattr(self, 'code_cond_emb', None):
            return h
        h_out = h.clone()
        slot_ids = (1 + torch.arange(T, device=h.device)) % n_q
        for k in range(1, n_q):
            src = input_tokens[:, :T - (k - 1)]
            emb = self.code_cond_emb[k - 1](src)
            mask = (slot_ids[k - 1:] >= k).float().view(-1, 1)
            h_out[:, k - 1:] = h_out[:, k - 1:] + emb * mask / (k ** 0.5)
        return h_out

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


# ============================================================================
#  Legacy parallel-head AudioLM (for backward compat with old checkpoints)
# ============================================================================
class _LegacyParallelAudioLM(nn.Module):
    """(Legacy) Parallel-head AudioLM — old design, kept for backward compat.

    Used internally by CoarseToFineAudioLM and old checkpoint loading.
    Input: [B, T, n_q] parallel codes, output: [B, T, n_q, vocab].
    """

    def __init__(self, config: "ModelConfig"):
        super().__init__()
        self.config = config
        self.n_codebooks = config.n_codebooks
        self.rope = RotaryEmbedding(config.d_model // config.n_heads,
                                     config.rope_theta, config.max_seq_len)
        self.token_emb = nn.ModuleList([
            nn.Embedding(config.vocab_size, config.d_model)
            for _ in range(self.n_codebooks)
        ])
        self.drop = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList([
            TransformerBlock(config, self.rope) for _ in range(config.n_layers)
        ])
        self.ln_f = RMSNorm(config.d_model)
        self.lm_heads = nn.ModuleList([
            nn.Linear(config.d_model, config.vocab_size, bias=False)
            for _ in range(self.n_codebooks)
        ])
        if config.tie_weights:
            for k, h in enumerate(self.lm_heads):
                h.weight = self.token_emb[k].weight
        self.code_cond_emb = nn.ModuleList([
            nn.Embedding(config.vocab_size, config.d_model)
            for _ in range(self.n_codebooks - 1)
        ])

    def _embed(self, tokens: torch.Tensor) -> torch.Tensor:
        if tokens.dim() == 2:
            tokens = tokens.unsqueeze(-1)
        x = sum(self.token_emb[k](tokens[..., k])
                for k in range(self.n_codebooks))
        x = x / math.sqrt(self.n_codebooks)
        return x

    def ar_heads(self, h: torch.Tensor,
                 cond_codes: torch.Tensor) -> torch.Tensor:
        logits_list = []
        cond_sum = torch.zeros_like(h)
        cnt = 0
        for k in range(self.n_codebooks):
            if k > 0:
                emb = self.code_cond_emb[k - 1](cond_codes[..., k - 1])
                cond_sum = cond_sum + emb
                cnt += 1
            norm = math.sqrt(max(cnt, 1))
            head_in = h + cond_sum / norm
            logits_k = self.lm_heads[k](head_in)
            logits_list.append(logits_k)
        return torch.stack(logits_list, dim=2)

    def body_forward(self, tokens: torch.Tensor,
                     past_kvs: list | None = None,
                     ) -> torch.Tensor | tuple[torch.Tensor, list]:
        x = self.drop(self._embed(tokens))
        if past_kvs is not None:
            past_len = 0
            if len(past_kvs) > 0 and past_kvs[0] is not None:
                past_len = past_kvs[0][0].size(2)
            T_new = x.size(1)
            cos_full, sin_full = self.rope(past_len + T_new, x.device)
            cos = cos_full[past_len:past_len + T_new]
            sin = sin_full[past_len:past_len + T_new]
            present_kvs = []
            for i, block in enumerate(self.blocks):
                pk = past_kvs[i] if i < len(past_kvs) else None
                x, pk_out = block(x, cos, sin, past_kv=pk)
                present_kvs.append(pk_out)
            return self.ln_f(x), present_kvs
        cos, sin = self.rope(x.size(1), x.device)
        for block in self.blocks:
            x, _ = block(x, cos, sin, past_kv=None)
        return self.ln_f(x)

    def forward(self, tokens: torch.Tensor,
                cond_codes: torch.Tensor | None = None,
                past_kvs: list | None = None,
                ) -> torch.Tensor | tuple[torch.Tensor, list]:
        if cond_codes is None:
            cond_codes = tokens
        if past_kvs is not None:
            h, present_kvs = self.body_forward(tokens, past_kvs=past_kvs)
            logits = self.ar_heads(h, cond_codes)
            return logits, present_kvs
        h = self.body_forward(tokens)
        logits = self.ar_heads(h, cond_codes)
        return logits

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


# ============================================================================
#  Legacy classes (kept for backward compatibility with old checkpoints)
# ============================================================================
# FineAudioLM and CoarseToFineAudioLM are no longer the primary training
# path but are kept so existing checkpoints can still be loaded for
# inference or the GUI.

class FineAudioLM(nn.Module):
    """(Legacy) FineAudioLM — kept for backward compat with two-stage checkpoints."""
    def __init__(self, config: "ModelConfig", coarse_d_model: int):
        super().__init__()
        self.config = config
        self.n_codebooks = config.n_codebooks
        self.coarse_d_model = coarse_d_model
        self.rope = RotaryEmbedding(config.d_model // config.n_heads,
                                     config.rope_theta, config.max_seq_len)
        self.token_emb = nn.ModuleList([
            nn.Embedding(config.vocab_size, config.d_model)
            for _ in range(self.n_codebooks)
        ])
        self.coarse_proj = nn.Linear(coarse_d_model, config.d_model, bias=False)
        self.drop = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList([
            TransformerBlock(config, self.rope) for _ in range(config.n_layers)
        ])
        self.ln_f = RMSNorm(config.d_model)
        self.lm_heads = nn.ModuleList([
            nn.Linear(config.d_model, config.vocab_size, bias=False)
            for _ in range(self.n_codebooks)
        ])
        if config.tie_weights:
            for k, h in enumerate(self.lm_heads):
                h.weight = self.token_emb[k].weight
        self.code_cond_emb = nn.ModuleList([
            nn.Embedding(config.vocab_size, config.d_model)
            for _ in range(self.n_codebooks - 1)
        ])

    def _embed_fine(self, tokens: torch.Tensor) -> torch.Tensor:
        if tokens.dim() == 2:
            tokens = tokens.unsqueeze(-1)
        x = sum(self.token_emb[k](tokens[..., k]) for k in range(self.n_codebooks))
        x = x / math.sqrt(self.n_codebooks)
        return x

    def _ar_heads(self, h: torch.Tensor,
                  cond_codes: torch.Tensor) -> torch.Tensor:
        logits_list = []
        cond_sum = torch.zeros_like(h)
        cnt = 0
        for k in range(self.n_codebooks):
            if k > 0:
                emb = self.code_cond_emb[k - 1](cond_codes[..., k - 1])
                cond_sum = cond_sum + emb
                cnt += 1
            norm = math.sqrt(max(cnt, 1))
            head_in = h + cond_sum / norm
            logits_k = self.lm_heads[k](head_in)
            logits_list.append(logits_k)
        return torch.stack(logits_list, dim=2)

    def body_forward(self, tokens, coarse_hidden=None, past_kvs=None):
        x = self._embed_fine(tokens)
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
            return self.ln_f(x), present_kvs
        prefix = self.coarse_proj(coarse_hidden)
        x = torch.cat([prefix, x], dim=1)
        x = self.drop(x)
        total_len = x.size(1)
        cos, sin = self.rope(total_len, x.device)
        for block in self.blocks:
            x, _ = block(x, cos, sin, past_kv=None)
        return self.ln_f(x)

    def prime_prefix(self, coarse_hidden):
        prefix = self.coarse_proj(coarse_hidden)
        total = prefix.size(1)
        cos, sin = self.rope(total, prefix.device)
        kvs = []
        x = prefix
        for block in self.blocks:
            x, kv = block(x, cos, sin, past_kv=None)
            kvs.append(kv)
        return kvs

    def forward(self, tokens, coarse_hidden=None, cond_codes=None, past_kvs=None):
        if cond_codes is None:
            cond_codes = tokens
        if past_kvs is not None:
            h, present_kvs = self.body_forward(tokens, past_kvs=past_kvs)
            logits = self._ar_heads(h, cond_codes)
            return logits, present_kvs
        h = self.body_forward(tokens, coarse_hidden=coarse_hidden)
        h_fine = h[:, -tokens.size(1):]
        logits = self._ar_heads(h_fine, cond_codes)
        return logits

    def ar_heads(self, h, cond_codes):
        return self._ar_heads(h, cond_codes)

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


class CoarseToFineAudioLM(nn.Module):
    """(Legacy) Two-stage wrapper — kept for backward compat."""
    def __init__(self, coarse_config=None, fine_config=None):
        super().__init__()
        if coarse_config is None:
            coarse_config = ModelConfig(n_codebooks=2)
        if fine_config is None:
            fine_config = ModelConfig(
                n_codebooks=2,
                d_model=coarse_config.d_model,
                n_heads=coarse_config.n_heads,
                n_kv_heads=coarse_config.n_kv_heads,
                n_layers=4,
                d_ff=coarse_config.d_ff,
                dropout=coarse_config.dropout,
                max_seq_len=coarse_config.max_seq_len,
                vocab_size=coarse_config.vocab_size,
                rope_theta=coarse_config.rope_theta,
                tie_weights=coarse_config.tie_weights,
            )
        self.coarse = _LegacyParallelAudioLM(config=coarse_config)
        self.fine = FineAudioLM(config=fine_config,
                                coarse_d_model=coarse_config.d_model)
        compat = ModelConfig(
            vocab_size=coarse_config.vocab_size,
            n_codebooks=coarse_config.n_codebooks + fine_config.n_codebooks,
            d_model=coarse_config.d_model,
            n_heads=coarse_config.n_heads,
            n_kv_heads=coarse_config.n_kv_heads,
            n_layers=coarse_config.n_layers,
            d_ff=coarse_config.d_ff,
            dropout=coarse_config.dropout,
            max_seq_len=coarse_config.max_seq_len,
            rope_theta=coarse_config.rope_theta,
            tie_weights=coarse_config.tie_weights,
        )
        self.config = compat

    def forward(self, tokens, cond_codes=None, past_kvs=None):
        if past_kvs is not None:
            raise NotImplementedError(
                "KV-cache not supported on wrapper. Use .coarse and .fine directly."
            )
        if cond_codes is None:
            cond_codes = tokens
        B, T, n_q = tokens.shape
        coarse_tokens = tokens[:, :, :2]
        fine_tokens = tokens[:, :, 2:]
        h1 = self.coarse.body_forward(coarse_tokens)
        coarse_logits = self.coarse.ar_heads(h1, cond_codes[:, :, :2])
        h2_full = self.fine.body_forward(fine_tokens, coarse_hidden=h1)
        h2 = h2_full[:, -T:]
        fine_logits = self.fine.ar_heads(h2, cond_codes[:, :, 2:])
        return torch.cat([coarse_logits, fine_logits], dim=2)

    def num_params(self) -> int:
        return self.coarse.num_params() + self.fine.num_params()


# ============================================================================
#  Loss function
# ============================================================================
def lm_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    ignore_index: int = -100,
    label_smoothing: float = 0.1,
) -> torch.Tensor:
    """Cross-entropy loss for single-head delay-pattern model.

    logits:  [B, T, vocab]
    targets: [B, T]  (pad positions = ignore_index)
    """
    return F.cross_entropy(
        logits.reshape(-1, logits.size(-1)),
        targets.reshape(-1),
        ignore_index=ignore_index,
        label_smoothing=label_smoothing,
    )


def weighted_lm_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    weights: list[float],
    ignore_index: int = -100,
    label_smoothing: float = 0.05,
) -> torch.Tensor:
    """(Legacy) Per-codebook weighted loss — kept for backward compat."""
    if logits.dim() == 3:
        return lm_loss(logits, targets, ignore_index=ignore_index,
                       label_smoothing=label_smoothing)
    n_q = logits.size(2)
    losses = []
    for k in range(n_q):
        ce = F.cross_entropy(
            logits[:, :, k].reshape(-1, logits.size(-1)),
            targets[:, :, k].reshape(-1),
            ignore_index=ignore_index,
            label_smoothing=label_smoothing,
        )
        losses.append(ce * weights[k])
    return sum(losses) / sum(weights)
