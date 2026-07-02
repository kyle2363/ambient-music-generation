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
    d_model: int = 768
    n_heads: int = 12
    n_kv_heads: int = 4
    n_layers: int = 8
    d_ff: int = 3072
    dropout: float = 0.05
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
        # Per-codebook conditioning embeddings for the AR head cascade.
        # code_cond_emb[k] maps codebook-k's code to a d_model vector used
        # to condition codebook k+1.  (n_codebooks - 1 conditioners.)
        self.code_cond_emb = nn.ModuleList([
            nn.Embedding(config.vocab_size, config.d_model)
            for _ in range(self.n_codebooks - 1)
        ])

    # -----------------------------------------------------------------------
    #  AR head cascade — per-codebook conditioning on previously sampled codes
    # -----------------------------------------------------------------------
    def _ar_heads(self, h: torch.Tensor,
                  cond_codes: torch.Tensor) -> torch.Tensor:
        """Codebook-AR head cascade.

        Parameters
        ----------
        h : [B, T, d_model]
            Per-frame hidden states from the transformer body.
        cond_codes : [B, T, n_q]
            Codes used to condition codebook-k on codebooks 0..k-1.
            At train time these are the ground-truth target codes;
            at generation they are the codes sampled so far for the
            current frame (unfilled slots use a dummy value).

        Returns
        -------
        logits : [B, T, n_q, vocab]
        """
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

    # -----------------------------------------------------------------------
    #  Transformer body  —  no heads, returns h and optional present_kvs
    # -----------------------------------------------------------------------
    def body_forward(self, tokens: torch.Tensor,
                     past_kvs: list | None = None
                     ) -> torch.Tensor | tuple[torch.Tensor, list]:
        """Run the transformer body (embed + blocks + ln_f) only.

        Returns either ``h`` (shape ``[B, T, d_model]``) when *past_kvs*
        is ``None``, or a tuple ``(h, present_kvs)`` in cached mode.
        """
        if tokens.dim() == 2:
            tokens = tokens.unsqueeze(-1)
        x = self.token_emb(tokens)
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
            return self.ln_f(x), present_kvs

        cos, sin = self.rope(tokens.size(1), x.device)
        for block in self.blocks:
            x, _ = block(x, cos, sin, past_kv=None)
        return self.ln_f(x)

    # -----------------------------------------------------------------------
    #  Full forward  —  body + AR heads
    # -----------------------------------------------------------------------
    def forward(
        self,
        tokens: torch.Tensor,
        cond_codes: torch.Tensor | None = None,
        past_kvs: list | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, list]:
        """Full forward: transformer body + codebook-AR head cascade.

        Parameters
        ----------
        tokens : [B, T, n_q]
            Token codes fed to the transformer body.
        cond_codes : [B, T, n_q] or None
            Codes used for per-codebook conditioning in the AR head
            cascade (teacher-forced targets at training).  When *None*
            defaults to *tokens*.
        past_kvs : list or None
            KV-cache entries for incremental generation.

        Returns
        -------
        logits : [B, T, n_q, vocab]
            (when *past_kvs* is ``None``)
        (logits, present_kvs) : tuple
            (when *past_kvs* is not ``None``)
        """
        if cond_codes is None:
            cond_codes = tokens

        if past_kvs is not None:
            h, present_kvs = self.body_forward(tokens, past_kvs=past_kvs)
            logits = self._ar_heads(h, cond_codes)
            return logits, present_kvs

        h = self.body_forward(tokens)
        logits = self._ar_heads(h, cond_codes)
        return logits

    def ar_heads(self, h: torch.Tensor,
                 cond_codes: torch.Tensor) -> torch.Tensor:
        """Public entry point for the AR head cascade.

        Useful during generation: the transformer body is called once per
        new frame, then ``ar_heads`` is called up to ``n_q`` times with
        progressively filled *cond_codes* (one per codebook sampled).
        """
        return self._ar_heads(h, cond_codes)

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


# ============================================================================
#  FineAudioLM — conditioned on coarse hidden prefix, predicts cb2, cb3
# ============================================================================
class FineAudioLM(nn.Module):
    """Transformer that predicts cb2,cb3, conditioned on coarse hidden states.

    Uses prefix-prompt conditioning: coarse body's hidden state is projected
    to this model's d_model and prepended along the time axis as a prefix.
    Self-attention over [prefix; fine_tokens] with causal masking.

    Input tokens shape ``[B, T, n_codebooks=2]`` (cb2, cb3 codes).
    Output logits shape ``[B, T, n_codebooks=2, vocab_size]``.
    """

    def __init__(self, config: "ModelConfig", coarse_d_model: int):
        super().__init__()
        self.config = config
        self.n_codebooks = config.n_codebooks
        self.coarse_d_model = coarse_d_model
        self.rope = RotaryEmbedding(config.d_model // config.n_heads,
                                     config.rope_theta, config.max_seq_len)
        self.token_emb = nn.Embedding(config.vocab_size, config.d_model)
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
            for h in self.lm_heads:
                h.weight = self.token_emb.weight
        self.code_cond_emb = nn.ModuleList([
            nn.Embedding(config.vocab_size, config.d_model)
            for _ in range(self.n_codebooks - 1)
        ])

    def _embed_fine(self, tokens: torch.Tensor) -> torch.Tensor:
        if tokens.dim() == 2:
            tokens = tokens.unsqueeze(-1)
        x = self.token_emb(tokens)
        x = x.sum(dim=-2) / math.sqrt(self.n_codebooks)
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

    # -----------------------------------------------------------------------
    #  Body forward (with prefix-prompt conditioning)
    # -----------------------------------------------------------------------
    def body_forward(
        self,
        tokens: torch.Tensor,
        coarse_hidden: torch.Tensor | None = None,
        past_kvs: list | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, list]:
        """Run fine transformer body.

        When *past_kvs* is ``None``, expects *coarse_hidden* to build the
        prefix.  Returns ``h`` (shape ``[B, T_prefix + T, d_model]``).
        When *past_kvs* is not ``None``, *coarse_hidden* is ignored (prefix
        already cached) and returns ``(h, present_kvs)`` for the new tokens.
        """
        x = self._embed_fine(tokens)  # [B, T, d]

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

        prefix = self.coarse_proj(coarse_hidden)  # [B, T_prefix, d]
        x = torch.cat([prefix, x], dim=1)          # [B, T_prefix + T, d]
        x = self.drop(x)
        total_len = x.size(1)
        cos, sin = self.rope(total_len, x.device)
        for block in self.blocks:
            x, _ = block(x, cos, sin, past_kv=None)
        return self.ln_f(x)

    def prime_prefix(self, coarse_hidden: torch.Tensor) -> list:
        """Pre-compute and return KV-cache for the coarse prefix.

        Returns a list of ``(k, v)`` tuples (one per layer), ready to pass
        as *past_kvs* to subsequent ``body_forward`` calls.
        """
        prefix = self.coarse_proj(coarse_hidden)  # [B, T_prefix, d]
        total = prefix.size(1)
        cos, sin = self.rope(total, prefix.device)
        kvs = []
        x = prefix
        for block in self.blocks:
            x, kv = block(x, cos, sin, past_kv=None)
            kvs.append(kv)
        return kvs

    # -----------------------------------------------------------------------
    #  Full forward
    # -----------------------------------------------------------------------
    def forward(
        self,
        tokens: torch.Tensor,
        coarse_hidden: torch.Tensor | None = None,
        cond_codes: torch.Tensor | None = None,
        past_kvs: list | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, list]:
        if cond_codes is None:
            cond_codes = tokens
        if past_kvs is not None:
            h, present_kvs = self.body_forward(tokens, past_kvs=past_kvs)
            logits = self._ar_heads(h, cond_codes)
            return logits, present_kvs
        h = self.body_forward(tokens, coarse_hidden=coarse_hidden)
        # h includes prefix — extract fine positions (last T tokens)
        h_fine = h[:, -tokens.size(1):]
        logits = self._ar_heads(h_fine, cond_codes)
        return logits

    def ar_heads(self, h: torch.Tensor,
                 cond_codes: torch.Tensor) -> torch.Tensor:
        return self._ar_heads(h, cond_codes)

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


# ============================================================================
#  CoarseToFineAudioLM — two-stage wrapper for training and API compat
# ============================================================================
class CoarseToFineAudioLM(nn.Module):
    """Two-stage coarse-to-fine model.

    Stage 1 (``.coarse``): ``AudioLM(n_codebooks=k)`` — predicts cb0..cb(k-1).
    Stage 2 (``.fine``): ``FineAudioLM(n_codebooks=m)`` — predicts remaining codebooks,
    conditioned on coarse hidden via prefix-prompt.

    The wrapper ``forward`` returns ``[B, T, n_codebooks, vocab]`` for training.
    Generation code accesses ``.coarse`` and ``.fine`` directly.
    """

    def __init__(self, coarse_config: ModelConfig | None = None,
                 fine_config: ModelConfig | None = None):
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
        self.coarse = AudioLM(config=coarse_config)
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

    def forward(
        self,
        tokens: torch.Tensor,
        cond_codes: torch.Tensor | None = None,
        past_kvs: list | None = None,
    ) -> torch.Tensor:
        """Training forward: joint coarse + fine prediction.

        tokens:  [B, T, 4]
        Returns: [B, T, 4, vocab]
        """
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
    """Cross-entropy over parallel-head logits (unweighted).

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


def weighted_lm_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    weights: list[float],
    ignore_index: int = -100,
    label_smoothing: float = 0.05,
) -> torch.Tensor:
    """Per-codebook weighted cross-entropy loss.

    ``logits``: [B, T, n_q, vocab]
    ``targets``: [B, T, n_q]
    ``weights``: list of length n_q
    """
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
