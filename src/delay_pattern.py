"""
delay_pattern.py — Delay-pattern codebook interleaving (MusicGen-style).

Applies the "delay" pattern to K parallel codebook streams so a single
causal Transformer can approximate an exact autoregressive decomposition,
reducing the parallel-head approximation error.

Reference: MusicGen §2.2, Eq.(6) — "delay" pattern.
"""

from __future__ import annotations

import torch


# ============================================================================
#  Core delay / revert (single matrix, [n_q, T])
# ============================================================================

def apply_delay_pattern(codes: torch.Tensor, pad_value: int = 0) -> torch.Tensor:
    n_q, T = codes.shape
    out = torch.full((n_q, T + n_q - 1), pad_value, dtype=codes.dtype)
    for k in range(n_q):
        out[k, k:k + T] = codes[k]
    return out


def revert_delay_pattern(delayed: torch.Tensor, T: int) -> torch.Tensor:
    n_q = delayed.shape[0]
    out = torch.empty((n_q, T), dtype=delayed.dtype)
    for k in range(n_q):
        out[k] = delayed[k, k:k + T]
    return out


# ============================================================================
#  Batched helpers for training / generation on [B, n_q, T]
# ============================================================================

def build_delay_input(codes: torch.Tensor, pad_token: int) -> torch.Tensor:
    """Convert parallel codes to a flat delay-pattern input sequence.

    Args:
        codes: [B, n_q, T]  — parallel codebook frames.
        pad_token: token id used for empty delay slots.

    Returns:
        flat: [B, (T + n_q - 1) * n_q] — 1-D token stream ready for the LM.
    """
    B, n_q, T = codes.shape
    T_delayed = T + n_q - 1
    delayed = torch.full(
        (B, n_q, T_delayed), pad_token, dtype=codes.dtype, device=codes.device,
    )
    for k in range(n_q):
        delayed[:, k, k:k + T] = codes[:, k]
    # Read column-by-column: [B, n_q, T'] -> [B, T' * n_q]
    flat = delayed.transpose(1, 2).reshape(B, T_delayed * n_q)
    return flat


def build_delay_targets(codes: torch.Tensor, pad_token: int) -> torch.Tensor:
    """Build shifted target sequence for next-token prediction.

    ``build_delay_targets`` is identical to ``build_delay_input``.
    During training, we feed ``flat[:, :-1]`` as input and predict
    ``flat[:, 1:]`` as targets — the 1-step shift.  Pad tokens in the
    target are ignored by ``F.cross_entropy(ignore_index=pad_token)``.

    Args:
        codes: [B, n_q, T]
        pad_token: pad token id.

    Returns:
        flat: [B, (T + n_q - 1) * n_q]
    """
    return build_delay_input(codes, pad_token)


def build_delay_loss_mask(codes: torch.Tensor, pad_token: int) -> torch.Tensor:
    """Boolean mask of valid (non-pad) positions in the flat target sequence.

    Returns ``True`` where the target token is a real code (not a delay pad),
    ``False`` where the model should not receive gradient.

    Shape: [B, (T + n_q - 1) * n_q]
    """
    flat = build_delay_input(codes, pad_token)
    return flat != pad_token


def flat_to_codes(
    flat: torch.Tensor, n_q: int, T: int, pad_token: int | None = None,
) -> torch.Tensor:
    """Reverse ``build_delay_input``: flat token stream -> parallel codes.

    Args:
        flat: [B, T_flat] where T_flat >= (T + n_q - 1) * n_q.
        n_q: number of codebooks.
        T: original number of frames (before delay).
        pad_token: if given, used to fill truncated positions (not used here).

    Returns:
        codes: [B, n_q, T] — recovered parallel codes.
    """
    T_delayed = T + n_q - 1
    T_flat_req = T_delayed * n_q
    B = flat.shape[0]
    delayed = flat[:, :T_flat_req].reshape(B, T_delayed, n_q).transpose(1, 2)
    codes = torch.empty(B, n_q, T, dtype=flat.dtype, device=flat.device)
    for k in range(n_q):
        codes[:, k] = delayed[:, k, k:k + T]
    return codes
