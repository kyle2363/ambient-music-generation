from __future__ import annotations

import torch

SPECIAL = 1024


def delayed_pattern(codes: torch.Tensor, lengths: torch.Tensor | None = None,
                    special: int = SPECIAL) -> tuple[torch.Tensor, torch.Tensor]:
    """[B,T,K] -> [B,T+K,K] including BOS, plus a coordinate-derived mask."""
    if codes.ndim != 3 or codes.dtype != torch.long:
        raise ValueError('codes must be int64 [batch, frames, codebooks]')
    b, t, k = codes.shape
    if min(b, t, k) <= 0:
        raise ValueError('Empty training sequences are not supported')
    if lengths is None:
        lengths = torch.full((b,), t, dtype=torch.long, device=codes.device)
    if lengths.shape != (b,) or lengths.dtype != torch.long:
        raise ValueError('lengths must be int64 [batch]')
    lengths = lengths.to(codes.device)
    if bool(((lengths <= 0) | (lengths > t)).any()):
        raise ValueError('Training lengths must be between 1 and padded frames')
    real = torch.arange(t, device=codes.device)[None, :] < lengths[:, None]
    if bool((((codes < 0) | (codes >= special)) & real[:, :, None]).any()):
        raise ValueError('Real codes are outside the codec vocabulary')
    sequence = torch.full((b, t+k, k), special, dtype=torch.long, device=codes.device)
    mask = torch.zeros_like(sequence, dtype=torch.bool)
    for i in range(k):
        sequence[:, 1+i:1+i+t, i] = torch.where(real, codes[:, :, i], special)
        mask[:, 1+i:1+i+t, i] = real
    return sequence, mask


def revert_pattern(sequence: torch.Tensor, frames: int) -> torch.Tensor:
    if sequence.ndim != 3 or frames <= 0:
        raise ValueError('Expected delayed [batch, steps, codebooks] and positive frames')
    k = sequence.size(-1)
    if sequence.size(1) < frames+k:
        raise ValueError('Delayed sequence is truncated')
    return torch.stack([sequence[:, 1+i:1+i+frames, i] for i in range(k)], dim=-1)


def masked_metrics(logits: torch.Tensor, targets: torch.Tensor, valid: torch.Tensor):
    """The shared objective: equal mean of the valid CE for each codebook."""
    if logits.shape[:-1] != targets.shape or targets.shape != valid.shape:
        raise ValueError('Logit, target, and validity shapes disagree')
    counts = valid.sum(dim=(0, 1))
    if bool((counts == 0).any()):
        raise ValueError('Every codebook must have at least one valid target')
    safe_targets = targets.masked_fill(~valid, 0)
    ce = torch.nn.functional.cross_entropy(
        logits.float().reshape(-1, logits.size(-1)), safe_targets.reshape(-1), reduction='none',
    ).reshape_as(targets)
    per_cb = (ce * valid).sum(dim=(0, 1)) / counts
    correct = ((logits.argmax(-1) == safe_targets) & valid).sum(dim=(0, 1))
    return per_cb.mean(), per_cb, correct, counts
