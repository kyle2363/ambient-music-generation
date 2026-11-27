from __future__ import annotations

import math
import torch

from .model import AudioAR
from .pattern import SPECIAL, revert_pattern


def temperatures(temperature, n_codebooks):
    """One temperature per codebook from a scalar or a length-K sequence."""
    if isinstance(temperature, (int, float)):
        values = [float(temperature)]*n_codebooks
    else:
        values = [float(t) for t in temperature]
        if len(values) != n_codebooks:
            raise ValueError(f'Per-codebook temperature needs exactly {n_codebooks} values')
    if any(not math.isfinite(t) or t < 0 for t in values):
        raise ValueError('temperature must be finite and nonnegative')
    return values


def validate_sampling(temperature, top_k, top_p, vocab_size=1024, n_codebooks=None):
    if isinstance(temperature, (int, float)):
        temperatures(temperature, 1)
    else:
        temperatures(temperature, n_codebooks if n_codebooks is not None else len(temperature))
    if not isinstance(top_k, int) or not 0 <= top_k <= vocab_size:
        raise ValueError(f'top_k must be an integer in [0, {vocab_size}]')
    if not math.isfinite(top_p) or not 0 < top_p <= 1:
        raise ValueError('top_p must be in (0, 1]')


def choose(logits, temperature, top_k, top_p, generator):
    if temperature == 0:
        return logits.argmax(-1)
    logits = logits.float()/temperature
    if top_k:
        threshold = logits.topk(top_k, dim=-1).values[..., -1:]
        logits = logits.masked_fill(logits < threshold, -torch.inf)
    if top_p < 1:
        values, indices = logits.sort(descending=True, dim=-1)
        cumulative = values.softmax(-1).cumsum(-1)
        remove = cumulative > top_p
        remove[..., 1:] = remove[..., :-1].clone()
        remove[..., 0] = False
        logits = logits.masked_fill(torch.zeros_like(remove).scatter(-1, indices, remove), -torch.inf)
    probabilities = logits.softmax(-1)
    return torch.multinomial(probabilities.reshape(-1, probabilities.size(-1)), 1,
                             generator=generator).reshape(logits.shape[:-1])


@torch.inference_mode()
def sample_codes(model: AudioAR, frames: int, *, prompt: torch.Tensor | None = None,
                 temperature=1.0, top_k=250, top_p=1.0, seed=42, use_cache=True,
                 on_step=None, time_buckets=None) -> torch.Tensor:
    """Generate [B,T,K]. All prompt coordinates and structural pads are forced.
    `temperature` is a scalar or one value per codebook. A time-conditioned model
    takes (elapsed, remaining) bucket ids [B, frames+K-1]; the default is
    conditioning.generation_buckets (mid-song, 60+ s remaining)."""
    cfg = model.config
    validate_sampling(temperature, top_k, top_p, cfg.vocab_size, cfg.n_codebooks)
    per_codebook = temperatures(temperature, cfg.n_codebooks)
    if not isinstance(frames, int) or frames < 1 or frames+cfg.n_codebooks-1 > cfg.max_seq_len:
        raise ValueError('Requested frame count exceeds model context or is invalid')
    device = next(model.parameters()).device
    if prompt is not None:
        if prompt.ndim != 3 or prompt.dtype != torch.long or prompt.size(-1) != cfg.n_codebooks:
            raise ValueError('Prompt must be int64 [batch, frames, codebooks]')
        if prompt.size(0) <= 0 or prompt.size(1) > frames or bool(((prompt < 0) | (prompt >= cfg.vocab_size)).any()):
            raise ValueError('Prompt is too long, empty in batch, or contains invalid codes')
        prompt = prompt.to(device)
    b = prompt.size(0) if prompt is not None else 1
    p = prompt.size(1) if prompt is not None else 0
    k = cfg.n_codebooks
    sequence = torch.full((b, frames+k, k), cfg.vocab_size, dtype=torch.long, device=device)
    generator = torch.Generator(device=device).manual_seed(seed)
    if cfg.time_conditioning:
        if time_buckets is None:
            from .conditioning import generation_buckets
            time_buckets = generation_buckets(b, frames+k-1, cfg.frame_rate, device=device)
        time_buckets = tuple(x.to(device) for x in time_buckets)
        if any(x.shape != (b, frames+k-1) for x in time_buckets):
            raise ValueError('time_buckets must be [batch, frames+codebooks-1]')
    elif time_buckets is not None:
        raise ValueError('time_buckets given to a model without time conditioning')
    was_training = model.training
    model.eval()
    cache = None
    try:
        for s in range(1, frames+k):
            if use_cache:
                time = tuple(x[:, s-1:s] for x in time_buckets) if time_buckets else None
                logits, cache = model(sequence[:, s-1:s], cache, use_cache=True, time_buckets=time)
            else:
                time = tuple(x[:, :s] for x in time_buckets) if time_buckets else None
                logits = model(sequence[:, :s], time_buckets=time)
            for i in range(k):
                t = s-1-i
                if 0 <= t < p:
                    sequence[:, s, i] = prompt[:, t, i]
                elif 0 <= t < frames:
                    sequence[:, s, i] = choose(logits[:, -1, i], per_codebook[i], top_k, top_p, generator)
            if on_step is not None:
                on_step(s, frames+k-1)
        return revert_pattern(sequence, frames)
    finally:
        model.train(was_training)
