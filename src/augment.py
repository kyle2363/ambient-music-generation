"""
augment.py — Waveform augmentation for audio model training.

Each function is a pure transform: (wav, sr, seed) -> augmented_wav.
No I/O, no global state. Designed to be called during precompute_cache
to generate augmented training clips.
"""

from __future__ import annotations

import random

import numpy as np
import torch


def _to_numpy(wav: torch.Tensor) -> np.ndarray:
    return wav.cpu().numpy().squeeze(0).astype(np.float64)


def _from_numpy(y: np.ndarray, orig: torch.Tensor) -> torch.Tensor:
    return torch.from_numpy(y.astype(np.float32)).unsqueeze(0)


def pitch_shift(wav: torch.Tensor, sr: int, seed: int) -> torch.Tensor:
    import librosa

    rng = random.Random(seed)
    n_steps = rng.uniform(-2.0, 2.0)
    y = _to_numpy(wav)
    y_shifted = librosa.effects.pitch_shift(y, sr=sr, n_steps=n_steps)
    return _from_numpy(y_shifted, wav)


def time_stretch(wav: torch.Tensor, sr: int, seed: int) -> torch.Tensor:
    import librosa

    rng = random.Random(seed)
    rate = rng.uniform(0.9, 1.1)
    y = _to_numpy(wav)
    y_stretched = librosa.effects.time_stretch(y, rate=rate)
    # Re-pad or trim to original length
    target_len = wav.shape[-1]
    if y_stretched.shape[-1] > target_len:
        y_stretched = y_stretched[..., :target_len]
    elif y_stretched.shape[-1] < target_len:
        pad_len = target_len - y_stretched.shape[-1]
        y_stretched = np.pad(y_stretched, (0, pad_len), mode="wrap")
    return _from_numpy(y_stretched, wav)


def random_eq(wav: torch.Tensor, sr: int, seed: int) -> torch.Tensor:
    import pedalboard

    rng = random.Random(seed)
    low_gain = rng.uniform(-6.0, 6.0)
    high_gain = rng.uniform(-6.0, 6.0)
    peaking_freq = rng.uniform(200.0, 8000.0)
    peaking_gain = rng.uniform(-6.0, 6.0)

    board = pedalboard.Pedalboard([
        pedalboard.LowShelfFilter(cutoff_frequency_hz=200, gain_db=low_gain),
        pedalboard.HighShelfFilter(cutoff_frequency_hz=4000, gain_db=high_gain),
        pedalboard.PeakFilter(cutoff_frequency_hz=peaking_freq, gain_db=peaking_gain, q=1.0),
    ])
    y = _to_numpy(wav)
    y_eq = board.process(y, sr)
    return _from_numpy(y_eq, wav)


def augment_wav(wav: torch.Tensor, sr: int, seed: int) -> torch.Tensor:
    """Apply pitch shift, time stretch, and random EQ to a waveform.

    The transforms are applied in sequence (pitch -> time -> EQ) using
    the given seed to derive deterministic per-transform seeds. The output
    has the same shape as the input.
    """
    rng = random.Random(seed)
    base = wav

    if rng.random() < 0.8:
        aug_seed = rng.randint(0, 2**31)
        base = pitch_shift(base, sr, aug_seed)

    if rng.random() < 0.8:
        aug_seed = rng.randint(0, 2**31)
        base = time_stretch(base, sr, aug_seed)

    if rng.random() < 0.8:
        aug_seed = rng.randint(0, 2**31)
        base = random_eq(base, sr, aug_seed)

    return base
