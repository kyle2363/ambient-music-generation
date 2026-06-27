from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch

from src.dataset import AudioCodeDataset, LM_N_CODEBOOKS, precompute_cache

SAMPLE_RATE = 24000


def _make_sine_wav(path: Path, duration_sec: float = 16.0) -> None:
    t = np.linspace(0, duration_sec, int(SAMPLE_RATE * duration_sec), endpoint=False)
    wav = np.sin(2 * np.pi * 440 * t).astype(np.float32)
    sf.write(str(path), wav, SAMPLE_RATE)


def _dummy_encode(wav, sample_rate, device="cpu", bandwidth=3.0):
    """Return fake codes [B, n_q, T_frames]."""
    if wav.ndim == 3:
        B = wav.shape[0]
    else:
        B = 1
    clip_samples = int(10.0 * SAMPLE_RATE)
    n_frames = clip_samples // 320
    codes = torch.randint(0, 1024, (B, LM_N_CODEBOOKS, n_frames), dtype=torch.long)
    return codes


def test_precompute_cache_multi_clip(monkeypatch, tmp_path):
    monkeypatch.setattr("src.dataset.encode_audio", _dummy_encode)
    audio_dir = tmp_path / "audio"
    cache_dir = tmp_path / "cache"
    audio_dir.mkdir()
    _make_sine_wav(audio_dir / "test_song.wav", duration_sec=16.0)

    precompute_cache(
        audio_dir=str(audio_dir),
        cache_dir=str(cache_dir),
        clips_per_song=3,
        device="cpu",
    )

    cache_files = sorted(cache_dir.glob("*_c*.pt"))
    assert len(cache_files) == 3, f"expected 3 cache files, got {len(cache_files)}"
    for tag in ["_c00", "_c01", "_c02"]:
        assert any(tag in f.name for f in cache_files), f"missing {tag}"

    ds = AudioCodeDataset(str(cache_dir))
    assert len(ds) == 3
    for i in range(3):
        clip = ds[i]
        # Parallel-head dataset items are [T, n_q] long tensors.
        assert clip.ndim == 2, f"expected 2-D, got shape {tuple(clip.shape)}"
        assert clip.dtype == torch.long
        assert clip.shape[-1] == LM_N_CODEBOOKS, \
            f"expected n_q={LM_N_CODEBOOKS}, got {clip.shape[-1]}"


def test_precompute_cache_short_song(monkeypatch, tmp_path):
    monkeypatch.setattr("src.dataset.encode_audio", _dummy_encode)
    audio_dir = tmp_path / "audio"
    cache_dir = tmp_path / "cache"
    audio_dir.mkdir()
    _make_sine_wav(audio_dir / "short.wav", duration_sec=7.0)

    precompute_cache(
        audio_dir=str(audio_dir),
        cache_dir=str(cache_dir),
        clips_per_song=8,
        device="cpu",
    )

    cache_files = sorted(cache_dir.glob("*_c*.pt"))
    assert len(cache_files) == 1, f"expected 1 clipped file, got {len(cache_files)}"


def test_precompute_cache_too_short_skipped(monkeypatch, tmp_path):
    monkeypatch.setattr("src.dataset.encode_audio", _dummy_encode)
    audio_dir = tmp_path / "audio"
    cache_dir = tmp_path / "cache"
    audio_dir.mkdir()
    _make_sine_wav(audio_dir / "too_short.wav", duration_sec=3.0)

    precompute_cache(
        audio_dir=str(audio_dir),
        cache_dir=str(cache_dir),
        clips_per_song=8,
        device="cpu",
    )
    cache_files = sorted(cache_dir.glob("*_c*.pt"))
    assert len(cache_files) == 0, f"expected 0 files, got {len(cache_files)}"
