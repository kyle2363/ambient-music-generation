from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch

from src.dataset import AudioCodeDataset, precompute_cache
from src.encode import LM_N_CODEBOOKS

SAMPLE_RATE = 24000


def _make_sine_wav(path: Path, duration_sec: float = 16.0) -> None:
    t = np.linspace(0, duration_sec, int(SAMPLE_RATE * duration_sec), endpoint=False)
    wav = np.sin(2 * np.pi * 440 * t).astype(np.float32)
    sf.write(str(path), wav, SAMPLE_RATE)


def _dummy_encode(wav, sample_rate, device="cpu", bandwidth=3.0):
    """Return fake codes [B, n_q, T_frames] matching wav length."""
    if wav.ndim == 3:
        B = wav.shape[0]
        T = wav.shape[-1]
    else:
        B = 1
        T = wav.shape[-1]
    n_frames = max(1, T // 320)
    codes = torch.randint(0, 1024, (B, LM_N_CODEBOOKS, n_frames), dtype=torch.long)
    return codes


def test_precompute_cache_full_song(monkeypatch, tmp_path):
    monkeypatch.setattr("src.dataset.encode_audio", _dummy_encode)
    audio_dir = tmp_path / "audio"
    cache_dir = tmp_path / "cache"
    audio_dir.mkdir()
    _make_sine_wav(audio_dir / "test_song.wav", duration_sec=16.0)

    precompute_cache(
        audio_dir=str(audio_dir),
        cache_dir=str(cache_dir),
        min_rms=0.0,
        max_seconds=600,
        device="cpu",
    )

    bin_path = cache_dir / "cache.bin"
    idx_path = cache_dir / "cache.index.json"
    assert bin_path.exists(), "cache.bin not created"
    assert idx_path.exists(), "cache.index.json not created"

    with open(idx_path) as f:
        index = json.load(f)
    assert "songs" in index, f"expected 'songs' key, got keys {list(index.keys())}"
    assert len(index["songs"]) == 1, f"expected 1 song entry, got {len(index['songs'])}"
    assert index["n_q"] == LM_N_CODEBOOKS
    assert "rms" in index["songs"][0], "expected rms in song entry"

    ds = AudioCodeDataset(str(cache_dir))
    clip, artist_id = ds[0]
    assert isinstance(artist_id, int)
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
        min_rms=0.0,
        max_seconds=600,
        device="cpu",
    )

    bin_path = cache_dir / "cache.bin"
    idx_path = cache_dir / "cache.index.json"
    assert bin_path.exists(), "cache.bin not created"
    assert idx_path.exists(), "cache.index.json not created"

    with open(idx_path) as f:
        index = json.load(f)
    assert len(index["songs"]) == 1, f"expected 1 song, got {len(index['songs'])}"


def test_precompute_cache_too_short_skipped(monkeypatch, tmp_path):
    monkeypatch.setattr("src.dataset.encode_audio", _dummy_encode)
    audio_dir = tmp_path / "audio"
    cache_dir = tmp_path / "cache"
    audio_dir.mkdir()
    _make_sine_wav(audio_dir / "too_short.wav", duration_sec=1.0)

    precompute_cache(
        audio_dir=str(audio_dir),
        cache_dir=str(cache_dir),
        min_rms=0.0,
        max_seconds=600,
        device="cpu",
    )
    bin_path = cache_dir / "cache.bin"
    assert not bin_path.exists(), f"cache.bin should not exist for too-short song, got {bin_path}"
