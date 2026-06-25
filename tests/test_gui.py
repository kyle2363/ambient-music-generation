from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch

from src.model import AudioLM, ModelConfig
from src.gui.inference import get_available_checkpoints, load_checkpoint, run_generate
from src.gui.audio_io import save_wav


def _make_tiny_model() -> AudioLM:
    config = ModelConfig(
        vocab_size=1025,
        n_codebooks=4,
        d_model=64,
        n_heads=4,
        n_layers=2,
        d_ff=256,
        dropout=0.0,
        max_seq_len=512,
    )
    model = AudioLM(config)
    model.eval()
    return model


def test_load_checkpoint_missing_config(tmp_path):
    path = tmp_path / "bad.pt"
    torch.save({"model": {"foo": torch.zeros(1)}}, path)
    with pytest.raises(ValueError, match="missing 'config'"):
        load_checkpoint(str(path), device="cpu")


def test_load_checkpoint_roundtrip(tmp_path):
    model = _make_tiny_model()
    path = tmp_path / "good.pt"
    torch.save({"config": model.config, "model": model.state_dict()}, path)
    loaded = load_checkpoint(str(path), device="cpu")
    assert isinstance(loaded, AudioLM)
    assert loaded.config.d_model == 64


def test_generate_smoke():
    model = _make_tiny_model()
    wav_np = run_generate(
        model,
        seconds=0.5,
        temperature=1.0,
        top_k=0,
        top_p=0.9,
        seed=42,
        device="cpu",
    )
    assert isinstance(wav_np, np.ndarray)
    assert wav_np.ndim == 1
    assert wav_np.dtype == np.float32
    # 0.5 seconds at 24 kHz ≈ 12000 samples
    assert abs(wav_np.shape[0] - 12000) < 500, f"expected ~12000, got {wav_np.shape[0]}"


def test_generate_too_long():
    model = _make_tiny_model()  # max_seq_len=512
    with pytest.raises(ValueError, match="exceeds model context"):
        run_generate(model, seconds=10.0, device="cpu")


def test_save_wav_roundtrip():
    sr = 24000
    t = np.linspace(0, 1.0, sr, endpoint=False)
    sine = np.sin(2 * np.pi * 440 * t).astype(np.float32)

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        save_wav(sine, f.name, sr)
        data, read_sr = sf.read(f.name)
    assert read_sr == sr
    assert np.abs(data - sine).max() < 1e-4


def test_get_available_checkpoints(tmp_path, monkeypatch):
    monkeypatch.setattr("src.gui.inference.CHECKPOINT_DIR", tmp_path)
    assert get_available_checkpoints() == []

    p = tmp_path / "a.pt"
    p.write_text("")
    assert get_available_checkpoints() == [str(p)]
