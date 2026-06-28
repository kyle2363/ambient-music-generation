from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch

from src.model import AudioLM, ModelConfig, CoarseToFineAudioLM
from src.train import TrainConfig
from src.gui.inference import get_available_checkpoints, load_checkpoint, run_generate
from src.gui.audio_io import save_wav


# The checkpoint unpickler looks for TrainConfig in __main__.
# Mirror the strategy used in inference.py so tests can load checkpoints.
torch.serialization.add_safe_globals([(TrainConfig, "__main__.TrainConfig"), TrainConfig])
setattr(sys.modules.get("__main__", sys.modules["builtins"]), "TrainConfig", TrainConfig)


def _make_tiny_model() -> AudioLM | CoarseToFineAudioLM:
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


def test_load_checkpoint_roundtrip(tmp_path):
    """Checkpoint saved by train.py format: TrainConfig + ModelConfig() model."""
    model = AudioLM(ModelConfig())
    model.eval()
    train_cfg = TrainConfig()
    path = tmp_path / "good.pt"
    torch.save({"model": model.state_dict(), "step": 100, "config": train_cfg}, path)

    loaded = load_checkpoint(str(path), device="cpu")
    assert isinstance(loaded, AudioLM)
    assert loaded.config.d_model == ModelConfig().d_model
    assert loaded.config.n_layers == ModelConfig().n_layers
    assert loaded.config.n_codebooks == ModelConfig().n_codebooks


def test_load_two_stage_checkpoint(tmp_path):
    """Two-stage checkpoint saved by train.py mode='two_stage': coarse+fine keys."""
    model = CoarseToFineAudioLM()
    model.eval()
    train_cfg = TrainConfig(mode="two_stage")
    path = tmp_path / "two_stage.pt"
    torch.save({
        "coarse": model.coarse.state_dict(),
        "fine": model.fine.state_dict(),
        "step": 100, "config": train_cfg,
    }, path)

    loaded = load_checkpoint(str(path), device="cpu")
    assert hasattr(loaded, "coarse"), "loaded model should have .coarse"
    assert hasattr(loaded, "fine"), "loaded model should have .fine"
    assert loaded.config.n_codebooks == 4


def test_load_checkpoint_missing_model_key(tmp_path):
    """Loading a bad checkpoint should raise a clear error."""
    path = tmp_path / "bad.pt"
    torch.save({"step": 100}, path)
    with pytest.raises(KeyError, match="model"):
        load_checkpoint(str(path), device="cpu")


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
