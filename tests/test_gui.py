from __future__ import annotations

from datetime import date
import pickle
import tempfile
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch

from src.model import AudioLM, ModelConfig, CoarseToFineAudioLM
from src.dit import DiT, DiTConfig
from src.latent_ae import LatentAE, LatentAEConfig
from src.train import TrainConfig
from src.gui.inference import (
    get_available_checkpoints, load_checkpoint, run_generate,
    run_diffusion_generate, detect_checkpoint_type,
    get_available_ae_checkpoints,
)
from src.gui.audio_io import save_wav


def _make_tiny_model() -> AudioLM | CoarseToFineAudioLM:
    config = ModelConfig(
        vocab_size=1025,
        n_codebooks=4,
        d_model=64,
        n_heads=4,
        n_kv_heads=4,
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

    loaded, ae = load_checkpoint(str(path), device="cpu")
    assert ae is None
    assert isinstance(loaded, AudioLM)
    assert loaded.config.d_model == ModelConfig().d_model
    assert loaded.config.n_layers == ModelConfig().n_layers
    assert loaded.config.n_codebooks == ModelConfig().n_codebooks


def test_load_two_stage_checkpoint(tmp_path):
    """Two-stage checkpoint saved by train.py mode='two_stage': coarse+fine keys."""
    n_coarse, n_fine = 2, 2
    coarse_cfg = ModelConfig(n_codebooks=n_coarse)
    fine_cfg = ModelConfig(
        n_codebooks=n_fine,
        d_model=coarse_cfg.d_model,
        n_heads=coarse_cfg.n_heads,
        n_kv_heads=coarse_cfg.n_kv_heads,
        n_layers=coarse_cfg.n_layers // 2,
        d_ff=coarse_cfg.d_ff,
        dropout=coarse_cfg.dropout,
        max_seq_len=coarse_cfg.max_seq_len,
        vocab_size=coarse_cfg.vocab_size,
        rope_theta=coarse_cfg.rope_theta,
        tie_weights=coarse_cfg.tie_weights,
    )
    model = CoarseToFineAudioLM(coarse_config=coarse_cfg, fine_config=fine_cfg)
    model.eval()
    train_cfg = TrainConfig(mode="two_stage", coarse_codebooks=n_coarse, fine_codebooks=n_fine)
    path = tmp_path / "two_stage.pt"
    torch.save({
        "coarse": model.coarse.state_dict(),
        "fine": model.fine.state_dict(),
        "step": 100, "config": train_cfg,
    }, path)

    loaded, ae = load_checkpoint(str(path), device="cpu")
    assert ae is None
    assert hasattr(loaded, "coarse"), "loaded model should have .coarse"
    assert hasattr(loaded, "fine"), "loaded model should have .fine"
    assert loaded.config.n_codebooks == 4

    # Also test 6-codebook two-stage (coarse=2 + fine=4)
    n_coarse2, n_fine2 = 2, 4
    coarse_cfg2 = ModelConfig(n_codebooks=n_coarse2)
    fine_cfg2 = ModelConfig(
        n_codebooks=n_fine2, d_model=coarse_cfg2.d_model,
        n_heads=coarse_cfg2.n_heads, n_kv_heads=coarse_cfg2.n_kv_heads,
        n_layers=coarse_cfg2.n_layers // 2, d_ff=coarse_cfg2.d_ff,
        dropout=coarse_cfg2.dropout, max_seq_len=coarse_cfg2.max_seq_len,
        vocab_size=coarse_cfg2.vocab_size, rope_theta=coarse_cfg2.rope_theta,
        tie_weights=coarse_cfg2.tie_weights,
    )
    model2 = CoarseToFineAudioLM(coarse_config=coarse_cfg2, fine_config=fine_cfg2)
    model2.eval()
    train_cfg2 = TrainConfig(mode="two_stage", coarse_codebooks=n_coarse2, fine_codebooks=n_fine2)
    path2 = tmp_path / "two_stage_6cb.pt"
    torch.save({
        "coarse": model2.coarse.state_dict(),
        "fine": model2.fine.state_dict(),
        "step": 100, "config": train_cfg2,
    }, path2)
    loaded2, ae2 = load_checkpoint(str(path2), device="cpu")
    assert ae2 is None
    assert loaded2.config.n_codebooks == 6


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


def test_detect_checkpoint_type(tmp_path):
    """detect_checkpoint_type correctly identifies checkpoint formats."""
    # Single-stage AR
    model = AudioLM(ModelConfig())
    model.eval()
    p1 = tmp_path / "single.pt"
    torch.save({"model": model.state_dict(), "config": TrainConfig()}, p1)
    assert detect_checkpoint_type(str(p1)) == "single"

    # Two-stage AR
    coarse_cfg = ModelConfig(n_codebooks=2)
    fine_cfg = ModelConfig(n_codebooks=4, n_layers=coarse_cfg.n_layers // 2)
    ctf = CoarseToFineAudioLM(coarse_config=coarse_cfg, fine_config=fine_cfg)
    ctf.eval()
    p2 = tmp_path / "two_stage.pt"
    torch.save({
        "coarse": ctf.coarse.state_dict(),
        "fine": ctf.fine.state_dict(),
        "config": TrainConfig(mode="two_stage"),
    }, p2)
    assert detect_checkpoint_type(str(p2)) == "two_stage"

    # DiT
    dit = DiT(DiTConfig(latent_dim=64))
    dit.eval()
    p3 = tmp_path / "dit.pt"
    torch.save({
        "dit": dit.state_dict(),
        "ae_config": {"d_model": 64, "latent_dim": 64, "downsample": 2},
        "latent_scale": 1.0,
        "config": TrainConfig(mode="diffusion"),
    }, p3)
    assert detect_checkpoint_type(str(p3)) == "dit"


def test_legacy_gui_rejects_unlisted_checkpoint_metadata(tmp_path):
    from src.gui.inference import load_ae_checkpoint
    path = tmp_path / "extra-metadata.pt"
    torch.save({"step_date": date(2020, 1, 1)}, path)
    for load in (detect_checkpoint_type, load_checkpoint, load_ae_checkpoint):
        with pytest.raises(pickle.UnpicklingError):
            load(path)


def test_load_dit_checkpoint(tmp_path):
    """Loading a DiT checkpoint returns (DiT, None) when no AE checkpoint exists."""
    dit = DiT(DiTConfig(latent_dim=64))
    dit.eval()
    path = tmp_path / "dit.pt"
    torch.save({
        "dit": dit.state_dict(),
        "ae_config": {"d_model": 64, "latent_dim": 64, "downsample": 2},
        "latent_scale": 1.0,
        "config": TrainConfig(mode="diffusion"),
    }, path)

    loaded, ae = load_checkpoint(str(path), device="cpu")
    assert isinstance(loaded, DiT)
    assert ae is None  # no AE checkpoint sibling


def test_load_dit_checkpoint_with_ae(tmp_path):
    """Loading a DiT checkpoint with a matching ae_best.pt returns both models."""
    dit = DiT(DiTConfig(latent_dim=64))
    dit.eval()
    ae_cfg = LatentAEConfig(d_model=64, latent_dim=64, downsample=2)
    ae = LatentAE(ae_cfg)
    ae.eval()

    dit_path = tmp_path / "dit.pt"
    torch.save({
        "dit": dit.state_dict(),
        "ae_config": {"d_model": 64, "latent_dim": 64, "downsample": 2},
        "latent_scale": 1.5,
        "config": TrainConfig(mode="diffusion"),
    }, dit_path)

    ae_path = tmp_path / "ae_best.pt"
    torch.save({"model": ae.state_dict()}, ae_path)

    loaded_dit, loaded_ae = load_checkpoint(str(dit_path), device="cpu")
    assert isinstance(loaded_dit, DiT)
    assert isinstance(loaded_ae, LatentAE)


def test_load_dit_checkpoint_explicit_ae(tmp_path):
    """Passing ae_path explicitly loads the AE from that path."""
    dit = DiT(DiTConfig(latent_dim=64))
    dit.eval()
    ae_cfg = LatentAEConfig(d_model=64, latent_dim=64, downsample=2)
    ae = LatentAE(ae_cfg)
    ae.eval()

    dit_path = tmp_path / "dit.pt"
    torch.save({
        "dit": dit.state_dict(),
        "ae_config": {"d_model": 64, "latent_dim": 64, "downsample": 2},
        "latent_scale": 1.0,
        "config": TrainConfig(mode="diffusion"),
    }, dit_path)

    ae_path = tmp_path / "my_ae.pt"
    torch.save({"model": ae.state_dict()}, ae_path)

    loaded_dit, loaded_ae = load_checkpoint(str(dit_path), device="cpu", ae_path=str(ae_path))
    assert isinstance(loaded_dit, DiT)
    assert isinstance(loaded_ae, LatentAE)


def test_get_available_ae_checkpoints(tmp_path, monkeypatch):
    monkeypatch.setattr("src.gui.inference.CHECKPOINT_DIR", tmp_path)
    assert get_available_ae_checkpoints() == []

    p = tmp_path / "ae_best.pt"
    p.write_text("")
    p2 = tmp_path / "model.pt"
    p2.write_text("")
    result = get_available_ae_checkpoints()
    assert str(p) in result
    assert str(p2) not in result
