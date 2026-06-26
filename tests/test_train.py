from __future__ import annotations

from pathlib import Path

import pytest
import torch

from src.model import ModelConfig
from src.train import TrainConfig, train


def test_train_smoke(monkeypatch, tmp_path):
    tiny_cfg = ModelConfig(d_model=64, n_heads=4, n_layers=2, d_ff=256, max_seq_len=512)
    monkeypatch.setattr("src.train.ModelConfig", lambda: tiny_cfg)

    cache_dir = tmp_path / "data" / "encoded_cache"
    cache_dir.mkdir(parents=True)
    for i in range(14):
        codes = torch.randint(0, 1024, (4, 75), dtype=torch.long)
        torch.save(codes, cache_dir / f"file{i}_c00.pt")

    monkeypatch.setattr("src.train.CACHE_DIR", str(cache_dir))

    out_dir = tmp_path / "checkpoints"
    log_csv = str(tmp_path / "training_log.csv")
    config = TrainConfig(
        batch_size=2,
        grad_accum=1,
        max_steps=5,
        eval_every=5,
        save_every=10,
        bf16=False,
        val_size=12,
        use_ema=True,
        eval_generate=False,
        eval_seconds=0.5,
        log_csv=log_csv,
        out_dir=str(out_dir),
        warmup_steps=1,
        seed=42,
    )

    train(config)

    assert (out_dir / "lm_best.pt").exists(), "best checkpoint not saved"
    assert Path(log_csv).exists(), "training log not created"


def test_resume_from_checkpoint(monkeypatch, tmp_path):
    tiny_cfg = ModelConfig(d_model=64, n_heads=4, n_layers=2, d_ff=256, max_seq_len=512)
    monkeypatch.setattr("src.train.ModelConfig", lambda: tiny_cfg)

    cache_dir = tmp_path / "cache"
    cache_dir.mkdir(parents=True)
    for i in range(14):
        codes = torch.randint(0, 1024, (4, 75), dtype=torch.long)
        torch.save(codes, cache_dir / f"file{i}_c00.pt")
    monkeypatch.setattr("src.train.CACHE_DIR", str(cache_dir))

    out_dir1 = tmp_path / "run1"
    config1 = TrainConfig(
        batch_size=2, grad_accum=1, max_steps=3, eval_every=3, save_every=3,
        bf16=False, val_size=12, use_ema=True, eval_generate=False,
        log_csv=str(tmp_path / "log1.csv"), out_dir=str(out_dir1),
        warmup_steps=1, seed=42,
    )
    train(config1)
    assert (out_dir1 / "lm_step3.pt").exists(), "checkpoint to resume from not created"

    out_dir2 = tmp_path / "run2"
    config2 = TrainConfig(
        batch_size=2, grad_accum=1, max_steps=5, eval_every=5, save_every=5,
        bf16=False, val_size=12, use_ema=True, eval_generate=False,
        log_csv=str(tmp_path / "log2.csv"), out_dir=str(out_dir2),
        warmup_steps=1, seed=99,
        resume=str(out_dir1 / "lm_step3.pt"),
    )
    train(config2)
    assert (out_dir2 / "lm_step5.pt").exists(), "resumed checkpoint not saved"
