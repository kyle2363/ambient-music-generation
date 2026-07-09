from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from src.model import ModelConfig
from src.train import TrainConfig, train
from src.encode import CODEBOOK_SIZE


def _make_fake_cache(cache_dir: Path, n_songs: int = 3) -> None:
    """Create a minimal cache.bin + cache.index.json for smoke tests.

    Each fake song has 100 frames × n_q=4 codes.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    bin_path = cache_dir / "cache.bin"
    n_q = 4
    songs = []
    offset = 0
    with open(bin_path, "wb") as f:
        for i in range(n_songs):
            T = 100
            codes = np.random.randint(0, 1024, (T, n_q)).astype(np.int16)
            f.write(codes.tobytes())
            songs.append({"stem": f"song{i:03d}", "offset": offset, "T": T, "rms": 0.1})
            offset += T
    meta = {"n_q": n_q, "dtype": "int16", "frames": offset, "songs": songs}
    idx_path = cache_dir / "cache.index.json"
    with open(idx_path, "w") as f:
        json.dump(meta, f)


def test_train_smoke(monkeypatch, tmp_path):
    tiny_cfg = ModelConfig(d_model=64, n_heads=4, n_kv_heads=4, n_layers=2, d_ff=256, max_seq_len=2048)
    monkeypatch.setattr("src.train.ModelConfig", lambda **kw: tiny_cfg)

    cache_dir = tmp_path / "data" / "encoded_cache"
    _make_fake_cache(cache_dir, n_songs=3)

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
        val_size=0,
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
    tiny_cfg = ModelConfig(d_model=64, n_heads=4, n_kv_heads=4, n_layers=2, d_ff=256, max_seq_len=2048)
    monkeypatch.setattr("src.train.ModelConfig", lambda **kw: tiny_cfg)

    cache_dir = tmp_path / "cache"
    _make_fake_cache(cache_dir, n_songs=3)
    monkeypatch.setattr("src.train.CACHE_DIR", str(cache_dir))

    out_dir1 = tmp_path / "run1"
    config1 = TrainConfig(
        batch_size=2, grad_accum=1, max_steps=3, eval_every=3, save_every=3,
        bf16=False, val_size=0, use_ema=True, eval_generate=False,
        log_csv=str(tmp_path / "log1.csv"), out_dir=str(out_dir1),
        warmup_steps=1, seed=42,
    )
    train(config1)
    assert (out_dir1 / "lm_step3.pt").exists(), "checkpoint to resume from not created"

    out_dir2 = tmp_path / "run2"
    config2 = TrainConfig(
        batch_size=2, grad_accum=1, max_steps=5, eval_every=5, save_every=5,
        bf16=False, val_size=0, use_ema=True, eval_generate=False,
        log_csv=str(tmp_path / "log2.csv"), out_dir=str(out_dir2),
        warmup_steps=1, seed=99,
        resume=str(out_dir1 / "lm_step3.pt"),
    )
    train(config2)
    assert (out_dir2 / "lm_step5.pt").exists(), "resumed checkpoint not saved"
