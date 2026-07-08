from __future__ import annotations

import pytest
import torch

from src.generate import sample
from src.model import AudioLM, ModelConfig, CoarseToFineAudioLM


def _tiny_model() -> AudioLM:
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


def test_cache_equivalence():
    model = _tiny_model()
    n_frames = 8

    seq_uncached = sample(
        model, n_frames, n_q=4, temperature=0, use_cache=False, device="cpu"
    )
    seq_cached = sample(
        model, n_frames, n_q=4, temperature=0, use_cache=True, device="cpu"
    )

    assert torch.equal(seq_uncached, seq_cached), (
        f"Cached and uncached sampling diverged"
    )


def test_cache_sample_shape():
    model = _tiny_model()
    # sample() now returns [n_q, n_frames].
    out = sample(model, 20, n_q=4, temperature=0.0, use_cache=True, device="cpu")
    assert out.shape == (4, 20), f"expected (4, 20), got {out.shape}"
    assert out.dtype == torch.long


def test_non_cached_unchanged():
    model = _tiny_model()
    seq = sample(model, 16, n_q=4, temperature=0.0, use_cache=False, device="cpu")
    assert seq.shape == (4, 16)


def test_two_stage_sample_shape():
    coarse_cfg = ModelConfig(
        vocab_size=1025, n_codebooks=2, d_model=64, n_heads=4, n_kv_heads=4, n_layers=2,
        d_ff=256, dropout=0.0, max_seq_len=512,
    )
    fine_cfg = ModelConfig(
        vocab_size=1025, n_codebooks=2, d_model=64, n_heads=4, n_kv_heads=4, n_layers=2,
        d_ff=256, dropout=0.0, max_seq_len=512,
    )
    model = CoarseToFineAudioLM(coarse_config=coarse_cfg, fine_config=fine_cfg)
    model.eval()
    out = sample(model, 8, n_q=4, temperature=0.0, use_cache=True, device="cpu")
    assert out.shape == (4, 8), f"expected (4, 8), got {out.shape}"
    assert out.dtype == torch.long


def test_two_stage_cache_equivalence():
    coarse_cfg = ModelConfig(
        vocab_size=1025, n_codebooks=2, d_model=64, n_heads=4, n_kv_heads=4, n_layers=2,
        d_ff=256, dropout=0.0, max_seq_len=512,
    )
    fine_cfg = ModelConfig(
        vocab_size=1025, n_codebooks=2, d_model=64, n_heads=4, n_kv_heads=4, n_layers=2,
        d_ff=256, dropout=0.0, max_seq_len=512,
    )
    model = CoarseToFineAudioLM(coarse_config=coarse_cfg, fine_config=fine_cfg)
    model.eval()
    seq_uncached = sample(model, 8, n_q=4, temperature=0.0, use_cache=False, device="cpu")
    seq_cached = sample(model, 8, n_q=4, temperature=0.0, use_cache=True, device="cpu")
    assert torch.equal(seq_uncached, seq_cached), (
        "Two-stage cached and uncached sampling diverged"
    )
