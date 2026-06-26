from __future__ import annotations

import pytest
import torch

from src.generate import sample
from src.model import AudioLM, ModelConfig


def _tiny_model() -> AudioLM:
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


def test_cache_equivalence():
    model = _tiny_model()
    torch.manual_seed(42)
    n_tokens = 32

    seq_uncached = sample(
        model, n_tokens, n_q=4, temperature=0, use_cache=False, device="cpu"
    )

    torch.manual_seed(42)
    seq_cached = sample(
        model, n_tokens, n_q=4, temperature=0, use_cache=True, device="cpu"
    )

    assert torch.equal(seq_uncached, seq_cached), (
        f"Cached and uncached sampling diverged at "
        f"position {(seq_uncached != seq_cached).nonzero(as_tuple=True)[0][0].item()}"
    )


def test_cache_sample_shape():
    model = _tiny_model()
    out = sample(model, 20, n_q=4, temperature=0.0, use_cache=True, device="cpu")
    assert out.shape == (20,), f"expected (20,), got {out.shape}"
    assert out.dtype == torch.long


def test_non_cached_unchanged():
    model = _tiny_model()
    torch.manual_seed(99)
    seq = sample(model, 16, n_q=4, temperature=0.0, use_cache=False, device="cpu")
    assert seq.shape == (16,)
