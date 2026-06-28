"""test_model.py — Phase 2 tests for the Transformer LM.

Run from the project root:
    .\\.venv\\Scripts\\python.exe -m pytest tests/test_model.py -s

These tests validate the model architecture: shapes, param count, causal
masking, and forward pass. They should pass once you implement the classes
in src/model.py.
"""

from __future__ import annotations

import pytest
import torch

from src.model import AudioLM, ModelConfig, lm_loss, weighted_lm_loss
from src.model import FineAudioLM, CoarseToFineAudioLM


# ----------------------------------------------------------------------------
#  Test 1: model builds and has a reasonable param count.
# ----------------------------------------------------------------------------
def test_model_param_count():
    config = ModelConfig()
    model = AudioLM(config)
    n = model.num_params()
    # Target ~24M params with GQA 4 kv-heads + untied lm_head. Allow a range.
    # Updated upper bound for 8L/768 config (~54M).
    assert 22e6 < n < 80e6, f"param count {n/1e6:.1f}M outside [22, 80]M range"


# ----------------------------------------------------------------------------
#  Test 2: forward pass produces correct output shape.
# ----------------------------------------------------------------------------
def test_model_forward_shape():
    config = ModelConfig()
    model = AudioLM(config)
    model.eval()
    B, T, n_q = 2, 16, config.n_codebooks
    tokens = torch.randint(0, config.vocab_size, (B, T, n_q))
    with torch.no_grad():
        logits = model(tokens)
    assert logits.shape == (B, T, n_q, config.vocab_size), \
        f"bad shape {tuple(logits.shape)}"


# ----------------------------------------------------------------------------
#  Test 3: model is causal — earlier tokens don't depend on later ones.
# ----------------------------------------------------------------------------
def test_model_causal():
    config = ModelConfig()
    model = AudioLM(config)
    model.eval()
    B, T, n_q = 1, 8, config.n_codebooks
    tokens = torch.randint(0, config.vocab_size, (B, T, n_q))
    with torch.no_grad():
        logits_full = model(tokens)
        logits_prefix = model(tokens[:, :T // 2])
    # The first half of the full forward should match the prefix forward.
    diff = (logits_full[:, :T // 2] - logits_prefix).abs().max().item()
    assert diff < 1e-4, f"model is not causal: max diff {diff}"


# ----------------------------------------------------------------------------
#  Test 4: loss is a finite scalar.
# ----------------------------------------------------------------------------
def test_lm_loss_finite():
    config = ModelConfig()
    model = AudioLM(config)
    B, T, n_q = 2, 16, config.n_codebooks
    tokens = torch.randint(0, config.vocab_size, (B, T, n_q))
    logits = model(tokens)
    targets = torch.randint(0, config.vocab_size, (B, T, n_q))
    loss = lm_loss(logits, targets)
    assert loss.dim() == 0, "loss should be scalar"
    assert torch.isfinite(loss), "loss is NaN/Inf"


# ----------------------------------------------------------------------------
#  Test 5: weighted_lm_loss produces a scalar.
# ----------------------------------------------------------------------------
def test_weighted_lm_loss_finite():
    logits = torch.randn(2, 8, 4, 1025)
    targets = torch.randint(0, 1024, (2, 8, 4))
    loss = weighted_lm_loss(logits, targets, weights=[1.0, 1.5, 2.0, 2.5])
    assert loss.dim() == 0, "loss should be scalar"
    assert torch.isfinite(loss), "loss is NaN/Inf"
    # With uniform weights and no label smoothing it should match unweighted
    loss_uniform = weighted_lm_loss(logits, targets, weights=[1, 1, 1, 1],
                                    label_smoothing=0.0)
    loss_ref = lm_loss(logits, targets, label_smoothing=0.0)
    assert abs(loss_uniform.item() - loss_ref.item()) < 1e-4


# ----------------------------------------------------------------------------
#  Test 6: FineAudioLM builds and produces correct shapes.
# ----------------------------------------------------------------------------
def test_fine_audio_lm_build():
    coarse_cfg = ModelConfig(n_codebooks=2, d_model=64, n_heads=4, n_layers=2, d_ff=256)
    fine_cfg = ModelConfig(n_codebooks=2, d_model=64, n_heads=4, n_layers=2, d_ff=256)
    fine = FineAudioLM(config=fine_cfg, coarse_d_model=64)
    B, T = 2, 8
    tokens = torch.randint(0, coarse_cfg.vocab_size, (B, T, 2))
    coarse_hidden = torch.randn(B, T, 64)
    h = fine.body_forward(tokens, coarse_hidden=coarse_hidden)
    # h should be [B, T_prefix+T, d] = [B, 2T, d]
    assert h.shape == (B, 2 * T, 64), f"expected (B, {2*T}, 64), got {tuple(h.shape)}"


# ----------------------------------------------------------------------------
#  Test 7: FineAudioLM forward produces correct output shape.
# ----------------------------------------------------------------------------
def test_fine_audio_lm_forward_shape():
    fine = FineAudioLM(
        config=ModelConfig(n_codebooks=2, d_model=64, n_heads=4, n_layers=2, d_ff=256),
        coarse_d_model=64,
    )
    fine.eval()
    B, T = 2, 8
    tokens = torch.randint(0, 1025, (B, T, 2))
    coarse_hidden = torch.randn(B, T, 64)
    with torch.no_grad():
        logits = fine(tokens, coarse_hidden=coarse_hidden)
    assert logits.shape == (B, T, 2, 1025), f"bad shape {tuple(logits.shape)}"


# ----------------------------------------------------------------------------
#  Test 8: CoarseToFineAudioLM builds, param count, forward shape.
# ----------------------------------------------------------------------------
def test_coarse_to_fine_param_count():
    coarse_cfg = ModelConfig(n_codebooks=2, d_model=64, n_heads=4, n_layers=2, d_ff=256)
    fine_cfg = ModelConfig(n_codebooks=2, d_model=64, n_heads=4, n_layers=2, d_ff=256)
    model = CoarseToFineAudioLM(coarse_config=coarse_cfg, fine_config=fine_cfg)
    n = model.num_params()
    # Two tiny models should be in a reasonable range
    assert 0.1e6 < n < 10e6, f"param count {n/1e6:.1f}M outside expected range"


def test_coarse_to_fine_forward_shape():
    coarse_cfg = ModelConfig(n_codebooks=2, d_model=64, n_heads=4, n_layers=2, d_ff=256)
    fine_cfg = ModelConfig(n_codebooks=2, d_model=64, n_heads=4, n_layers=2, d_ff=256)
    model = CoarseToFineAudioLM(coarse_config=coarse_cfg, fine_config=fine_cfg)
    model.eval()
    B, T = 2, 8
    tokens = torch.randint(0, 1025, (B, T, 4))
    with torch.no_grad():
        logits = model(tokens)
    assert logits.shape == (B, T, 4, 1025), f"bad shape {tuple(logits.shape)}"
    # Config should report n_codebooks=4 for compatibility
    assert model.config.n_codebooks == 4
