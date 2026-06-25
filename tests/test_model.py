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

from src.model import AudioLM, ModelConfig, lm_loss


# ----------------------------------------------------------------------------
#  Test 1: model builds and has a reasonable param count.
# ----------------------------------------------------------------------------
def test_model_param_count():
    config = ModelConfig()
    model = AudioLM(config)
    n = model.num_params()
    # Target ~40-80M params. Allow a range.
    assert 25e6 < n < 100e6, f"param count {n/1e6:.1f}M outside [25, 100]M range"


# ----------------------------------------------------------------------------
#  Test 2: forward pass produces correct output shape.
# ----------------------------------------------------------------------------
def test_model_forward_shape():
    config = ModelConfig()
    model = AudioLM(config)
    model.eval()
    B, T = 2, 16
    tokens = torch.randint(0, config.vocab_size, (B, T))
    with torch.no_grad():
        logits = model(tokens)
    assert logits.shape == (B, T, config.vocab_size), f"bad shape {tuple(logits.shape)}"


# ----------------------------------------------------------------------------
#  Test 3: model is causal — earlier tokens don't depend on later ones.
# ----------------------------------------------------------------------------
def test_model_causal():
    config = ModelConfig()
    model = AudioLM(config)
    model.eval()
    B, T = 1, 8
    tokens = torch.randint(0, config.vocab_size, (B, T))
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
    B, T = 2, 16
    tokens = torch.randint(0, config.vocab_size, (B, T))
    logits = model(tokens)
    targets = torch.randint(0, config.vocab_size, (B, T))
    loss = lm_loss(logits, targets)
    assert loss.dim() == 0, "loss should be scalar"
    assert torch.isfinite(loss), "loss is NaN/Inf"
