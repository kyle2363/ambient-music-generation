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
    # Target ~24M params with GQA 4 kv-heads + untied lm_head. Allow a range.
    assert 22e6 < n < 50e6, f"param count {n/1e6:.1f}M outside [22, 50]M range"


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
