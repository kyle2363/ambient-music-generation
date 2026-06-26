"""test_overfit.py — Phase 6 tests: synthetic overfit, primed generation, KV-cache."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from src.model import AudioLM, ModelConfig
from src.encode import CODEBOOK_SIZE
from bench.overfit import primed_greedy_generate, overfit_train


def _tiny_config() -> ModelConfig:
    return ModelConfig(
        vocab_size=1025,
        n_codebooks=4,
        d_model=64,
        n_heads=4,
        n_layers=2,
        d_ff=256,
        dropout=0.0,
        max_seq_len=256,
    )


def _synthetic_flat(seq_len: int = 96, seed: int = 42) -> torch.Tensor:
    torch.manual_seed(seed)
    return torch.randint(0, 1024, (seq_len,), dtype=torch.long)


def test_overfit_loss_decreases():
    """Loss on a single synthetic sequence should drop substantially."""
    device = "cpu"
    seq_len = 96
    flat = _synthetic_flat(seq_len)
    model = AudioLM(_tiny_config()).to(device)

    tokens = flat.unsqueeze(0).to(device)
    pad_token = CODEBOOK_SIZE

    # Baseline loss from random init
    model.eval()
    with torch.no_grad():
        logits_init = model(tokens)[:, :-1, :]
        loss_init = F.cross_entropy(
            logits_init.reshape(-1, logits_init.size(-1)),
            tokens[:, 1:].reshape(-1),
            ignore_index=pad_token,
            label_smoothing=0.0,
        ).item()

    # Train
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.0)
    model.train()
    for step in range(1500):
        logits = model(tokens)[:, :-1, :]
        loss = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            tokens[:, 1:].reshape(-1),
            ignore_index=pad_token,
            label_smoothing=0.0,
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    final_loss = loss.item()
    # Should drop significantly — at least 10x from random baseline (~ln(1025) ≈ 6.9)
    assert final_loss < loss_init * 0.1, (
        f"loss barely decreased: {loss_init:.2f} -> {final_loss:.3f}"
    )


def test_overfit_primed_generation_matches():
    """After overfitting, primed greedy generation should match ground truth."""
    device = "cpu"
    seq_len = 96
    flat = _synthetic_flat(seq_len)
    model = AudioLM(_tiny_config()).to(device)

    overfit_train(model, flat, lr=1e-3, max_steps=1500, target_loss=0.001,
                  log_interval=500, device=device)

    model.eval()
    prefix_len = seq_len // 2
    gen_len = seq_len - prefix_len
    prefix = flat[:prefix_len].to(device)
    ground_truth = flat[prefix_len:].to(device)

    gen = primed_greedy_generate(model, prefix, gen_len, use_cache=True, device=device)
    match = (gen == ground_truth).sum().item()
    pct = 100.0 * match / gen_len

    assert pct > 70.0, (
        f"primed generation match too low: {match}/{gen_len} = {pct:.1f}%"
    )


def test_overfit_kv_cache_equivalence():
    """KV-cache and non-cached generation produce identical tokens."""
    device = "cpu"
    seq_len = 64
    flat = _synthetic_flat(seq_len)
    model = AudioLM(_tiny_config()).to(device)

    overfit_train(model, flat, lr=1e-3, max_steps=1500, target_loss=0.01,
                  log_interval=500, device=device)

    model.eval()
    prefix_len = seq_len // 3
    gen_len = seq_len - prefix_len
    prefix = flat[:prefix_len].to(device)

    gen_cached = primed_greedy_generate(model, prefix, gen_len, use_cache=True, device=device)
    gen_uncached = primed_greedy_generate(model, prefix, gen_len, use_cache=False, device=device)

    assert torch.equal(gen_cached, gen_uncached), (
        f"KV-cache divergence at position "
        f"{(gen_cached != gen_uncached).nonzero(as_tuple=True)[0][0].item()}"
    )


def test_overfit_generation_shape():
    """Primed generation returns correct number of tokens."""
    device = "cpu"
    seq_len = 64
    flat = _synthetic_flat(seq_len)
    model = AudioLM(_tiny_config()).to(device)

    overfit_train(model, flat, lr=1e-3, max_steps=500, target_loss=0.1,
                  log_interval=500, device=device)

    prefix_len = 20
    gen_len = 10
    prefix = flat[:prefix_len].to(device)

    gen = primed_greedy_generate(model, prefix, gen_len, use_cache=True, device=device)
    assert gen.shape == (gen_len,), f"expected ({gen_len},), got {gen.shape}"
    assert gen.dtype == torch.long


def test_overfit_train_history_size():
    """overfit_train returns one loss per step."""
    device = "cpu"
    flat = _synthetic_flat(48)
    model = AudioLM(_tiny_config()).to(device)

    history = overfit_train(model, flat, lr=1e-3, max_steps=10,
                            target_loss=0.0, log_interval=100, device=device)
    assert len(history) == 10


def test_overfit_imports():
    """Sanity: bench.overfit module imports cleanly."""
    import bench.overfit
    assert hasattr(bench.overfit, "run_overfit")
    assert hasattr(bench.overfit, "overfit_train")
    assert hasattr(bench.overfit, "primed_greedy_generate")
    assert hasattr(bench.overfit, "load_single_flat")
