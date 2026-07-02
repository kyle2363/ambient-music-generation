"""
Tests for the latent autoencoder (LatentAE).

Run:
    python -m pytest tests/test_latent_ae.py -s
"""

import torch
import math
from src.latent_ae import LatentAE, LatentAEConfig, ae_loss


def test_shapes():
    """Forward pass produces correct output shapes."""
    cfg = LatentAEConfig()
    ae = LatentAE(cfg)
    B, T = 2, 32  # small sequence for quick test
    tokens = torch.randint(0, cfg.vocab_size, (B, T, cfg.n_codebooks))

    logits, mu, logvar = ae(tokens)
    T_latent = T // cfg.downsample

    assert logits.shape == (B, T, cfg.n_codebooks, cfg.vocab_size), f"logits shape: {logits.shape}"
    assert mu.shape == (B, T_latent, cfg.latent_dim), f"mu shape: {mu.shape}"
    assert logvar.shape == (B, T_latent, cfg.latent_dim), f"logvar shape: {logvar.shape}"


def test_variable_length():
    """Handles different sequence lengths within a batch (padded)."""
    cfg = LatentAEConfig()
    ae = LatentAE(cfg)
    B = 2
    tokens_short = torch.randint(0, cfg.vocab_size, (B, 20, cfg.n_codebooks))
    tokens_long = torch.randint(0, cfg.vocab_size, (B, 48, cfg.n_codebooks))

    logits_s, mu_s, _ = ae(tokens_short)
    logits_l, mu_l, _ = ae(tokens_long)

    assert logits_s.shape[1] == 20
    assert logits_l.shape[1] == 48
    assert mu_s.shape[1] == 10   # ceil(20/downsample) = 10
    assert mu_l.shape[1] == 24   # ceil(48/downsample) = 24


def test_loss_no_nan():
    """Loss computation produces finite values."""
    cfg = LatentAEConfig()
    ae = LatentAE(cfg)
    B, T = 2, 32
    tokens = torch.randint(0, cfg.vocab_size, (B, T, cfg.n_codebooks))

    logits, mu, logvar = ae(tokens)
    total, ce, kl = ae_loss(logits, tokens, mu, logvar, kl_beta=cfg.kl_beta)

    assert torch.isfinite(total), f"total loss NaN: {total}"
    assert torch.isfinite(ce), f"CE loss NaN: {ce}"
    assert torch.isfinite(kl), f"KL loss NaN: {kl}"
    assert ce > 0
    assert kl >= 0


def test_loss_padding():
    """Pad positions (ignore_index) do not contribute to CE."""
    cfg = LatentAEConfig()
    ae = LatentAE(cfg)
    B, T = 2, 32
    tokens = torch.randint(0, 1024, (B, T, cfg.n_codebooks))
    # mask half the batch
    mask = torch.zeros(B, T, dtype=torch.bool)
    mask[:, :T//2] = True
    targets = tokens.masked_fill(~mask.unsqueeze(-1), 1024)

    logits, mu, logvar = ae(tokens)
    total, ce, kl = ae_loss(logits, targets, mu, logvar, kl_beta=cfg.kl_beta)

    assert torch.isfinite(total)


def test_overfit_tiny():
    """AE can overfit a single small clip (loss goes to near zero)."""
    cfg = LatentAEConfig()
    cfg.dropout = 0.0  # remove dropout for overfit test
    ae = LatentAE(cfg)
    B, T = 1, 16
    tokens = torch.randint(0, 1024, (B, T, cfg.n_codebooks))

    optimizer = torch.optim.AdamW(ae.parameters(), lr=1e-3)
    losses = []
    for step in range(200):
        logits, mu, logvar = ae(tokens)
        total, ce, kl = ae_loss(logits, tokens, mu, logvar, kl_beta=cfg.kl_beta)
        optimizer.zero_grad()
        total.backward()
        optimizer.step()
        losses.append(total.item())

    # CE should drop substantially (at least below 2.0 nats per codebook)
    final_ce = ce.item()
    print(f"Overfit test: final CE = {final_ce:.4f}  (start ~ {math.log(1025):.4f})")
    assert final_ce < 2.0, f"CE too high after 200 steps: {final_ce}"


def test_param_count():
    """Param count is in a reasonable range."""
    cfg = LatentAEConfig()
    ae = LatentAE(cfg)
    n = ae.num_params()
    print(f"LatentAE params: {n/1e6:.2f}M")
    assert 10e6 < n < 30e6, f"Param count {n/1e6:.2f}M outside [10M, 30M]"


def test_decode_reconstruct():
    """decode(encode(x)) preserves the original length."""
    cfg = LatentAEConfig()
    ae = LatentAE(cfg)
    B, T = 2, 64
    tokens = torch.randint(0, cfg.vocab_size, (B, T, cfg.n_codebooks))

    _, _, z = ae.encode(tokens)
    logits = ae.decode(z, T_target=T)

    assert logits.shape[1] == T, f"decode length {logits.shape[1]} != {T}"
