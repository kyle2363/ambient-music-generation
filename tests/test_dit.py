"""
Tests for the DiT diffusion transformer.

Run:
    python -m pytest tests/test_dit.py -s
"""

import torch
import torch.nn.functional as F
from src.dit import DiT, DiTConfig
from src.scheduler import diffusion_loss, lognormal_sigma


def test_shapes():
    """Forward pass preserves input shape."""
    cfg = DiTConfig()
    dit = DiT(cfg)
    B, T = 2, 32
    x = torch.randn(B, T, cfg.latent_dim)
    sigma = lognormal_sigma(B)
    out = dit(x, sigma)
    assert out.shape == (B, T, cfg.latent_dim), f"output shape: {out.shape}"


def test_param_count():
    """Param count is in the 180-250M range (new larger DiT)."""
    cfg = DiTConfig()
    dit = DiT(cfg)
    n = dit.num_params()
    print(f"DiT params: {n/1e6:.2f}M")
    assert 180e6 < n < 250e6, f"Param count {n/1e6:.2f}M outside [180M, 250M]"


def test_identity_init():
    """At init, AdaLN gates are zero, so block outputs ≈ block inputs."""
    cfg = DiTConfig()
    dit = DiT(cfg)
    dit.eval()

    # Check the modulation values directly: adaLN(SiLU(c)) should = 0
    # because the final Linear layer is zero-initialised.
    B = 2
    c = torch.randn(B, cfg.d_model)
    block = dit.blocks[0]
    mod = block.adaLN(c)
    print(f"AdaLN output max: {mod.abs().max().item():.2e}")
    assert mod.abs().max().item() < 1e-6, "AdaLN modulation not zero at init"

    # Verify that within a block the residual identity holds:
    # block(x, c) = x + gate1 * attn(norm1(x)) + gate2 * ff(norm2(x))
    # Since gate1 ≈ gate2 ≈ 0, we have block(x, ) = x
    scale1, shift1, gate1, scale2, shift2, gate2 = mod.chunk(6, dim=-1)
    assert gate1.abs().max().item() < 1e-6, "gate1 not zero at init"
    assert gate2.abs().max().item() < 1e-6, "gate2 not zero at init"


def test_loss_finite():
    """Diffusion loss is finite and positive."""
    cfg = DiTConfig()
    dit = DiT(cfg)
    B, T = 2, 32
    x = torch.randn(B, T, cfg.latent_dim)
    sigma = lognormal_sigma(B)
    loss = diffusion_loss(dit, x, sigma)
    assert torch.isfinite(loss), f"Loss not finite: {loss}"
    assert loss > 0, f"Loss not positive: {loss}"


def test_deterministic():
    """Same input produces same output at inference."""
    cfg = DiTConfig()
    dit = DiT(cfg)
    dit.eval()
    B, T = 2, 16
    x = torch.randn(B, T, cfg.latent_dim)
    sigma = lognormal_sigma(B)
    with torch.no_grad():
        out1 = dit(x, sigma)
        out2 = dit(x, sigma)
    assert torch.allclose(out1, out2, atol=1e-6), "DiT is not deterministic"


def test_forward_different_lengths():
    """Handles different sequence lengths."""
    cfg = DiTConfig()
    dit = DiT(cfg)
    B = 2
    x_short = torch.randn(B, 8, cfg.latent_dim)
    x_long = torch.randn(B, 64, cfg.latent_dim)
    sigma = lognormal_sigma(B)
    out_s = dit(x_short, sigma)
    out_l = dit(x_long, sigma)
    assert out_s.shape[1] == 8
    assert out_l.shape[1] == 64


def test_weighted_loss_vs_unweighted():
    """Weighted loss gives different result from unweighted."""
    cfg = DiTConfig()
    dit = DiT(cfg)
    B, T = 2, 16
    x = torch.randn(B, T, cfg.latent_dim)
    sigma = lognormal_sigma(B, loc=0.0, scale=2.0)  # wide range

    # Use EDM weight
    w = (1.0 + sigma ** 2) / 1.0
    eps = torch.randn_like(x)
    x_noisy = x + sigma.view(-1, 1, 1) * eps
    eps_pred = dit(x_noisy, sigma)
    weighted_loss = (w.view(-1, 1, 1) * F.mse_loss(eps_pred, eps, reduction="none")).mean()
    unweighted_loss = F.mse_loss(eps_pred, eps)

    assert not torch.allclose(weighted_loss, unweighted_loss, rtol=1e-2), \
        "weighted loss should differ from unweighted loss for wide sigma range"
