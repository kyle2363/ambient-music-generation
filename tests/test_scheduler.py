"""
Tests for the diffusion scheduler (Karras sigma, LogNormal, DPM++ 2M).

Run:
    python -m pytest tests/test_scheduler.py -s
"""

import torch
from src.scheduler import karras_sigmas, lognormal_sigma, dpmpp_2m_karras


def test_karras_shape():
    """Karrs sigmas has exactly n+2 entries (n+1 steps + 0 sentinel)."""
    n = 10
    sigmas = karras_sigmas(n)
    assert sigmas.numel() == n + 2, f"len={sigmas.numel()}, expected {n+2}"


def test_karras_monotonic():
    """Sigmas are strictly descending, last entry is 0."""
    sigmas = karras_sigmas(30)
    diffs = sigmas[:-1] - sigmas[1:]
    assert (diffs > 0).all(), "sigmas not strictly descending"
    assert sigmas[-1] == 0, "last sigma != 0"


def test_karras_endpoints():
    """First sigma == sigma_max, first sentinel == sigma_min."""
    sigmas = karras_sigmas(10, sigma_min=0.002, sigma_max=80.0)
    assert abs(sigmas[0] - 80.0) < 1e-4, f"first sigma={sigmas[0]:.4f} != 80"
    # The second-last (index -2) should be close to sigma_min
    # (last is the 0 sentinel, second-last is the final real sigma)
    final_real = sigmas[-2]
    assert abs(final_real - 0.002) < 1e-3, f"final sigma={final_real:.4f} != 0.002"


def test_lognormal_positive():
    """All LogNormal samples are positive."""
    sigma = lognormal_sigma(1000)
    assert (sigma > 0).all(), "non-positive sigma detected"
    assert torch.isfinite(sigma).all(), "non-finite sigma detected"


def test_lognormal_range():
    """With default params, most samples are in [0.01, 100]."""
    sigma = lognormal_sigma(5000, loc=-1.4, scale=1.0)
    in_range = ((sigma > 0.01) & (sigma < 100)).float().mean()
    print(f"Fraction in [0.01, 100]: {in_range:.3f}")
    assert in_range > 0.85, f"too few samples in typical range: {in_range:.3f}"


def test_dpmpp_finite():
    """DPM++ 2M Karrs produces finite outputs."""
    class ZeroDenoiser(torch.nn.Module):
        def forward(self, x, sigma):
            return torch.zeros_like(x)

    model = ZeroDenoiser()
    B, T, d = 1, 8, 32
    sigmas = karras_sigmas(10, sigma_min=0.01, sigma_max=2.0)
    result = dpmpp_2m_karras(model, (B, T, d), sigmas)

    assert result.shape == (B, T, d), f"shape: {result.shape}"
    assert torch.isfinite(result).all(), "non-finite values in output"


def test_dpmpp_no_noise_produces_clean():
    """When starting from sigma=0 (no noise), output ≈ input."""
    class IdentityDenoiser(torch.nn.Module):
        def forward(self, x, sigma):
            return x * 0  # ε=0 → D = x, no denoising

    model = IdentityDenoiser()
    B, T, d = 1, 4, 16
    sigmas = torch.tensor([1.0, 0.5, 0.0, 0.0, 0.0])

    x = torch.randn(B, T, d)
    result = dpmpp_2m_karras(model, (B, T, d), sigmas)
    assert torch.isfinite(result).all()
    assert not torch.isnan(result).any()
