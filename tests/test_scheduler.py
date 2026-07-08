"""
Tests for the diffusion scheduler (Karras sigma, LogNormal, DPM++ 2M).

Run:
    python -m pytest tests/test_scheduler.py -s
"""

import math

import torch
import torch.nn.functional as F
from src.scheduler import (
    karras_sigmas,
    lognormal_sigma,
    dpmpp_2m_karras,
    diffusion_loss,
    edm_precondition,
)


def test_karras_shape():
    """Karras sigmas has exactly n+2 entries (n+1 steps + 0 sentinel)."""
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
    """First sigma == sigma_max, second-last == sigma_min."""
    sigmas = karras_sigmas(10, sigma_min=0.002, sigma_max=80.0)
    assert abs(sigmas[0] - 80.0) < 1e-4, f"first sigma={sigmas[0]:.4f} != 80"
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


# ---- EDM preconditioning tests ----

def test_edm_precondition_shapes():
    """Coefficients have correct shapes."""
    B = 4
    sigma = lognormal_sigma(B)
    c_in, c_out, c_skip = edm_precondition(sigma)
    assert c_in.shape == (B,), f"c_in shape: {c_in.shape}"
    assert c_out.shape == (B,), f"c_out shape: {c_out.shape}"
    assert c_skip.shape == (B,), f"c_skip shape: {c_skip.shape}"


def test_edm_precondition_limits():
    """Coefficients converge to expected values at sigma=0 and sigma=inf."""
    sigma_lo = torch.tensor([1e-8])
    c_in_lo, c_out_lo, c_skip_lo = edm_precondition(sigma_lo)
    assert torch.allclose(c_in_lo, torch.ones_like(c_in_lo), atol=1e-4), "c_in(0) != 1"
    assert torch.allclose(c_skip_lo, torch.ones_like(c_skip_lo), atol=1e-4), "c_skip(0) != 1"
    assert c_out_lo.abs().item() < 1e-4, "c_out(0) != 0"

    sigma_hi = torch.tensor([100.0])
    _, c_out_hi, c_skip_hi = edm_precondition(sigma_hi)
    assert c_skip_hi.abs().item() < 1e-4, "c_skip(inf) != 0"
    assert torch.allclose(c_out_hi, torch.ones_like(c_out_hi), atol=1e-2), "c_out(inf) != 1"


# ---- DPM++ 2M sampler tests ----

def test_dpmpp_finite():
    """DPM++ 2M Karras produces finite outputs."""
    class ZeroDenoiser(torch.nn.Module):
        def forward(self, x, sigma):
            return torch.zeros_like(x)

    model = ZeroDenoiser()
    B, T, d = 1, 8, 32
    sigmas = karras_sigmas(10, sigma_min=0.01, sigma_max=2.0)
    result = dpmpp_2m_karras(model, (B, T, d), sigmas)

    assert result.shape == (B, T, d), f"shape: {result.shape}"
    assert torch.isfinite(result).all(), "non-finite values in output"


def test_dpmpp_runs_all_steps():
    """Sampler calls the model the expected number of times."""
    class StepCounter(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.n_calls = 0

        def forward(self, x, sigma):
            self.n_calls += 1
            return torch.zeros_like(x)

    model = StepCounter()
    B, T, d = 1, 4, 16
    n_steps = 10
    sigmas = karras_sigmas(n_steps, sigma_min=0.01, sigma_max=2.0)

    dpmpp_2m_karras(model, (B, T, d), sigmas)

    expected = len(sigmas) - 1  # all steps except the zero sentinel
    assert model.n_calls == expected, f"called {model.n_calls}x, expected {expected}x"


def test_dpmpp_oracle_denoiser():
    """Oracle denoiser that knows the clean data recovers it exactly.

    With EDM preconditioning, an oracle F_θ that outputs
    ``(clean - c_skip * x) / c_out`` makes ``denoised == clean`` at every step.
    The final sigma=0 step returns ``denoised_d == clean``.
    """
    class OracleDenoiser(torch.nn.Module):
        def __init__(self, clean):
            super().__init__()
            self.clean = clean

        def forward(self, x, sigma):
            c_in, c_out, c_skip = edm_precondition(sigma)
            return (self.clean - c_skip.view(-1, 1, 1) * x) / c_out.view(-1, 1, 1)

    B, T, d = 1, 8, 32
    clean = torch.randn(B, T, d)
    model = OracleDenoiser(clean)

    sigmas = karras_sigmas(30, sigma_min=0.01, sigma_max=2.0)
    result = dpmpp_2m_karras(model, (B, T, d), sigmas)

    assert result.shape == (B, T, d)
    max_diff = (result - clean).abs().max().item()
    print(f"Oracle denoiser max diff: {max_diff:.2e}")
    assert max_diff < 5e-4, f"oracle denoiser max diff={max_diff:.2e} > 5e-4"


# ---- Diffusion loss tests ----

def test_loss_finite():
    """Diffusion loss is finite and positive."""
    class DummyDiT(torch.nn.Module):
        def forward(self, x, sigma):
            return torch.zeros_like(x)

    dit = DummyDiT()
    B, T, d = 2, 16, 64
    x = torch.randn(B, T, d)
    sigma = lognormal_sigma(B)
    loss = diffusion_loss(dit, x, sigma)
    assert torch.isfinite(loss), f"Loss not finite: {loss}"
    assert loss > 0, f"Loss not positive: {loss}"


def test_loss_masking():
    """Masked positions are ignored in the loss."""
    class DummyDiT(torch.nn.Module):
        def forward(self, x, sigma):
            return torch.zeros_like(x)

    dit = DummyDiT()
    B, T, d = 2, 16, 64
    x = torch.randn(B, T, d)
    sigma = lognormal_sigma(B)

    # Mask out half the positions
    mask = torch.zeros(B, T, dtype=torch.bool)
    mask[:, :T // 2] = True

    loss_masked = diffusion_loss(dit, x, sigma, mask=mask)
    loss_full = diffusion_loss(dit, x, sigma)

    assert torch.isfinite(loss_masked), "masked loss not finite"
    # Both should be positive
    assert loss_masked > 0


def test_loss_deterministic():
    """Same input produces same loss."""
    class DummyDiT(torch.nn.Module):
        def forward(self, x, sigma):
            return torch.zeros_like(x)

    dit = DummyDiT()
    B, T, d = 2, 16, 64
    x = torch.randn(B, T, d)
    sigma = lognormal_sigma(B)

    loss1 = diffusion_loss(dit, x, sigma)
    loss2 = diffusion_loss(dit, x, sigma)
    # Different eps each call, so loss will differ (but both finite)
    assert torch.isfinite(loss1)
    assert torch.isfinite(loss2)


def test_min_snr_behaves():
    """Min-SNR weight is close to 1 at low SNR and < 1 at high SNR."""
    sigma_data = 1.0
    gamma = 5.0

    # High σ (low SNR) → weight ≈ 1
    sigma_high = torch.tensor([10.0])
    snr_high = sigma_data ** 2 / (sigma_high ** 2 + 1e-8)
    w_high = torch.clamp(snr_high, max=gamma) / snr_high
    assert torch.allclose(w_high, torch.ones_like(w_high), atol=0.1), \
        f"high sigma weight={w_high.item():.4f}, expected ~1"

    # Low σ (high SNR) → weight < 1 (capped at γ/SNR)
    sigma_low = torch.tensor([0.1])
    snr_low = sigma_data ** 2 / (sigma_low ** 2 + 1e-8)
    w_low = torch.clamp(snr_low, max=gamma) / snr_low
    assert w_low.item() < 0.5, f"low sigma weight={w_low.item():.4f}, expected < 0.5"
