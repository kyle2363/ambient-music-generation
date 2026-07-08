"""
scheduler.py — Karras sigma schedule, diffusion loss, DPM++ 2M sampler.

EDM preconditioning + Min-SNR weighting + corrected DPM++ 2M sampler.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F


# ---------------------------------------------------------------------------
#  EDM preconditioning coefficients
# ---------------------------------------------------------------------------

def edm_precondition(
    sigma: torch.Tensor,
    sigma_data: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """EDM preconditioning coefficients: c_in, c_out, c_skip.

    ``c_in``  — scales the noisy input to unit variance.
    ``c_out`` — scales the network output.
    ``c_skip`` — skip connection mixing noisy input and denoised estimate.

    ``denoised = c_skip * x + c_out * F_θ(c_in * x, σ)``
    """
    sigma = sigma.clamp(min=1e-8)
    sigma_sq = sigma ** 2
    sigma_data_sq = sigma_data ** 2
    denom = sigma_data_sq + sigma_sq
    c_in = 1.0 / denom.sqrt()
    c_out = sigma * sigma_data / denom.sqrt()
    c_skip = sigma_data_sq / denom
    return c_in, c_out, c_skip


# ---------------------------------------------------------------------------
#  Karras sigma schedule
# ---------------------------------------------------------------------------

def karras_sigmas(
    n: int,
    sigma_min: float = 0.002,
    sigma_max: float = 80.0,
    rho: float = 7.0,
    device: torch.device = torch.device("cpu"),
) -> torch.Tensor:
    """Karras noise schedule — geometric progression in sigma space.

    Returns ``[n + 2]`` sigmas descending from *sigma_max* to *sigma_min*
    (last entry is 0 as a sentinel for sampling).
    """
    ramp = torch.linspace(0, 1, n + 1, device=device)
    min_inv = sigma_min ** (1 / rho)
    max_inv = sigma_max ** (1 / rho)
    sigmas = (max_inv + ramp * (min_inv - max_inv)) ** rho
    sigmas = torch.cat([sigmas, sigmas.new_zeros(1)])
    return sigmas


# ---------------------------------------------------------------------------
#  Training noise sampling  —  LogNormal(σ; -1.4, 1.0)
# ---------------------------------------------------------------------------

def lognormal_sigma(
    batch_size: int,
    loc: float = -1.4,
    scale: float = 1.0,
    device: torch.device = torch.device("cpu"),
) -> torch.Tensor:
    """Sample noise levels from LogNormal distribution (EDM-style)."""
    log_sigma = torch.randn(batch_size, device=device) * scale + loc
    return log_sigma.exp()


# ---------------------------------------------------------------------------
#  Diffusion loss  —  EDM preconditioning + Min-SNR weighting
# ---------------------------------------------------------------------------

def diffusion_loss(
    dit: torch.nn.Module,
    x: torch.Tensor,
    sigma: torch.Tensor,
    sigma_data: float = 1.0,
    min_snr_gamma: float = 5.0,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Diffusion loss with EDM preconditioning and Min-SNR weighting.

    Parameters
    ----------
    dit : callable
        Denoising network (x, sigma) → raw prediction *F_θ* (not ε).
    x : [B, T, d]
        Clean latent (normalised to unit variance).
    sigma : [B]
        Noise levels.
    min_snr_gamma : float
        Min-SNR clipping threshold (default 5.0, from Hang et al. 2023).
    mask : [B, T] bool or None
        True=valid, False=padded (loss ignored).

    Returns
    -------
    loss : scalar tensor.
    """
    eps = torch.randn_like(x)
    x_noisy = x + sigma.view(-1, 1, 1) * eps

    # EDM preconditioning
    c_in, c_out, c_skip = edm_precondition(sigma, sigma_data)
    target = (x - c_skip.view(-1, 1, 1) * x_noisy) / c_out.view(-1, 1, 1)
    pred = dit(c_in.view(-1, 1, 1) * x_noisy, sigma)

    # Min-SNR weighting: w = min(SNR, γ) / SNR
    # Caps weight at high SNR (low σ) where ε-prediction is inherently noisy.
    snr = sigma_data ** 2 / (sigma ** 2 + 1e-8)
    w = torch.clamp(snr, max=min_snr_gamma) / snr

    loss = w.view(-1, 1, 1) * F.mse_loss(pred, target, reduction="none")

    if mask is not None:
        loss = (loss * mask.unsqueeze(-1)).sum() / (mask.sum().clamp(min=1) * loss.size(-1))
    else:
        loss = loss.mean()
    return loss


# ---------------------------------------------------------------------------
#  DPM++ 2M Karras sampler  (correct loop direction + EDM preconditioning)
# ---------------------------------------------------------------------------

@torch.no_grad()
def dpmpp_2m_karras(
    model: torch.nn.Module,
    shape: tuple[int, int, int],
    sigmas: torch.Tensor,
    sigma_data: float = 1.0,
) -> torch.Tensor:
    """DPM++ 2M Karras sampler for EDM-preconditioned ε-prediction models.

    Parameters
    ----------
    model : callable
        Denoising network (x, sigma) → raw *F_θ* (not ε).
    shape : (B, T, d)
        Output latent shape.
    sigmas : [M + 2]
        Pre-computed Karras schedule (descending), last entry = 0 sentinel.

    Returns
    -------
    x : [B, T, d] — denoised sample.
    """
    B, T, d = shape
    device = sigmas.device

    # Start from pure noise at sigma_max
    x = torch.randn(shape, device=device) * sigmas[0]

    old_denoised = None

    # Iterate from high σ to low σ (ascending index = descending σ)
    for i in range(len(sigmas) - 1):
        sigma = sigmas[i]
        sigma_next = sigmas[i + 1]

        # EDM denoising: D = c_skip * x + c_out * F_θ(c_in * x, σ)
        if sigma <= 0:
            # At σ=0 the model hasn't been trained (timestep embed → -inf)
            denoised = x
        else:
            c_in, c_out, c_skip = edm_precondition(sigma.expand(B), sigma_data)
            f_out = model(c_in.view(-1, 1, 1) * x, sigma.expand(B))
            denoised = c_skip.view(-1, 1, 1) * x + c_out.view(-1, 1, 1) * f_out

        # DPM++ 2M 2nd-order correction
        if old_denoised is not None and sigma_next > 0:
            h = (sigma / sigma_next).log()
            h_prev = ((sigmas[i - 1] + 1e-8) / (sigma + 1e-8)).log()
            r = h_prev / h
            denoised_d = (1 + 1 / (2 * r)) * denoised - (1 / (2 * r)) * old_denoised
        else:
            denoised_d = denoised

        # Update (exact 1st-order solution for constant D)
        if sigma_next == 0:
            x = denoised_d
        else:
            x = (sigma_next / sigma) * x + (1 - sigma_next / sigma) * denoised_d

        old_denoised = denoised  # store RAW denoised, not extrapolated

    return x
