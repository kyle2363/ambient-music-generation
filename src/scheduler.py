"""
scheduler.py — Karras sigma schedule, diffusion loss, DPM++ 2M sampler.

Designed for ε-prediction with a Karrs sigma schedule.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F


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
    """Karrs noise schedule — geometric progression in sigma space.

    Returns ``[n + 1]`` sigmas descending from *sigma_max* to *sigma_min*
    (last entry is 0 as a sentinel for sampling).
    """
    ramp = torch.linspace(0, 1, n + 1, device=device)
    min_inv = sigma_min ** (1 / rho)
    max_inv = sigma_max ** (1 / rho)
    sigmas = (max_inv + ramp * (min_inv - max_inv)) ** rho
    sigmas = torch.cat([sigmas, sigmas.new_zeros(1)])  # add sentinel 0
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
#  Diffusion loss
# ---------------------------------------------------------------------------

def diffusion_loss(
    dit: torch.nn.Module,
    x: torch.Tensor,
    sigma: torch.Tensor,
    sigma_data: float = 1.0,
) -> torch.Tensor:
    """ε-prediction diffusion loss (unweighted, with optional EDM weighting).

    Parameters
    ----------
    dit : callable
        Denoising network (x, sigma) → ε_pred.
    x : [B, T, d]
        Clean latent (normalised to unit variance).
    sigma : [B]
        Noise levels.

    Returns
    -------
    loss : scalar tensor.
    """
    eps = torch.randn_like(x)
    x_noisy = x + sigma.view(-1, 1, 1) * eps
    eps_pred = dit(x_noisy, sigma)

    # EDM weight for ε-pred: w = (σ_data² + σ²) / σ_data²
    # Uniform weight = 1.0 is also standard for ε-pred.
    w = (sigma_data ** 2 + sigma ** 2) / (sigma_data ** 2)
    loss = w.view(-1, 1, 1) * F.mse_loss(eps_pred, eps, reduction="none")
    return loss.mean()


# ---------------------------------------------------------------------------
#  DPM++ 2M Karrs sampler (ancestral, multistep)
# ---------------------------------------------------------------------------

@torch.no_grad()
def dpmpp_2m_karras(
    model: torch.nn.Module,
    shape: tuple[int, int, int],
    sigmas: torch.Tensor,
    sigma_data: float = 1.0,
    sigma_bias: float = 1.0,  # latent scale compensation
) -> torch.Tensor:
    """DPM++ 2M Karrs sampler for ε-prediction models.

    Parameters
    ----------
    model : callable
        Denoising network (x, sigma) → ε_pred.
    shape : (B, T, d)
        Output latent shape.
    sigmas : [M + 1]
        Pre-computed Karrs schedule (descending).

    Returns
    -------
    x : [B, T, d] — denoised sample.
    """
    B, T, d = shape
    device = sigmas.device

    # Start from pure noise at sigma_max
    x = torch.randn(shape, device=device) * sigmas[0]

    # DPM++ 2M requires storing the previous denoised estimate
    old_eps = None

    # Apply the EDM preconditioning c_skip, c_out
    # For ε-prediction: D(x, σ) = x - σ * ε_pred(x, σ)  (denoised estimate)
    # This is the standard denoising step: remove noise

    for i in range(len(sigmas) - 2, -1, -1):
        # current step
        sigma = sigmas[i]
        sigma_next = sigmas[i + 1]

        # EDM-style denoising: D = x - σ * ε_pred
        h = sigma.log()
        denoised = x - sigma * model(x, sigma.expand(B))

        if old_eps is not None:
            # DPM++ 2M: use old denoised estimate for 2nd-order correction
            # h_current = h_i, h_prev = h_{i+1} (log-space step sizes)
            h_prev = sigma_next.log()
            h_current = h
            r = (h_current - h_prev) / h_current  # ratio of step sizes
            # Extrapolate: ε_θ(x_i) + r * (ε_θ(x_i) - ε_θ(x_{i+1}))
            denoised = denoised + r * (denoised - old_denoised)

        # Store for next iteration
        old_denoised = denoised
        old_eps = (x - denoised) / sigma.clamp(min=1e-8)

        # Update x along the denoised estimate
        dt = sigma_next - sigma  # negative (going to lower sigma)
        x = x + dt * (x - denoised) / sigma.clamp(min=1e-8)

        if sigma_next == 0:
            break

    return x
