"""Rectified flow: x_t = (1-t) x0 + t noise, the model predicts v = noise - x0.
Noise levels are logit-normal. An optional clean prefix is held at t = 0, kept
exactly during sampling, and excluded from the loss."""
from __future__ import annotations

import torch

EVAL_LEVELS = (.1, .3, .5, .7, .9)


def prefix_mask(batch, frames, generator, probability=.5, max_fraction=.5, device='cpu'):
    """[B, T] bool, True on clean prefix positions. Each sample has a prefix with
    `probability`, of length uniform in [1, max_fraction*T]."""
    has = torch.rand(batch, generator=generator) < probability
    length = torch.randint(1, max(2, int(frames*max_fraction)+1), (batch,), generator=generator)*has
    return (torch.arange(frames)[None] < length[:, None]).to(device)


def flow_loss(model, x0, generator, *, prefix=None, t=None):
    """Mean squared velocity error over noisy positions. t: [B] levels (default logit-normal)."""
    b, frames, _ = x0.shape
    if t is None:
        t = torch.sigmoid(torch.randn(b, generator=generator))
    noise = torch.randn(x0.shape, generator=generator)
    t, noise = t.to(x0.device), noise.to(x0.device)
    prefix = torch.zeros(b, frames, dtype=torch.bool, device=x0.device) if prefix is None else prefix
    tt = t[:, None].expand(b, frames).masked_fill(prefix, 0.)
    xt = (1-tt[..., None])*x0 + tt[..., None]*noise
    error = (model(xt, tt).float()-(noise-x0)).square().mean(-1)
    keep = (~prefix).float()
    return (error*keep).sum()/keep.sum().clamp_min(1)


@torch.no_grad()
def sample(model, frames, *, batch=1, steps=50, prefix=None, generator=None, device='cpu', dtype=None):
    """Euler sampler from t=1 to 0. prefix: scaled [B, P, dim] latents kept exactly."""
    dim = model.config.latent_dim
    x = torch.randn(batch, frames, dim, generator=generator).to(device)
    keep = torch.zeros(batch, frames, dtype=torch.bool, device=device)
    if prefix is not None:
        p = prefix.size(1)
        keep[:, :p] = True
        x[:, :p] = prefix.to(device)
    levels = torch.linspace(1., 0., steps+1, device=device)
    for i in range(steps):
        t, t_next = levels[i], levels[i+1]
        tt = torch.full((batch, frames), float(t), device=device).masked_fill(keep, 0.)
        with torch.autocast(x.device.type, dtype=dtype or torch.float32, enabled=dtype is not None):
            v = model(x, tt).float()
        x = torch.where(keep[..., None], x, x+(t_next-t)*v)
    return x


@torch.no_grad()
def sample_long(model, frames, total, *, context, batch=1, steps=50, prefix=None, generator=None, device='cpu',
                dtype=None):
    """Sliding-window generation of `total` frames: each new window keeps the last
    `context` generated frames as its clean prefix and adds frames-context new ones.
    prefix: optional scaled [B, P, dim] start, P <= frames, kept exactly."""
    if not 0 < context < frames:
        raise ValueError('context must be between 0 and the window length')
    x = sample(model, frames, batch=batch, steps=steps, prefix=prefix, generator=generator, device=device,
               dtype=dtype)
    while x.size(1) < total:
        window = sample(model, frames, batch=batch, steps=steps, prefix=x[:, -context:], generator=generator,
                        device=device, dtype=dtype)
        x = torch.cat((x, window[:, context:]), 1)
    return x[:, :total]
