from __future__ import annotations

import torch

RECIPE = {'version': 1, 'sample_rate': 24000, 'bin_samples': 6000,
          'fft': 2048, 'hop': 256, 'pitch_hz': [110, 2200],
          'pitch': 'nearest MIDI pitch class; summed power; L1 per bin',
          'energy': '20log10 RMS; floor -80 dBFS; train mean/std',
          'alignment': 'nonoverlapping 250ms bins, local zero-padded STFT; no cross-bin audio'}


def extract(waveform):
    """[samples] -> [bins,13]. Bin j describes [j/4,(j+1)/4)."""
    x = torch.as_tensor(waveform, dtype=torch.float32).cpu()
    if x.ndim != 1 or x.numel() == 0 or x.numel() % 6000 or not torch.isfinite(x).all():
        raise ValueError('Guide audio must be finite mono, whole quarter seconds at 24kHz')
    bins = x.reshape(-1, 6000)
    level = 20 * bins.square().mean(-1).sqrt().clamp_min(1e-4).log10()
    spectrum = torch.stft(bins, 2048, 256, window=torch.hann_window(2048),
                          center=True, pad_mode='constant', return_complex=True).abs().square().mean(-1)
    frequency = torch.fft.rfftfreq(2048, 1/24000)
    valid = (frequency >= 110) & (frequency <= 2200)
    pitch = (69 + 12*torch.log2(frequency[valid]/440)).round().long() % 12
    chroma = torch.zeros(bins.size(0), 12).scatter_add_(1, pitch.expand(bins.size(0), -1), spectrum[:, valid])
    chroma /= chroma.sum(-1, keepdim=True).clamp_min(1e-12)
    return torch.cat((chroma, level[:, None]), -1)


def fit(raw_train):
    energy = raw_train[..., 12].double()
    return {'energy_mean': float(energy.mean()), 'energy_std': max(float(energy.std(unbiased=False)), 1.0)}


def normalize(raw, stats):
    x = raw.clone()
    x[..., 12] = (x[..., 12] - stats['energy_mean']) / stats['energy_std']
    return torch.cat((x, torch.ones_like(x[..., :1])), -1)


def control(guide, condition, seed=42, prompt_bins=8):
    """Preserve prompt and joint pitch/energy distribution; scramble tail time only."""
    if guide.ndim != 3 or guide.shape[-1] != 14 or not 0 <= prompt_bins < guide.size(1):
        raise ValueError('Guide must be [batch,bins,14] with a continuation')
    x = guide.clone()
    if condition == 'shuffled':
        n = x.size(1)-prompt_bins
        if n < 2:
            raise ValueError('Shuffle requires at least two tail bins')
        permutation = torch.randperm(n, generator=torch.Generator().manual_seed(seed))
        if torch.equal(permutation, torch.arange(n)):
            permutation = permutation.roll(1)
        x[:, prompt_bins:] = guide[:, prompt_bins+permutation.to(guide.device)]
    elif condition == 'none':
        x[:, prompt_bins:] = 0
    elif condition != 'correct':
        raise ValueError('Unknown guide control')
    return x


def aligned(guide, position, steps, codebooks):
    """Input position r predicts Q[r+1,k], raw frame r-k, bin floor(4*(r-k)/75)."""
    frames = torch.arange(position, position+steps, device=guide.device)[:, None] - torch.arange(codebooks, device=guide.device)
    bins = torch.div(frames*4, 75, rounding_mode='floor')
    valid = (frames >= 0) & (bins < guide.size(1))
    features = guide[:, bins.clamp(0, guide.size(1)-1)] * valid[None, ..., None]
    return features.flatten(-2)
