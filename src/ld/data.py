"""Latent store for data/sao_latents_v1: training crops, fixed validation windows
and per-channel scaling. Never imports diffusers."""
from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np
import torch

from src.ar.data import fingerprint


class LatentStore:
    def __init__(self, manifest_path):
        self.path = Path(manifest_path)
        m = json.loads(self.path.read_text(encoding='utf-8'))
        body = {k: v for k, v in m.items() if k != 'fingerprint'}
        if m.get('kind') != 'sao_vae_latents' or fingerprint(body) != m.get('fingerprint'):
            raise ValueError('Latent manifest kind or fingerprint is invalid')
        self.manifest, self.dim = m, m['latent_dim']
        latents = self.path.parent/'latents.bin'
        if latents.stat().st_size != m['frames']*self.dim*2:
            raise ValueError('latents.bin size disagrees with its manifest')
        self.array = np.memmap(latents, dtype=np.float16, mode='r', shape=(m['frames'], self.dim))
        self.songs = {s['group']: s for s in m['songs']}
        self.splits = m['splits']
        self.mean = torch.tensor(m['train_stats']['mean'], dtype=torch.float32)
        self.std = torch.tensor(m['train_stats']['std'], dtype=torch.float32).clamp_min(1e-3)
        self._cdf = {}

    @property
    def fingerprint(self):
        return self.manifest['fingerprint']

    def window(self, group, start, frames):
        """Scaled float32 [frames, dim]."""
        song = self.songs[group]
        if not 0 <= start <= song['frames']-frames:
            raise ValueError('Window falls outside the recording')
        values = torch.from_numpy(np.asarray(self.array[song['offset']+start:song['offset']+start+frames], np.float32))
        return (values-self.mean)/self.std

    def unscale(self, latents):
        return latents*self.std.to(latents.device)+self.mean.to(latents.device)

    def eligible(self, split, frames):
        if (split, frames) not in self._cdf:
            ids = [g for g in self.splits[split] if self.songs[g]['frames'] >= frames]
            self._cdf[split, frames] = (ids, np.array(list(itertools.accumulate(self.songs[g]['frames']-frames+1
                                                                                  for g in ids))))
        return self._cdf[split, frames]

    def train_batch(self, batch, frames, seed, step):
        """Deterministic in (seed, step): every window position in the split is equally likely."""
        ids, cdf = self.eligible('train', frames)
        rng = np.random.default_rng([seed, step])
        picks = rng.integers(0, cdf[-1], size=batch)
        out = []
        for p in picks:
            i = int(np.searchsorted(cdf, p, side='right'))
            start = int(p - (cdf[i-1] if i else 0))
            out.append(self.window(ids[i], start, frames))
        return torch.stack(out)

    def eval_windows(self, split, frames, count):
        """Fixed: the middle window of the first `count` long-enough songs in sorted order."""
        ids = sorted(self.eligible(split, frames)[0])[:count]
        return [(g, (self.songs[g]['frames']-frames)//2) for g in ids]
