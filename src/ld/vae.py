"""Frozen Stable Audio Open VAE: stereo 44.1 kHz audio <-> 64-channel latents
at 44100/2048 = 21.53 latents per second.

Weights are the `vae` folder of stabilityai/stable-audio-open-1.0. The model is
gated on Hugging Face (Stability AI Community License): accept the terms on the
model page while signed in, then fetch only that folder yourself:

    .venv-ar/Scripts/hf.exe download stabilityai/stable-audio-open-1.0 --include "vae/*"

Nothing here downloads it. diffusers is imported only when a VAE is built, so
it stays out of any trainer's imports.
"""
from __future__ import annotations

import io
import math
from pathlib import Path
import subprocess

import torch

REPO = 'stabilityai/stable-audio-open-1.0'
WEIGHTS_NAME = 'diffusion_pytorch_model.safetensors'
GEOMETRY = {'sample_rate': 44100, 'channels': 2, 'latent_dim': 64, 'hop_length': 2048}


def default_vae_dir():
    """The `vae` folder in the local Hugging Face cache; never downloads."""
    from huggingface_hub import snapshot_download
    try:
        root = Path(snapshot_download(REPO, allow_patterns=['vae/*'], local_files_only=True))
    except Exception as error:
        raise FileNotFoundError(f'{REPO} is not in the local Hugging Face cache; see src/ld/vae.py') from error
    if not (root/'vae'/WEIGHTS_NAME).is_file():
        raise FileNotFoundError(f'{root/"vae"} holds no {WEIGHTS_NAME}; see src/ld/vae.py')
    return root/'vae'


def load_stereo(path):
    """Decode a recording -> (float32 [2, samples], native sample rate). Mono is
    copied to both channels; FFmpeg handles what libsndfile cannot (AAC)."""
    import soundfile as sf
    try:
        values, rate = sf.read(path, dtype='float32', always_2d=True)
    except (RuntimeError, ValueError, sf.LibsndfileError):
        out = subprocess.run(['ffmpeg', '-v', 'error', '-i', str(path), '-f', 'wav', '-acodec', 'pcm_f32le', 'pipe:1'],
                             capture_output=True, check=True, timeout=3600).stdout
        values, rate = sf.read(io.BytesIO(out), dtype='float32', always_2d=True)
    waveform = torch.from_numpy(values.T.copy())
    if waveform.size(0) == 1:
        waveform = waveform.repeat(2, 1)
    if waveform.size(0) != 2:
        raise ValueError(f'Expected mono or stereo audio, got {waveform.size(0)} channels: {path}')
    if not waveform.numel() or not torch.isfinite(waveform).all():
        raise ValueError(f'Empty or nonfinite recording: {path}')
    return waveform, int(rate)


class OobleckVAE:
    """strict=True requires Stable Audio Open's geometry; tests pass strict=False
    with a tiny randomly initialised model."""

    def __init__(self, vae_dir=None, *, device='cpu', strict=True):
        from diffusers import AutoencoderOobleck
        from src.ar.data import file_hash
        path = Path(vae_dir) if vae_dir else default_vae_dir()
        self.model = AutoencoderOobleck.from_pretrained(path).to(device).eval().requires_grad_(False)
        cfg = self.model.config
        self.sample_rate, self.channels = cfg.sampling_rate, cfg.audio_channels
        self.latent_dim, self.hop_length = cfg.decoder_input_channels, math.prod(cfg.downsampling_ratios)
        found = {'sample_rate': self.sample_rate, 'channels': self.channels,
                 'latent_dim': self.latent_dim, 'hop_length': self.hop_length}
        if cfg.encoder_hidden_size != 2*self.latent_dim:  # the encoder emits mean and scale
            raise ValueError('VAE encoder and decoder disagree on the latent size')
        if strict and found != GEOMETRY:
            raise ValueError(f'Loaded VAE geometry {found} is not Stable Audio Open\'s {GEOMETRY}')
        self.device = device
        self.weights_sha256 = file_hash(path/WEIGHTS_NAME)

    @torch.inference_mode()
    def encode(self, waveform):
        """float [channels, samples] -> float32 [ceil(samples/hop), latent_dim], the
        posterior mean. A final partial hop is zero-padded before encoding."""
        if waveform.ndim != 2 or waveform.size(0) != self.channels or waveform.size(1) < 1:
            raise ValueError(f'Encode requires audio [{self.channels}, samples]')
        pad = -waveform.size(1) % self.hop_length
        x = torch.nn.functional.pad(waveform.float(), (0, pad))[None].to(self.device)
        latents = self.model.encode(x).latent_dist.mode()[0].T.float().cpu()
        if latents.shape != (x.size(-1)//self.hop_length, self.latent_dim) or not torch.isfinite(latents).all():
            raise ValueError('VAE returned invalid latents')
        return latents

    @torch.inference_mode()
    def decode(self, latents, *, samples=None):
        """float [frames, latent_dim] -> float32 [channels, samples] (default frames*hop)."""
        if latents.ndim != 2 or latents.size(1) != self.latent_dim or latents.size(0) < 1:
            raise ValueError(f'Decode requires latents [frames, {self.latent_dim}]')
        target = latents.size(0)*self.hop_length if samples is None else samples
        if not isinstance(target, int) or not 0 < target <= latents.size(0)*self.hop_length:
            raise ValueError('Requested samples must fit the latent duration')
        wav = self.model.decode(latents.T[None].float().to(self.device)).sample[0].float().cpu()
        if wav.size(-1) < target or not torch.isfinite(wav).all():
            raise ValueError('VAE returned invalid audio')
        return wav[:, :target]
