from __future__ import annotations

import math
from pathlib import Path

import torch

from .data import default_codec_weights, file_hash, validate_codec_metadata


def validate_codec(codec, weights=None):
    weights = Path(weights) if weights else default_codec_weights()
    validate_codec_metadata(codec)
    if not weights.is_file() or file_hash(weights) != codec.get('weights_sha256'):
        raise ValueError('DAC weights are missing or differ from the checkpoint codec fingerprint')
    return weights


class Codec:
    def __init__(self, metadata, *, device='cpu', weights=None):
        from dac.model import DAC
        path = validate_codec(metadata, weights)
        self.n_codebooks = metadata['n_codebooks']
        self.device = device
        self.model = DAC.load(path).to(device).eval().requires_grad_(False)
        if self.model.sample_rate != 24000 or self.model.hop_length != 320 or self.model.codebook_size != 1024:
            raise ValueError('Loaded codec geometry disagrees with metadata')
        if self.model.n_codebooks < self.n_codebooks:
            raise ValueError('Loaded codec has too few codebooks')

    def load(self, path, seconds=None):
        import soundfile as sf
        try:
            with sf.SoundFile(path) as handle:
                sr = handle.samplerate
                count = math.ceil(seconds*sr) if seconds is not None else -1
                samples = handle.read(frames=count, dtype='float32', always_2d=True)
            waveform = torch.from_numpy(samples.T.copy()).mean(0, keepdim=True)
        except (RuntimeError, ValueError):
            import librosa
            samples, sr = librosa.load(path, sr=None, mono=True, duration=seconds)
            waveform = torch.from_numpy(samples).unsqueeze(0)
        if sr != 24000:
            from torchaudio.functional import resample
            waveform = resample(waveform, sr, 24000)
        if seconds is not None:
            waveform = waveform[:, :round(seconds*24000)]
        if waveform.numel() == 0 or not torch.isfinite(waveform).all():
            raise ValueError('Prompt audio is empty or nonfinite')
        return waveform

    @torch.inference_mode()
    def encode(self, waveform):
        x = self.model.preprocess(waveform.unsqueeze(0).to(self.device), 24000)
        _, codes, _, _, _ = self.model.encode(x, n_quantizers=self.n_codebooks)
        return codes.transpose(1, 2).long()

    @torch.inference_mode()
    def decode(self, codes, *, samples=None, n_codebooks=None):
        if codes.ndim != 3 or codes.shape[0] != 1 or codes.shape[-1] != self.n_codebooks or codes.dtype != torch.long:
            raise ValueError(f'Decode requires int64 codes [1, frames, {self.n_codebooks}]')
        if bool(((codes < 0) | (codes >= 1024)).any()):
            raise ValueError('Out-of-range code cannot be sent to DAC')
        n_codebooks = self.n_codebooks if n_codebooks is None else n_codebooks
        if type(n_codebooks) is not int or not 1 <= n_codebooks <= self.n_codebooks:
            raise ValueError(f'n_codebooks must be between one and {self.n_codebooks}')
        z, _, _ = self.model.quantizer.from_codes(codes[..., :n_codebooks].transpose(1, 2).to(self.device))
        target = codes.size(1)*320 if samples is None else samples
        if not isinstance(target, int) or not 0 < target <= codes.size(1)*320:
            raise ValueError('Requested samples must fit the encoded frame duration')
        # DAC's odd decoder stride (5) produces 8 fewer samples than T*320.
        # Extend the continuous boundary by one frame, then trim. Do not invent
        # a discrete code, clamp an invalid code, or append silent waveform data.
        length = codes.size(1)
        for stride in self.model.decoder_rates:
            length = length*stride-(stride % 2)
        if length < target:
            extra = math.ceil((target-length)/320)
            z = torch.nn.functional.pad(z, (0, extra), mode='replicate')
        wav = self.model.decode(z)[0, 0].float().cpu()
        if not torch.isfinite(wav).all():
            raise ValueError('DAC returned nonfinite audio')
        if wav.numel() < target:
            raise ValueError('DAC decoder geometry does not match metadata')
        return wav[:target]


def duration_frames(seconds, config):
    if not math.isfinite(seconds) or not 0 < seconds <= 30:
        raise ValueError('Total duration must be in (0, 30] seconds')
    frames = math.ceil(seconds*75)
    if frames+config.n_codebooks-1 > config.max_seq_len:
        raise ValueError('Requested duration exceeds checkpoint context')
    return frames


def write_wav(path, waveform):
    import soundfile as sf
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, waveform.numpy(), 24000, subtype='FLOAT')


def audio_summary(waveform):
    x = waveform.float()
    spectrum = torch.fft.rfft(x).abs()
    frequency = torch.linspace(0, 12000, spectrum.numel())
    return {'rms': x.square().mean().sqrt().item(), 'peak': x.abs().max().item(),
            'clipped_fraction': (x.abs() >= 1).float().mean().item(),
            'spectral_centroid_hz': ((spectrum*frequency).sum()/spectrum.sum().clamp_min(1e-12)).item()}


def quiet_summary(waveform, sample_rate, *, threshold_db=-45.0, window_seconds=0.25):
    """Share of 250 ms windows below -45 dBFS RMS, overall and in the last half.
    A collapse diagnostic for routine samples, not a quality score."""
    x = waveform.float().flatten()
    width = max(1, round(window_seconds*sample_rate))
    n = x.numel()//width
    if n == 0:
        return {'quiet_fraction': 0.0, 'quiet_fraction_second_half': 0.0}
    rms = x[:n*width].view(n, width).square().mean(1).sqrt()
    quiet = (20*torch.log10(rms.clamp_min(1e-9)) < threshold_db).float()
    return {'quiet_fraction': quiet.mean().item(), 'quiet_fraction_second_half': quiet[n//2:].mean().item()}


def code_summary(codes):
    if codes.size(1) == 0:
        return []
    result = []
    for k in range(codes.shape[-1]):
        values = codes[..., k].flatten().cpu()
        counts = torch.bincount(values, minlength=1024).float()
        p = counts/counts.sum()
        result.append({'unique_codes': int((counts > 0).sum()),
                       'entropy_bits': float(-(p[p>0]*p[p>0].log2()).sum()),
                       'max_code_fraction': float(p.max()),
                       'adjacent_repeat_fraction': float((codes[:, 1:, k] == codes[:, :-1, k]).float().mean()) if codes.size(1)>1 else 0.0})
    return result
