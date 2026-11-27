"""Codec registry and runtime wrappers (frozen DAC-24k or EnCodec-32k).

The registry is the single place that knows sample/frame rates and vocabulary
sizes. The trainer never imports a codec runtime; it only reads cached codes.
"""
from __future__ import annotations

import math
from pathlib import Path

import torch

DAC = 'dac_24khz_8kbps_0.0.4'
ENCODEC = 'encodec_32khz'
ENCODEC_REPO = 'facebook/encodec_32khz'
ENCODEC_REVISION = 'd0c45384f6c44db055f78200cfdcb9c1c8706727'

SPECS = {
    DAC: {'sample_rate': 24000, 'frame_rate': 75, 'hop_length': 320, 'vocab_size': 1024,
          'allowed_codebooks': (2, 4, 8)},
    ENCODEC: {'sample_rate': 32000, 'frame_rate': 50, 'hop_length': 640, 'vocab_size': 2048,
              'allowed_codebooks': (4,)},
}


def codec_geometry(n_codebooks=4, model=DAC):
    """Metadata keys recorded in caches and checkpoints."""
    if model not in SPECS:
        raise ValueError(f'Unknown codec {model!r}')
    spec = SPECS[model]
    if type(n_codebooks) is not int or n_codebooks not in spec['allowed_codebooks']:
        raise ValueError(f'{model} supports {spec["allowed_codebooks"]} codebooks')
    return {'sample_rate': spec['sample_rate'], 'frame_rate': spec['frame_rate'],
            'hop_length': spec['hop_length'], 'n_codebooks': n_codebooks,
            'vocab_size': spec['vocab_size'], 'model': model}


def validate_codec_metadata(metadata):
    expected = codec_geometry(metadata.get('n_codebooks'), metadata.get('model', DAC))
    if any(metadata.get(k) != v for k, v in expected.items()):
        raise ValueError('Unsupported codec metadata')
    return expected['n_codebooks']


def same_codec_except_length_cap(a, b):
    """Evaluation-only codec comparison: everything must match except the corpus
    length cap (max_seconds_after_trim), which is outside the encoding job identity."""
    def strip(m):
        m = dict(m)
        settings = dict(m.get('encoder_settings') or {})
        settings.pop('max_seconds_after_trim', None)
        m['encoder_settings'] = settings
        return m
    return strip(a) == strip(b)


def default_codec_weights(model=DAC):
    if model == DAC:
        return Path.home()/'.cache/descript/dac/weights_24khz_8kbps_0.0.4.pth'
    if model == ENCODEC:
        from huggingface_hub import hf_hub_download
        for local in (True, False):
            try:
                hf_hub_download(ENCODEC_REPO, 'config.json', revision=ENCODEC_REVISION, local_files_only=local)
                return Path(hf_hub_download(ENCODEC_REPO, 'model.safetensors', revision=ENCODEC_REVISION,
                                            local_files_only=local))
            except Exception:
                if not local:
                    raise
    raise ValueError(f'Unknown codec {model!r}')


def load_audio(path, sample_rate, seconds=None):
    """Mono float32 [1, samples] at sample_rate; FFmpeg fallback for AAC/Opus."""
    import soundfile as sf
    try:
        with sf.SoundFile(path) as handle:
            sr = handle.samplerate
            count = math.ceil(seconds*sr) if seconds is not None else -1
            samples = handle.read(frames=count, dtype='float32', always_2d=True)
        waveform = torch.from_numpy(samples.T.copy()).mean(0, keepdim=True)
    except (RuntimeError, ValueError):
        import io
        import subprocess
        out = subprocess.run(['ffmpeg', '-v', 'error', '-i', str(path), '-f', 'wav', '-acodec', 'pcm_f32le', 'pipe:1'],
                             capture_output=True, check=True, timeout=300).stdout
        samples, sr = sf.read(io.BytesIO(out), dtype='float32', always_2d=True)
        waveform = torch.from_numpy(samples.T.copy()).mean(0, keepdim=True)
    if sr != sample_rate:
        from torchaudio.functional import resample
        waveform = resample(waveform, sr, sample_rate)
    if seconds is not None:
        waveform = waveform[:, :round(seconds*sample_rate)]
    if waveform.numel() == 0 or not torch.isfinite(waveform).all():
        raise ValueError('Audio is empty or nonfinite')
    return waveform


class EncodecCodec:
    """EnCodec-32k (MusicGen's codec): 32 kHz mono, 50 Hz, 4 x 2048 codebooks."""

    def __init__(self, metadata, *, device='cpu', weights=None):
        from .data import file_hash
        validate_codec_metadata(metadata)
        if metadata['model'] != ENCODEC:
            raise ValueError('EncodecCodec requires EnCodec metadata')
        weights = Path(weights) if weights else default_codec_weights(ENCODEC)
        if metadata.get('weights_sha256') is not None and file_hash(weights) != metadata['weights_sha256']:
            raise ValueError('EnCodec weights differ from the recorded fingerprint')
        from transformers import EncodecModel
        self.model = EncodecModel.from_pretrained(weights.parent).to(device).eval().requires_grad_(False)
        cfg = self.model.config
        if cfg.sampling_rate != 32000 or cfg.codebook_size != 2048 or cfg.audio_channels != 1:
            raise ValueError('Loaded EnCodec geometry disagrees with metadata')
        self.device, self.n_codebooks = device, metadata['n_codebooks']
        self.sample_rate, self.frame_rate, self.hop_length, self.vocab_size = 32000, 50, 640, 2048

    def load(self, path, seconds=None):
        return load_audio(path, self.sample_rate, seconds)

    @torch.inference_mode()
    def encode(self, waveform):
        """[1|B, samples] -> int64 [B, ceil(samples/640), 4]."""
        x = waveform.reshape(-1, 1, waveform.size(-1)).to(self.device).float()
        out = self.model.encode(x, bandwidth=2.2)
        codes = out.audio_codes
        if codes.size(0) != 1 or any(s is not None for s in out.audio_scales):
            raise ValueError('Unexpected chunked/normalized EnCodec output')
        return codes[0].transpose(1, 2).long()

    @torch.inference_mode()
    def decode(self, codes, *, samples=None):
        if codes.ndim != 3 or codes.shape[0] != 1 or codes.shape[-1] != self.n_codebooks or codes.dtype != torch.long:
            raise ValueError(f'Decode requires int64 codes [1, frames, {self.n_codebooks}]')
        if bool(((codes < 0) | (codes >= self.vocab_size)).any()):
            raise ValueError('Out-of-range code cannot be sent to EnCodec')
        target = codes.size(1)*self.hop_length if samples is None else samples
        if not isinstance(target, int) or not 0 < target <= codes.size(1)*self.hop_length:
            raise ValueError('Requested samples must fit the encoded frame duration')
        wav = self.model.decode(codes.transpose(1, 2)[None].to(self.device), [None])[0][0, 0].float().cpu()
        if not torch.isfinite(wav).all() or wav.numel() < target:
            raise ValueError('EnCodec returned invalid audio')
        return wav[:target]


def make_codec(metadata, *, device='cpu', weights=None):
    """Runtime codec for cache/checkpoint metadata, exposing sample/frame rates."""
    if metadata.get('model', DAC) == ENCODEC:
        return EncodecCodec(metadata, device=device, weights=weights)
    from .audio import Codec

    class DACCodec(Codec):
        sample_rate, frame_rate, hop_length, vocab_size = 24000, 75, 320, 1024
    return DACCodec(metadata, device=device, weights=weights)


def duration_frames(seconds, config):
    if not math.isfinite(seconds) or not 0 < seconds <= 30:
        raise ValueError('Total duration must be in (0, 30] seconds')
    frames = math.ceil(seconds*config.frame_rate)
    if frames+config.n_codebooks-1 > config.max_seq_len:
        raise ValueError('Requested duration exceeds checkpoint context')
    return frames


def write_wav(path, waveform, sample_rate):
    import soundfile as sf
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, waveform.numpy(), sample_rate, subtype='FLOAT')
