"""
encode.py — Phase 1: Audio tokenization pipeline.
Now uses Descript Audio Codec (DAC) 24kHz variant.
"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import torch
import torchaudio
import numpy as np


# ============================================================================
#  GLOBAL CONFIG
# ============================================================================
SAMPLE_RATE: int = 24_000
MONO: bool = True
LM_N_CODEBOOKS: int = 4
CODEBOOK_SIZE: int = 1024
FRAME_RATE: int = 75
TARGET_BANDWIDTH: float = 6.0


# ============================================================================
#  load_audio
# ============================================================================
def load_audio(
    path: str | Path,
    sample_rate: int = SAMPLE_RATE,
    mono: bool = MONO,
) -> Tuple[torch.Tensor, int]:
    try:
        waveform, sr_orig = torchaudio.load(str(path))
    except:
        import librosa
        y, sr_orig = librosa.load(str(path), sr=None, mono=False)
        waveform = torch.from_numpy(y)
        if waveform.ndim == 1:
            waveform = waveform.unsqueeze(0)
    waveform = waveform.float()
    if mono and waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)

    waveform = torchaudio.functional.resample(waveform, int(sr_orig), sample_rate)

    if waveform.abs().max() > 1.0:
        waveform = waveform / waveform.abs().max()

    return waveform, sample_rate


# ============================================================================
#  _get_model  (helper, used by encode/decode)
# ============================================================================
_MODEL_CACHE: dict[str, "DAC"] = {}

def clear_model_cache() -> None:
    """Delete cached DAC model to free GPU memory."""
    global _MODEL_CACHE
    for key, model in list(_MODEL_CACHE.items()):
        if hasattr(model, 'parameters'):
            model.cpu()
        del model
    _MODEL_CACHE.clear()
    import gc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()

def _get_model(device: torch.device | str = "cpu") -> "torch.nn.Module":
    from dac.model import DAC

    device_key = str(device)
    if device_key in _MODEL_CACHE:
        return _MODEL_CACHE[device_key]

    import dac.utils
    model_path = dac.utils.download(model_type="24khz")
    model = DAC.load(model_path)
    model.eval()
    model.to(device)
    _MODEL_CACHE[device_key] = model
    return model


# ============================================================================
#  encode_audio
# ============================================================================
def encode_audio(
    wav: torch.Tensor,
    sample_rate: int,
    device: torch.device | str = "cpu",
    bandwidth: float = 6.0,
) -> torch.Tensor:
    """Encode one or several audio clips with DAC.

    Input shape conventions:
        [T]              -> single mono clip  (treated as batch=1)
        [1, T]           -> single mono clip  (treated as batch=1)
        [B, 1, T]        -> batch of B mono clips

    Returns: codes of shape [B, n_q, T_frames] (always 3-D, long).
    """
    if wav.ndim == 1:
        wav = wav.unsqueeze(0).unsqueeze(0)        # [1, 1, T]
    elif wav.ndim == 2:
        wav = wav.unsqueeze(0)                      # [1, 1, T]
    assert wav.ndim == 3, f"encode_audio expects [T], [1,T], or [B,1,T]; got {tuple(wav.shape)}"
    assert wav.shape[1] == 1, "encode_audio expects mono waveforms"

    if sample_rate != 24000:
        wav = torchaudio.functional.resample(wav, sample_rate, 24000)

    model = _get_model(device)

    x = wav.to(device)
    x = model.preprocess(x, model.sample_rate)

    with torch.no_grad():
        _, codes, _, _, _ = model.encode(x, n_quantizers=LM_N_CODEBOOKS)

    return codes.cpu()


# ============================================================================
#  decode_audio
# ============================================================================
def decode_audio(
    codes: torch.Tensor,
    sample_rate: int = SAMPLE_RATE,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    codes = codes.to(device=device, dtype=torch.long)
    model = _get_model(device)

    with torch.no_grad():
        z_q, _, _ = model.quantizer.from_codes(codes)
        wav = model.decode(z_q)
        wav = wav.squeeze(0)

    if sample_rate != 24000:
        wav = torchaudio.functional.resample(wav, 24000, sample_rate)
    return wav.cpu()


# ============================================================================
#  save_audio
# ============================================================================
def save_audio(
    wav: torch.Tensor,
    path: str | Path,
    sample_rate: int = SAMPLE_RATE,
) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    if wav.ndim == 1:
        wav = wav.unsqueeze(0)
    assert wav.ndim == 2, "save_audio expects [C, T] or [T]"

    wav = wav.clamp(-1, 1)

    import soundfile as sf
    sf.write(str(path), wav.cpu().numpy().T, sample_rate)


# ============================================================================
#  CLI helper (optional, for manual round-trip experiments)
# ============================================================================
def _cli() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="DAC audio round-trip")
    parser.add_argument("--in", dest="input_path", required=True,
                        help="Input audio file path")
    parser.add_argument("--out", default="out.wav",
                        help="Output .wav path (default: out.wav)")
    parser.add_argument("--sr", type=int, default=SAMPLE_RATE,
                        help=f"Sample rate (default: {SAMPLE_RATE})")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu",
                        help="Device: cuda or cpu (default: auto)")

    args = parser.parse_args()

    wav, sr = load_audio(args.input_path, sample_rate=args.sr)

    codes = encode_audio(wav, sr, device=args.device)

    recon = decode_audio(codes, sample_rate=args.sr, device=args.device)

    save_audio(recon, args.out, args.sr)

    print(f"orig samples={wav.shape[-1]}  recon={recon.shape[-1]}"
          f"  codes shape={tuple(codes.shape)}")


if __name__ == "__main__":
    _cli()
