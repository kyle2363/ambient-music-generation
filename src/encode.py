"""
encode.py — Phase 1: Audio tokenization pipeline (classroom assignment).

============================================================================
  HOW TO USE THIS FILE
============================================================================
This is a SKELETON. Every function body is a `raise NotImplementedError`
followed by a detailed IMPLEMENTATION GUIDE in a triple-quoted block.
Read the guide, delete the `raise` line, and write your own code where the
guide says "YOUR CODE HERE".

Goal: build a working EnCodec encode/decode round-trip on 24 kHz mono audio.

Pipeline:
    load_audio  : file path  -> torch.Tensor [1, T] @ 24 kHz
    encode_audio: wav Tensor -> int codes   [1, n_q, T_frames]
    decode_audio: int codes  -> wav Tensor  [1, T]
    save_audio  : wav Tensor -> .wav file

Run the round-trip test once you're done:
    .\.venv\Scripts\python.exe -m pytest tests/test_roundtrip.py -s

Tip: EnCodec model weights download on first use (~80 MB) and are cached
under the torch hub dir. The first run needs internet.
============================================================================
"""

from __future__ import annotations

# --- standard library -------------------------------------------------------
from pathlib import Path
from typing import Tuple

# --- third party ------------------------------------------------------------
# These imports are safe to leave at module top — they only fail if deps are
# missing, which the test suite will report cleanly.
import torch
import torchaudio
import numpy as np

# EnCodec is imported lazily inside `_get_model` so that simply importing this
# module doesn't trigger an 80 MB weight download. See the guide in
# `_get_model` for why and how.


# ============================================================================
#  GLOBAL CONFIG  — keep these in one place so later phases can import them.
# ============================================================================
SAMPLE_RATE: int = 24_000          # EnCodec 24 kHz model's native rate
TARGET_BANDWIDTH: float = 6.0     # kbps -> n_q = 8 codebooks for round-trip
MONO: bool = True                  # mean-mix to mono
# Number of codebooks the LM will eventually use (n_q=4 in MusicGen-small).
# Phase 1 encode uses n_q derived from TARGET_BANDWIDTH (=8), so this constant
# is here for reference / later phases only.
LM_N_CODEBOOKS: int = 4
CODEBOOK_SIZE: int = 1024          # EnCodec vocabulary size (fixed)


# ============================================================================
#  load_audio
# ============================================================================
def load_audio(
    path: str | Path,
    sample_rate: int = SAMPLE_RATE,
    mono: bool = MONO,
) -> Tuple[torch.Tensor, int]:
    """Load any common audio file and return a mono waveform resampled to
    `sample_rate`.

    Parameters
    ----------
    path : str | Path
        File path. Should accept .wav, .mp3, .flac, .ogg, ... Support for
        non-wav formats depends on what backends torchaudio/librosa find
        (typically ffmpeg). If torchaudio fails on mp3, fall back to librosa.
    sample_rate : int
        Desired output sample rate. Pass 24000 to match EnCodec directly.
    mono : bool
        If True, average multiple channels down to a single channel.

    Returns
    -------
    wav : torch.Tensor  shape [1, T]   dtype float32, values in [-1, 1]
    sr   : int           the *output* sample rate (== sample_rate)

    ------------------------------------------------------------------
    IMPLEMENTATION GUIDE
    ------------------------------------------------------------------
    1. Use `torchaudio.load(str(path))` -> (waveform [C, T_orig], sr_orig).
       Wrap in try/except. torchaudio handles many formats via ffmpeg/soundfile.
    2. If torchaudio raises (common for some mp3 builds), fall back to librosa:
           import librosa
           y, sr_orig = librosa.load(str(path), sr=None, mono=False)
           waveform = torch.from_numpy(y)                 # may be [T] or [C,T]
           if waveform.ndim == 1: waveform = waveform.unsqueeze(0)
       librosa reads virtually everything via soundfile/audioread.
    3. Convert to float32 if not already:        waveform = waveform.float()
    4. If mono and waveform.shape[0] > 1:
           waveform = waveform.mean(dim=0, keepdim=True)   # -> [1, T_orig]
       If mono and already [1, T_orig], leave it.
       If not mono but you want to keep multichannel, skip this. (Our config
       is MONO=True, so we always collapse.)
    5. Resample if sr_orig != sample_rate:
           # Option A (torchaudio, fast, on tensor):
           waveform = torchaudio.functional.resample(
               waveform, sr_orig, sample_rate)
           # Option B (librosa, high quality): librosa.resample on numpy,
           # then back to tensor. Option A is fine for this project.
    6. Guard against clipping/out-of-range: normalize so max abs == 1 only
       if it exceeds 1. EnCodec expects roughly [-1, 1]:
           if waveform.abs().max() > 1.0:
               waveform = waveform / waveform.abs().max()
    7. Return waveform, sample_rate   # waveform shape [1, T]

    Edge cases to handle (the test suite checks some of these):
    - Path doesn't exist  -> raise FileNotFoundError with a clear message.
    - Empty / corrupt file -> let the underlying loader raise; don't swallow.
    - Already at target sr -> skip resample (keeps audio exact).
    """
    try:
        waveform , sr_orig = torchaudio.load(str(path))
    except:
        print("load error with torch audio")
        import librosa
        y, sr_orig = librosa.load(str(path), sr=None, mono= False)
        waveform = torch.from_numpy(y)
        if waveform.ndim == 1: 
            waveform = waveform.unsqueeze(0)
    waveform = waveform.float()
    if(mono and waveform.shape[0]>1):
        waveform = waveform.mean(dim=0, keepdim=True)

    waveform = torchaudio.functional.resample(waveform, int(sr_orig), sample_rate)

    if(waveform.abs().max() > 1.0):
        waveform = waveform / waveform.abs().max()


    return waveform, sample_rate


# ============================================================================
#  _get_model  (helper, used by encode/decode)
# ============================================================================
_MODEL_CACHE: dict[str, "EncodecModel"] = {}

def _get_model(device: torch.device | str = "cpu") -> "torch.nn.Module":
    device_key = str(device)
    if device_key in _MODEL_CACHE:
        return _MODEL_CACHE[device_key]

    from encodec.model import EncodecModel

    model = EncodecModel.encodec_model_24khz()
    model.set_target_bandwidth(TARGET_BANDWIDTH)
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
    bandwidth: float = TARGET_BANDWIDTH,
) -> torch.Tensor:
    """Encode a mono waveform into EnCodec discrete integer codes.

    Parameters
    ----------
    wav : torch.Tensor  shape [1, T] or [T]
        Float32 waveform in ~[-1, 1]. Must be mono. [T] is accepted and
        treated as a single-channel signal.
    sample_rate : int
        Sample rate of `wav`. Will be resampled to 24 kHz internally if it
        differs from the codec's native rate (24_000).
    device : torch.device | str
        "cuda" to encode on GPU (faster for batches), "cpu" otherwise.
    bandwidth : float
        Target bitrate in kbps. 6.0 -> n_q=8 codebooks. The number of codebooks
        is derived from bandwidth by EnCodec internally.

    Returns
    -------
    codes : torch.Tensor  shape [1, n_q, T_frames]   dtype long (int64)
        Discrete codes in [0, 1023]. n_q == 8 when bandwidth=6.0.
        T_frames = T / 320  (≈ 75 per second of audio).

    ------------------------------------------------------------------
    IMPLEMENTATION GUIDE
    ------------------------------------------------------------------
    1. Normalize input shape to [1, T]:
         if wav.ndim == 1: wav = wav.unsqueeze(0)
         assert wav.shape[0] == 1, "encode_audio expects mono"
    2. If sample_rate != 24_000:
         wav = torchaudio.functional.resample(wav, sample_rate, 24_000)
       (EnCodec's 24 kHz model only accepts 24 kHz input.)
    3. Load the model via `_get_model(device)` and call
         `model.set_target_bandwidth(bandwidth)`  (belt-and-suspenders; the
         helper already sets it, but tests may pass a different bandwidth.)
    4. EnCodec expects a batch dim: shape [B, C, T]. Our wav is [1, T] which
       is [C=1, T]; add a batch dim:
         x = wav.unsqueeze(0).to(device)         # -> [1, 1, T]
    5. Use `with torch.no_grad():` (we are not training the codec).
    6. `encoded_frames = model.encode(x)`
         - For the 24 kHz model this returns a list with ONE element (no chunk
           overlap). Each element is a tuple `(codes, scale)` for 48kHz, but
           for 24 kHz it's just codes. Check the EnCodec README: for 24kHz the
           return is `[(codes,)]` style — actually it returns a list of tuples
           `(codes, scale)` even for 24kHz, where scale is a scalar. Read the
           docstring of `EncodecModel.encode` to confirm the exact structure.
           Defensive pattern that works for both:
             codes = torch.cat([f[0] for f in encoded_frames], dim=-1)
           This concatenates chunk codes along the time dim. For 24kHz single
           chunk it's a no-op concat.
    7. `codes.codes()` -- NOT a method; codes is already a long tensor of shape
         [B, n_q, T_frames]. Just return `codes` (squeeze batch if you like,
         but keeping [1, n_q, T_frames] is fine and matches decode's input).
    8. Move codes back to CPU before returning (so callers don't accidentally
         hold a CUDA tensor and OOM):  `return codes.cpu()`

    Common pitfalls:
    - Forgetting the batch dim -> cryptic shape errors inside the encoder.
    - Passing a CUDA tensor with mismatched device model -> runtime error.
      Always send wav to the SAME device as the model.
    - Expecting `codes()` to be a method call — it's a tensor attribute.
    """
    if wav.ndim == 1:
        wav = wav.unsqueeze(0)
    assert wav.shape[0] == 1, "encode_audio expects mono"
    if sample_rate != 24000:
        wav = torchaudio.functional.resample(wav, sample_rate, 24000)

    model = _get_model(device)

    model.set_target_bandwidth(bandwidth)

    x = wav.unsqueeze(0).to(device)  

    with torch.no_grad():
        encoded_frames = model.encode(x)
        codes = torch.cat([f[0] for f in encoded_frames], dim=-1)

    return codes.cpu()




# ============================================================================
#  decode_audio
# ============================================================================
def decode_audio(
    codes: torch.Tensor,
    sample_rate: int = SAMPLE_RATE,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Decode EnCodec integer codes back into a mono waveform.

    Parameters
    ----------
    codes : torch.Tensor  shape [1, n_q, T_frames]  dtype long
        The output of `encode_audio`.
    sample_rate : int
        Desired output sample rate. EnCodec 24kHz always produces 24 kHz
        audio; if `sample_rate` != 24000, resample the result here.
    device : torch.device | str
        Where to run the decoder.

    Returns
    -------
    wav : torch.Tensor  shape [1, T]   dtype float32 in [-1, 1]

    ------------------------------------------------------------------
    IMPLEMENTATION GUIDE
    ------------------------------------------------------------------
    1. Ensure codes is long dtype and on the right device:
         codes = codes.to(device=device, dtype=torch.long)
       EnCodec codes must be int64.
    2. EnCodec's `model.decode(codes)` expects shape [B, n_q, T_frames].
       If you returned [1, n_q, T_frames] from encode, that's already batched.
       If you squeezed the batch dim in encode, re-add it here.
    3. Load model via `_get_model(device)`.
    4. `with torch.no_grad(): wav = model.decode(codes)`
       Output is [B, C, T]; our codec is mono so C=1. Squeeze to [1, T]:
         wav = wav.squeeze(0)        # [B,C,T] -> [C,T] = [1,T]
         if wav.ndim == 2 and wav.shape[0] == 1: wav = wav              # [1,T]
         else: wav = wav.mean(dim=0, keepdim=True)  # defensive mono mix
    5. If sample_rate != 24_000:
         wav = torchaudio.functional.resample(wav, 24_000, sample_rate)
    6. Return wav on CPU:  `return wav.cpu()`

    Note on the 48 kHz model: it expects a per-chunk `scale` argument. We are
    using the 24 kHz model that does NOT need a scale; `model.decode(codes)`
    works directly. Don't over-engineer for the 48k case we don't use.

    Note on quality: the decoded audio will sound very close to the original
    but with subtle artifacts (slightly "metallic" transients). That is normal
    for EnCodec at 6 kbps and proves the round-trip works.
    """
    codes = codes.to(device=device, dtype=torch.long)
    model = _get_model(device)

    with torch.no_grad():
        wav = model.decode([(codes, None)])
        wav = wav.squeeze(0)
        if wav.ndim == 2 and wav.shape[0] == 1:
            wav = wav
        else:
            wav = wav.mean(dim=0, keepdim=True)
        if sample_rate != 24_000:
            wav = torchaudio.functional.resample(wav, 24_000, sample_rate)
    return wav.cpu()


# ============================================================================
#  save_audio
# ============================================================================
def save_audio(
    wav: torch.Tensor,
    path: str | Path,
    sample_rate: int = SAMPLE_RATE,
) -> None:
    """Write a mono waveform tensor to a .wav file.

    Parameters
    ----------
    wav : torch.Tensor  shape [1, T] or [T]   dtype float32 in [-1, 1]
    path : str | Path
        Output .wav path. Parent directory is created if missing.
    sample_rate : int
        Sample rate to write into the wav header.

    ------------------------------------------------------------------
    IMPLEMENTATION GUIDE
    ------------------------------------------------------------------
    1. Create parent dir if it doesn't exist:
         Path(path).parent.mkdir(parents=True, exist_ok=True)
    2. Normalize shape to [1, T] (torchaudio wants [C, T]):
         if wav.ndim == 1: wav = wav.unsqueeze(0)
         assert wav.ndim == 2, "save_audio expects [C, T] or [T]"
    3. Clamp to [-1, 1] defensively to avoid integer-wrap clipping on write:
         wav = wav.clamp(-1, 1)
       (EnCodec output is already in range but defending is cheap and clear.)
    4. `torchaudio.save(str(path), wav.cpu(), sample_rate)`
       That's it. Use .wav extension (soundfile backend). For other formats
       you'd need an encoder; wav is enough for this project.
    5. No return value.

    Pitfalls:
    - CUDA tensor: torchaudio.save needs CPU. Always `.cpu()` first.
    - dtype float32 is expected; int16 conversion is handled by the loader.
    """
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
    """Manual round-trip demo. Run:  python -m src.encode --in audio.mp3 --out out.wav

    This is optional and not graded, but useful to actually *listen* to the
    round-trip. Implement it last, after the four core functions work.

    ------------------------------------------------------------------
    IMPLEMENTATION GUIDE
    ------------------------------------------------------------------
    1. `import argparse`; define `--in` (required), `--out` (default out.wav),
       `--sr` (default 24000), `--device` (default "cuda if available else cpu").
    2. wav, sr = load_audio(args.in, sample_rate=args.sr)
    3. codes  = encode_audio(wav, sr, device=args.device)
    4. recon  = decode_audio(codes, sample_rate=args.sr, device=args.device)
    5. save_audio(recon, args.out, args.sr)
    6. Print shapes and a rough metric, e.g. length ratio:
         print(f"orig samples={wav.shape[-1]}  recon={recon.shape[-1]}")
    """
    import argparse

    parser = argparse.ArgumentParser(description="EnCodec audio round-trip")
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