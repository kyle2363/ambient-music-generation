"""test_roundtrip.py — Phase 1 acceptance test (classroom assignment).

============================================================================
  HOW TO USE THIS FILE
============================================================================
These tests exercise the four functions in `src/encode.py`. They are written
to pass once YOUR implementation is correct. Run from the project root:

    .\.venv\\Scripts\\python.exe -m pytest tests/test_roundtrip.py -s

The `-s` flag shows print output (download progress, shapes, etc.).

Before running:
  - deps must be installed (see requirements.txt)
  - you must have implemented load_audio / encode_audio / decode_audio /
    save_audio in src/encode.py (delete the `raise NotImplementedError` lines).

`AUDIO_PATH` below is optional. If it points to a real file on your machine,
the end-to-end test runs and even writes a reconstructed wav you can listen
to. If it doesn't exist, those tests are skipped automatically (pytest skip,
not failure) so the synthetic-tensor tests still validate the core logic.

Recommended: drop one of your own songs into `data/` and point AUDIO_PATH at it.
============================================================================
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from src.encode import (
    SAMPLE_RATE,
    LM_N_CODEBOOKS,
    decode_audio,
    encode_audio,
    load_audio,
    save_audio,
)


# ---------------------------------------------------------------------------
#  Optional: point this at a real audio file to run the end-to-end test.
#  It defaults to the first .mp3 found under ./instrumentals/ (your collection).
#  Override by setting the AUDIO_TEST_PATH environment variable.
# ---------------------------------------------------------------------------
import os

_env_path = os.environ.get("AUDIO_TEST_PATH")
if _env_path:
    AUDIO_PATH = Path(_env_path)
else:
    _instrumentals = Path(__file__).resolve().parent.parent / "instrumentals"
    # Recursively find the first usable audio file in the collection.
    _candidates = sorted(_instrumentals.rglob("*"))
    AUDIO_PATH = next(
        (p for p in _candidates if p.suffix.lower() in {".mp3", ".flac", ".wav", ".ogg"}
         and p.is_file()),
        _instrumentals / "sample.wav",  # fallback (skipped if absent)
    )


# ============================================================================
#  Synthetic helpers — these tests do not need any real audio file.
# ============================================================================
def _make_tone(seconds: float = 1.0, sr: int = SAMPLE_RATE, freq: float = 220.0):
    """A simple sine wave tensor [1, T] in [-1, 1]."""
    t = torch.arange(int(seconds * sr), dtype=torch.float32) / sr
    wav = torch.sin(2 * torch.pi * freq * t) * 0.9
    return wav.unsqueeze(0)  # [1, T]


# ----------------------------------------------------------------------------
#  Test 1: load_audio on a missing file raises a clear error.
#  This test should pass even before you finish the encoder, as long as
#  load_audio raises FileNotFoundError on bad paths.
# ----------------------------------------------------------------------------
def test_load_audio_missing_file_raises():
    bad = Path("does_not_exist_xyz_12345.wav")
    with pytest.raises((FileNotFoundError, RuntimeError)):
        load_audio(bad)


# ----------------------------------------------------------------------------
#  Test 2: encode_audio on a synthetic tone returns codes of the right shape
#  and dtype. Run AFTER you implement encode_audio.
# ----------------------------------------------------------------------------
def test_encode_audio_shape_and_dtype():
    wav = _make_tone(seconds=2.0)               # 2 s -> 48000 samples
    codes = encode_audio(wav, sample_rate=SAMPLE_RATE, device="cpu")
    # Expected: [1, n_q=LM_N_CODEBOOKS, T_frames]. 2 s @ 75 Hz -> ~150 frames (±1 pad).
    assert codes.ndim == 3, f"expected 3-D codes, got shape {tuple(codes.shape)}"
    assert codes.shape[0] == 1, f"expected batch dim 1, got {codes.shape[0]}"
    n_q = codes.shape[1]
    assert n_q == LM_N_CODEBOOKS, f"expected n_q={LM_N_CODEBOOKS}, got {n_q}"
    frames = codes.shape[2]
    # 2 s should give 150 frames; allow ±5 for encoder padding.
    assert 145 <= frames <= 155, f"frame count {frames} not near 150"
    assert codes.dtype == torch.long, f"codes must be int64, got {codes.dtype}"
    # Codes live in the EnCodec vocabulary [0, 1023].
    assert codes.min() >= 0 and codes.max() < 1024, "codes out of [0,1023]"


# ----------------------------------------------------------------------------
#  Test 3: decode_audio on synthetic codes returns a finite float waveform.
# ----------------------------------------------------------------------------
def test_decode_audio_finite_and_shape():
    wav = _make_tone(seconds=1.0)
    codes = encode_audio(wav, sample_rate=SAMPLE_RATE, device="cpu")
    recon = decode_audio(codes, sample_rate=SAMPLE_RATE, device="cpu")
    assert recon.ndim == 2, f"expected [1, T], got {tuple(recon.shape)}"
    assert recon.shape[0] == 1, "decoded wav should be mono"
    # ~1 s of audio -> at least 7000 samples (allow codec edge trimming).
    assert recon.shape[-1] > 7000, f"recon too short: {recon.shape[-1]}"
    assert torch.isfinite(recon).all(), "decoded waveform has NaN/Inf"
    assert recon.abs().max() <= 1.0 + 1e-3, "decoded wav exceeds [-1,1]"


# ----------------------------------------------------------------------------
#  Test 4: round-trip preserves length within a few %.
#  EnCodec is causal with small padding; perfect length match is NOT expected.
# ----------------------------------------------------------------------------
def test_roundtrip_length_close():
    wav = _make_tone(seconds=3.0)
    codes = encode_audio(wav, sample_rate=SAMPLE_RATE, device="cpu")
    recon = decode_audio(codes, sample_rate=SAMPLE_RATE, device="cpu")
    n_orig, n_recon = wav.shape[-1], recon.shape[-1]
    ratio = n_recon / n_orig
    # Expect within ~5% of original length.
    assert 0.93 <= ratio <= 1.07, f"length ratio {ratio:.3f} outside [0.93,1.07]"


# ----------------------------------------------------------------------------
#  Test 5: save_audio writes a loadable wav and reload is finite.
# ----------------------------------------------------------------------------
def test_save_audio_roundtrip(tmp_path):
    wav = _make_tone(seconds=1.0)
    out = tmp_path / "tone.wav"
    save_audio(wav, out, sample_rate=SAMPLE_RATE)
    assert out.exists() and out.stat().st_size > 0
    reload, sr = load_audio(out, sample_rate=SAMPLE_RATE)
    assert sr == SAMPLE_RATE
    assert torch.isfinite(reload).all()
    # Should be audibly identical to what we saved (wav is lossless).
    min_len = min(reload.shape[-1], wav.shape[-1])
    err = (reload[..., :min_len] - wav[..., :min_len]).abs().mean().item()
    # 16-bit pcm round-trip error is tiny; tolerate a bit of end padding.
    assert err < 1e-3, f"wav save/reload drift too high: {err}"


# ============================================================================
#  End-to-end test on a REAL file (skipped if AUDIO_PATH doesn't exist).
#  Drop one of your songs at ./data/sample.wav (or set AUDIO_TEST_PATH env var)
#  to run this. It encodes, decodes, and writes ./data/sample_recon.wav so you
#  can listen to the codec round-trip on your own music.
# ============================================================================
@pytest.mark.skipif(
    not AUDIO_PATH.exists(),
    reason=f"set AUDIO_PATH or place a file at {AUDIO_PATH} to run the real-file test",
)
def test_real_file_roundtrip(tmp_path):
    wav, sr = load_audio(AUDIO_PATH, sample_rate=SAMPLE_RATE)
    assert wav.shape[0] == 1, "loaded wav should be mono"
    assert torch.isfinite(wav).all()

    # Use only the first 10 seconds to keep the test fast and memory-light.
    max_samples = 10 * SAMPLE_RATE
    wav = wav[..., :max_samples]

    codes = encode_audio(wav, sample_rate=SAMPLE_RATE, device="cpu")
    recon = decode_audio(codes, sample_rate=SAMPLE_RATE, device="cpu")

    out = tmp_path / "sample_recon.wav"
    save_audio(recon, out, sample_rate=SAMPLE_RATE)
    print(f"\n[real-file] orig={wav.shape[-1]}  recon={recon.shape[-1]}  "
          f"-> wrote {out}")

    # Sanity: reconstruction should be non-trivial (not silence, not clipped).
    assert recon.abs().max() > 0.05, "reconstruction is near-silent"
    assert torch.isfinite(recon).all()