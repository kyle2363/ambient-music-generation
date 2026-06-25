"""
dataset.py — Phase 2: Dataset over the audio collection.

============================================================================
  HOW TO USE THIS FILE
============================================================================
This is a SKELETON. Every function/class body is a `raise NotImplementedError`
followed by a detailed IMPLEMENTATION GUIDE in a triple-quoted block.
Read the guide, delete the `raise` line, and write your own code where the
guide says "YOUR CODE HERE".

Goal: a PyTorch Dataset that loads audio clips from ./instrumentals/, encodes
them with EnCodec (n_q=4 codebooks), applies the delay pattern, and yields
flat token sequences for the LM to train on.

Pipeline per item:
    file path -> load_audio -> encode_audio (n_q=4) -> apply_delay_pattern
              -> flatten -> token tensor [T']

Two strategies:
    1. PRECOMPUTE: encode all clips once, cache to disk as .pt files.
       Training reads cached tensors (fast). Good for 210 songs.
    2. ON-THE-FLY: encode each clip in __getitem__. Simple but slower.

    We use STRATEGY 1 (precompute) because encoding 210 songs every epoch
    would waste GPU/CPU time. The cache lives in ./data/encoded_cache/.

Run the test:
    .\\.venv\\Scripts\\python.exe -m pytest tests/test_dataset.py -s
============================================================================
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import torch
from torch.utils.data import Dataset

from .encode import (
    SAMPLE_RATE,
    TARGET_BANDWIDTH,
    encode_audio,
    load_audio,
)
from .encode import LM_N_CODEBOOKS
from .delay_pattern import apply_delay_pattern, flatten_delayed


# ============================================================================
#  Configuration constants for the dataset
# ============================================================================
AUDIO_DIR: str = "instrumentals"          # root of the mp3 collection
CACHE_DIR: str = "data/encoded_cache"     # where precomputed .pt files live
CLIP_SECONDS: float = 10.0                # training clip length
CLIP_SAMPLES: int = int(SAMPLE_RATE * CLIP_SECONDS)   # 240000
# LM uses n_q=4 (not 8) to match MusicGen-small and halve sequence cost.
LM_BANDWIDTH: float = 3.0  # 3 kbps -> n_q=4 codebooks on the 24kHz EnCodec model


# ============================================================================
#  Precompute the encoded cache
# ============================================================================
def precompute_cache(
    audio_dir: str | Path = AUDIO_DIR,
    cache_dir: str | Path = CACHE_DIR,
    bandwidth: float = LM_BANDWIDTH,
    clip_seconds: float = CLIP_SECONDS,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
) -> None:
    """Encode every audio file in audio_dir into EnCodec codes and cache them.

    For each .mp3/.wav/.flac file found recursively:
      1. load_audio -> wav [1, T]
      2. Trim or pad to clip_seconds (one clip per file for simplicity;
         you can extend to multiple clips per song later).
      3. encode_audio with bandwidth=LM_BANDWIDTH -> codes [1, n_q=4, T_frames]
      4. Squeeze batch dim -> codes [n_q, T_frames]
      5. Save as cache_dir/<filename_hash>.pt

    ------------------------------------------------------------------
    IMPLEMENTATION GUIDE
    ------------------------------------------------------------------
    1. Path(cache_dir).mkdir(parents=True, exist_ok=True)
    2. Find all audio files:
         files = sorted(Path(audio_dir).rglob("*"))
         files = [f for f in files if f.suffix.lower() in {".mp3",".wav",".flac",".ogg"}]
    3. Use a hash for the cache filename to avoid filesystem issues:
         import hashlib
         h = hashlib.md5(str(f).encode()).hexdigest()[:16]
         out_path = Path(cache_dir) / f"{h}.pt"
    4. Skip if out_path already exists (resumable):
         if out_path.exists(): continue
    5. For each file:
         wav, sr = load_audio(f, sample_rate=SAMPLE_RATE)
         wav = wav[..., :CLIP_SAMPLES]      # trim to clip length
         if wav.shape[-1] < CLIP_SAMPLES * 0.5:
             print(f"skip (too short): {f.name}"); continue
         codes = encode_audio(wav, sample_rate=sr, device=device, bandwidth=bandwidth)
         codes = codes.squeeze(0)           # [n_q, T_frames]
         torch.save(codes, out_path)
         print(f"[{i}/{len(files)}] {f.name} -> {tuple(codes.shape)}")
    6. Print a summary at the end.

    Tip: Use tqdm for a progress bar. Encode on GPU for speed (10s clip
    encodes in ~0.1s on GPU vs ~1s on CPU).

    Note on bandwidth: LM_BANDWIDTH=3.0 gives n_q=4. Check this by looking
    at the EnCodec model: at 24kHz, bandwidth = n_q * 0.75 kbps, so
    3.0 / 0.75 = 4 codebooks. If 3.0 doesn't give n_q=4, adjust. The
    architecture doc says n_q=4 for the LM (MusicGen-small parity).
    """
    Path(cache_dir).mkdir(parents=True, exist_ok=True)
    files = sorted(Path(audio_dir).rglob("*"))
    files = [f for f in files if f.suffix.lower() in {".mp3",".wav",".flac",".ogg"}]
    import hashlib
    for i, f in enumerate(files):
        h = hashlib.md5(str(f).encode()).hexdigest()[:16]
        out_path = Path(cache_dir) / f"{h}.pt"
        if out_path.exists():
            continue
        wav, sr = load_audio(f, sample_rate=SAMPLE_RATE)
        wav = wav[..., :CLIP_SAMPLES]
        if wav.shape[-1] < CLIP_SAMPLES * 0.5:
            print(f"skip (too short): {f.name}"); continue
        codes = encode_audio(wav, sample_rate=sr, device=device, bandwidth=bandwidth)
        codes = codes.squeeze(0)
        torch.save(codes, out_path)
        print(f"[{i+1}/{len(files)}] {f.name.encode('ascii', 'replace').decode('ascii')} -> {tuple(codes.shape)}")




# ============================================================================
#  Dataset
# ============================================================================
class AudioCodeDataset(Dataset):
    """Dataset of precomputed EnCodec codes for LM training.

    ------------------------------------------------------------------
    IMPLEMENTATION GUIDE
    ------------------------------------------------------------------
    __init__(self, cache_dir: str | Path = CACHE_DIR):
      1. self.cache_dir = Path(cache_dir)
      2. self.files = sorted(self.cache_dir.glob("*.pt"))
      3. assert len(self.files) > 0, "cache is empty; run precompute_cache() first"
      4. Load all codes into memory (210 songs * small tensors fits in RAM):
         self.codes = [torch.load(f, weights_only=True) for f in self.files]
         (weights_only=True for security; all our caches are plain tensors)
      5. Optionally print stats: total items, min/max T_frames.

    __len__(self) -> int:
      Return len(self.codes).

    __getitem__(self, idx: int) -> torch.Tensor:
      1. codes = self.codes[idx]              # [n_q, T_frames] long
      2. delayed = apply_delay_pattern(codes)  # [n_q, T']
      3. flat = flatten_delayed(delayed)       # [T']  (or [T' * n_q] depending on flatten strategy)
      4. Return flat.

      The DataLoader will pad/batch these flat sequences. Collation needs a
      custom collate_fn that pads to the max length in the batch and builds
      the attention mask. See `collate_fn` below.

    Note: If memory is tight, do NOT preload — load per-item in __getitem__
    from disk instead. With 210 songs at n_q=4 and ~750 frames each, each
    tensor is 4*750*8 bytes = 24 KB; 210 of them = ~5 MB. Trivially fits.
    """

    def __init__(self, cache_dir: str | Path = CACHE_DIR):
        self.cache_dir = Path(cache_dir)
        self.files = sorted(self.cache_dir.glob("*.pt"))
        assert len(self.files) > 0, "cache is empty; run precompute_cache() first"
        self.codes = [torch.load(f, weights_only=True) for f in self.files]

    def __len__(self) -> int:
        return len(self.codes)

    def __getitem__(self, idx: int) -> torch.Tensor:
        codes = self.codes[idx]
        delayed = apply_delay_pattern(codes)
        flat = flatten_delayed(delayed)
        return flat



# ============================================================================
#  Collate function (padding + attention mask)
# ============================================================================
def collate_fn(
    batch: list[torch.Tensor],
    pad_token: int = 1024,   # CODEBOOK_SIZE = the special pad/bos id
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pad a batch of variable-length flat token sequences and build masks.

    Parameters
    ----------
    batch : list of 1-D long tensors, each shape [T_i]
    pad_token : int
        Token id used for padding (should match the model's special token).

    Returns
    -------
    tokens : torch.Tensor  shape [B, T_max]  dtype long
        Padded token sequences.
    mask : torch.Tensor  shape [B, T_max]  dtype bool
        True where tokens are real (not pad). Used to ignore pad positions
        in the loss.

    ------------------------------------------------------------------
    IMPLEMENTATION GUIDE
    ------------------------------------------------------------------
    1. B = len(batch)
    2. T_max = max(t.shape[0] for t in batch)
    3. tokens = torch.full((B, T_max), pad_token, dtype=torch.long)
    4. mask = torch.zeros((B, T_max), dtype=torch.bool)
    5. For i, t in enumerate(batch):
         tokens[i, :t.shape[0]] = t
         mask[i, :t.shape[0]] = True
    6. Return tokens, mask

    The trainer will use `mask` to set ignored positions in the loss to
    `ignore_index=pad_token` (or construct a targets tensor where pad
    positions are -100).
    """
    B = len(batch)
    T_max = max(t.shape[0] for t in batch)
    tokens = torch.full((B, T_max), pad_token, dtype=torch.long)
    mask = torch.zeros((B, T_max), dtype=torch.bool)
    for i, t in enumerate(batch):
         tokens[i, :t.shape[0]] = t
         mask[i, :t.shape[0]] = True
    return tokens, mask
