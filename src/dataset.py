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

import random
from pathlib import Path
from typing import Optional

import torch
from torch.utils.data import Dataset

from .encode import (
    SAMPLE_RATE,
    TARGET_BANDWIDTH,
    CODEBOOK_SIZE,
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
CLIP_SECONDS: float = 12.0                # training clip length
CLIP_SAMPLES: int = int(SAMPLE_RATE * CLIP_SECONDS)   # 240000
CLIPS_PER_SONG: int = 8                  # number of random/evenly-spaced clips per song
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
    clips_per_song: int = CLIPS_PER_SONG,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
) -> None:
    """Encode every audio file into EnCodec codes, taking multiple clips per song.

    For each .mp3/.wav/.flac file found recursively:
      1. load_audio -> wav [1, T]
      2. Take *clips_per_song* evenly-spaced 10-second windows from the song.
         Short songs (< 10 s) are padded and contribute 1 clip if >= 5 s.
      3. encode_audio with bandwidth=LM_BANDWIDTH -> codes [1, n_q=4, T_frames]
      4. Squeeze batch dim -> codes [n_q, T_frames]
      5. Save as cache_dir/<filename_hash>_c{idx:02d}.pt
    """
    Path(cache_dir).mkdir(parents=True, exist_ok=True)
    files = sorted(Path(audio_dir).rglob("*"))
    files = [f for f in files if f.suffix.lower() in {".mp3",".wav",".flac",".ogg",".aac",".opus"}]
    import hashlib

    clip_samples = int(SAMPLE_RATE * clip_seconds)

    total_clips = 0
    for i, f in enumerate(files):
        try:
            h = hashlib.md5(str(f).encode()).hexdigest()[:16]
            wav, sr = load_audio(f, sample_rate=SAMPLE_RATE)
            wav_len = wav.shape[-1]

            # Determine number of clips and their evenly-spaced offsets
            if wav_len < clip_samples:
                if wav_len >= clip_samples * 0.5:
                    n_clips = 1
                    offsets = [0]
                    pad_len = clip_samples - wav_len
                    wav = torch.nn.functional.pad(wav, (0, pad_len))
                else:
                    print(f"skip (too short): {f.name}")
                    continue
            else:
                max_offset = wav_len - clip_samples
                n_clips = min(clips_per_song, max_offset + 1)
                offsets = torch.linspace(0, max_offset, n_clips).long().tolist()

            for idx, off in enumerate(offsets):
                out_path = Path(cache_dir) / f"{h}_c{idx:02d}.pt"
                if out_path.exists():
                    continue
                clip = wav[..., off:off + clip_samples]
                codes = encode_audio(clip, sample_rate=sr, device=device, bandwidth=bandwidth)
                codes = codes.squeeze(0)
                torch.save(codes, out_path)
                total_clips += 1
                print(f"[{i+1}/{len(files)}] clip {idx}/{n_clips-1}: "
                      f"{f.name.encode('ascii', 'replace').decode('ascii')} -> {tuple(codes.shape)}")
        except Exception as e:
            print(f"skip (error): {f.name} — {e}")
    print(f"Done. Cached {total_clips} clips from {len(files)} files.")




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

    def __init__(self, cache_dir: str | Path = CACHE_DIR, subset: str = "all", val_size: int = 0, seed: int = 42):
        self.cache_dir = Path(cache_dir)
        self.files = sorted(self.cache_dir.glob("*_c*.pt"))
        assert len(self.files) > 0, "cache is empty; run precompute_cache() first"
        if val_size > 0:
            assert subset in ("train", "val"), f"subset must be 'train' or 'val', got {subset}"
            # Group files by song hash so clips from the same song don't leak across splits
            songs: dict[str, list[Path]] = {}
            for f in self.files:
                song_id = f.stem.split("_c")[0]
                songs.setdefault(song_id, []).append(f)
            song_ids = sorted(songs.keys())
            # How many songs worth of clips to use for validation
            val_songs = max(1, round(val_size / CLIPS_PER_SONG))
            # Deterministic shuffle by seed so the split is reproducible
            rng = random.Random(seed)
            rng.shuffle(song_ids)
            val_song_ids = set(song_ids[:val_songs])
            if subset == "train":
                self.files = [f for f in self.files if f.stem.split("_c")[0] not in val_song_ids]
            else:
                self.files = [f for f in self.files if f.stem.split("_c")[0] in val_song_ids]
        assert len(self.files) > 0, f"no files for subset '{subset}'"
        # Precompute delay-pattern + flatten ONCE at load time instead of on
        # every __getitem__ access (the raw codes never change between epochs,
        # so re-applying the pattern per access is wasted CPU). Memory cost is
        # trivial (~4 * 753 * 8 bytes per clip).
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        codes_list = [torch.load(f, weights_only=True) for f in self.files]
        bos = torch.tensor([CODEBOOK_SIZE], dtype=torch.long)
        self.flats = [torch.cat([bos, flatten_delayed(apply_delay_pattern(c))]).to(self.device) for c in codes_list]
        # Release the raw codes; we only need the flat sequences for training.
        self.codes = None

    def __len__(self) -> int:
        return len(self.flats)

    def __getitem__(self, idx: int) -> torch.Tensor:
        return self.flats[idx]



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
    device = batch[0].device
    tokens = torch.full((B, T_max), pad_token, dtype=torch.long, device=device)
    mask = torch.zeros((B, T_max), dtype=torch.bool, device=device)
    for i, t in enumerate(batch):
         tokens[i, :t.shape[0]] = t
         mask[i, :t.shape[0]] = True
    return tokens, mask


def _cli() -> None:
    """CLI entry point for precomputing the encoded cache.

    Usage: python -m src.dataset [--clips_per_song 8] [--audio_dir instrumentals]
    """
    import argparse

    parser = argparse.ArgumentParser(description="Precompute EnCodec code cache")
    parser.add_argument("--audio_dir", type=str, default=AUDIO_DIR)
    parser.add_argument("--cache_dir", type=str, default=CACHE_DIR)
    parser.add_argument("--clips_per_song", type=int, default=CLIPS_PER_SONG)
    parser.add_argument("--bandwidth", type=float, default=LM_BANDWIDTH)
    parser.add_argument("--device", type=str,
                        default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    precompute_cache(
        audio_dir=args.audio_dir,
        cache_dir=args.cache_dir,
        bandwidth=args.bandwidth,
        clips_per_song=args.clips_per_song,
        device=args.device,
    )


if __name__ == "__main__":
    _cli()
