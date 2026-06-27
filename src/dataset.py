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
from .delay_pattern import apply_delay_pattern, flatten_delayed  # noqa: F401  (kept for tools/round-trip scripts)


# ============================================================================
#  Configuration constants for the dataset
# ============================================================================
AUDIO_DIR: str = "instrumentals"          # root of the mp3 collection
CACHE_DIR: str = "data/encoded_cache"     # where precomputed .pt files live
CLIP_SECONDS: float = 10.0                # training clip length
CLIP_SAMPLES: int = int(SAMPLE_RATE * CLIP_SECONDS)   # 240000
CLIPS_PER_SONG: int = 8                  # number of evenly-spaced clips per song
# DAC 24kHz LM mode: n_q=9 codebooks, all at 24 kHz / 75 fps
LM_BANDWIDTH: float = 6.0  # placeholder; DAC ignores bandwidth, n_q is fixed by LM_N_CODEBOOKS


# ============================================================================
#  Precompute the encoded cache
# ============================================================================
def precompute_cache(
    audio_dir: str | Path = AUDIO_DIR,
    cache_dir: str | Path = CACHE_DIR,
    bandwidth: float = LM_BANDWIDTH,
    clip_seconds: float = CLIP_SECONDS,
    clips_per_song: int = CLIPS_PER_SONG,
    augment: int = 0,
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

            # Gather every clipped (and optionally augmented) variant for this
            # song into a single batched encode pass — one DAC forward per song
            # instead of one per clip. Clips are all `clip_samples` long so they
            # stack cleanly and DAC encodes the whole batch in one shot.
            clips: list[torch.Tensor] = []
            paths: list[Path] = []
            for idx, off in enumerate(offsets):
                out_path = Path(cache_dir) / f"{h}_c{idx:02d}.pt"
                clip = wav[..., off:off + clip_samples]
                if not out_path.exists():
                    clips.append(clip)
                    paths.append(out_path)
                if augment > 0:
                    from .augment import augment_wav
                    import hashlib as _hl
                    for aug_idx in range(int(augment)):
                        aug_out_path = Path(cache_dir) / f"{h}_c{idx:02d}_a{aug_idx:02d}.pt"
                        if aug_out_path.exists():
                            continue
                        aug_seed = int(_hl.md5(
                            f"{h}_{idx}_{aug_idx}_aug".encode()).hexdigest()[:8], 16)
                        aug_clip = augment_wav(clip, SAMPLE_RATE, aug_seed)
                        clips.append(aug_clip)
                        paths.append(aug_out_path)

            if not clips:
                # All variants already cached.
                continue

            batch = torch.stack(clips, dim=0)  # [N_variants, 1, clip_samples]
            codes_batch = encode_audio(
                batch, sample_rate=sr, device=device, bandwidth=bandwidth
            )  # [N_variants, n_q, T_frames]

            for path, codes in zip(paths, codes_batch):
                torch.save(codes, path)           # [n_q, T_frames] per file
                total_clips += 1
                tag = "clip" if "_a" not in path.stem else "aug"
                idx_tag = path.stem.split("_c")[1].split("_")[0]
                print(f"[{i+1}/{len(files)}] {tag} {idx_tag}: "
                      f"{f.name.encode('ascii', 'replace').decode('ascii')} -> {tuple(codes.shape)}")
        except Exception as e:
                safe_name = f.name.encode('ascii', 'replace').decode('ascii')
                print(f"skip (error): {safe_name} — {e}")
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
        # Preload all cached clip codes into GPU memory at construction time so
        # __getitem__ is a free slice. Each cached file stores [n_q, T_frames];
        # we transpose to [T_frames, n_q] for the parallel-head model.
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        codes_list = [torch.load(f, weights_only=True) for f in self.files]   # [n_q, T]
        self.clips = [c.t().contiguous().to(self.device).long() for c in codes_list]  # [T, n_q]
        self.codes = None

    def __len__(self) -> int:
        return len(self.clips)

    def __getitem__(self, idx: int) -> torch.Tensor:
        return self.clips[idx]   # [T, n_q] long



# ============================================================================
#  Collate function (padding + attention mask)
# ============================================================================
def collate_fn(
    batch: list[torch.Tensor],
    pad_token: int = 1024,   # CODEBOOK_SIZE = the special pad/bos id
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pad a batch of parallel-codebook frames and build masks.

    Parameters
    ----------
    batch : list of 2-D long tensors, each shape [T_i, n_q]
    pad_token : int
        Token id used for padding (should match the model's special token).

    Returns
    -------
    tokens : torch.Tensor  shape [B, T_max, n_q]  dtype long
        Padded frame-code tensors.
    mask : torch.Tensor  shape [B, T_max]  dtype bool
        True where frames are real (not pad). Used to ignore pad positions
        in the loss.
    """
    B = len(batch)
    T_max = max(t.shape[0] for t in batch)
    n_q = batch[0].shape[1]
    device = batch[0].device
    tokens = torch.full((B, T_max, n_q), pad_token, dtype=torch.long, device=device)
    mask = torch.zeros((B, T_max), dtype=torch.bool, device=device)
    for i, t in enumerate(batch):
         tokens[i, :t.shape[0], :] = t
         mask[i, :t.shape[0]] = True
    return tokens, mask


def _cli() -> None:
    """CLI entry point for precomputing the encoded cache.

    Usage: python -m src.dataset [--clips_per_song 8] [--audio_dir instrumentals]
    """
    import argparse

    parser = argparse.ArgumentParser(description="Precompute DAC code cache")
    parser.add_argument("--audio_dir", type=str, default=AUDIO_DIR)
    parser.add_argument("--cache_dir", type=str, default=CACHE_DIR)
    parser.add_argument("--clips_per_song", type=int, default=CLIPS_PER_SONG)
    parser.add_argument("--bandwidth", type=float, default=LM_BANDWIDTH)
    parser.add_argument("--augment", type=int, default=0,
                        help="Number of augmented copies per clip (default: 0; "
                             "each augmented copy roughly doubles encode time)")
    parser.add_argument("--device", type=str,
                        default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    precompute_cache(
        audio_dir=args.audio_dir,
        cache_dir=args.cache_dir,
        bandwidth=args.bandwidth,
        clips_per_song=args.clips_per_song,
        augment=args.augment,
        device=args.device,
    )


if __name__ == "__main__":
    _cli()
