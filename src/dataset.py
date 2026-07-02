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

import numpy as np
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
MAX_CLIPS: int = 128                     # safety cap for abnormally long songs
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
    max_clips: int = MAX_CLIPS,
    augment: int = 2,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
) -> None:
    """Encode every audio file into DAC codes via 10-second tiles.

    Writes a flat ``cache.bin`` (int16 memmap) + ``cache.index.json`` directly
    (no per-clip ``.pt`` files).  Idempotent: re-running skips clips whose stem
    is already recorded in the index.

    For each .mp3/.wav/.flac file found recursively:
      1. load_audio -> wav [1, T]
      2. Trim leading silence (librosa.effects.trim, top_db=40) then peak-normalize to 0.99.
      3. For long songs with more than *max_clips* tiles, space clip offsets evenly
         across the full song instead of only taking the first N tiles.
         Short songs (< 10 s) are padded and contribute 1 clip if >= 5 s.
      4. Skip near-silent clips (RMS < 1e-4).
      5. encode_audio with bandwidth=LM_BANDWIDTH -> codes [1, n_q, T_frames]
      6. Append raw [T, n_q] int16 rows to cache.bin.
      7. Update cache.index.json with per-clip (stem, offset, T) entries.
    """
    import hashlib
    import json

    Path(cache_dir).mkdir(parents=True, exist_ok=True)
    bin_path = Path(cache_dir) / "cache.bin"
    idx_path = Path(cache_dir) / "cache.index.json"

    existing_stems: set[str] = set()
    offset_frames = 0
    cached_n_q: int | None = None
    cached_dtype: str = "int16"
    old_entries: list[dict] = []

    if idx_path.exists():
        with open(idx_path, "r") as fh:
            meta = json.load(fh)
        cached_n_q = meta["n_q"]
        cached_dtype = meta.get("dtype", "int64")
        old_entries = meta["files"]
        existing_stems = {e["stem"] for e in old_entries}
        offset_frames = meta["frames"]
        if not bin_path.exists():
            raise RuntimeError("cache.index.json exists but cache.bin is missing — corrupt cache")
        elem_size = np.dtype(cached_dtype).itemsize
        expected_bytes = offset_frames * cached_n_q * elem_size
        actual_bytes = bin_path.stat().st_size
        if actual_bytes > expected_bytes:
            with open(bin_path, "r+b") as f:
                f.truncate(expected_bytes)
            print(f"Truncated cache.bin from {actual_bytes} to {expected_bytes} bytes "
                  f"(recovered from interrupted run)")
        elif actual_bytes < expected_bytes:
            raise RuntimeError(
                f"cache.bin is smaller than index indicates "
                f"({actual_bytes} < {expected_bytes}) — corrupt"
            )

    files = sorted(Path(audio_dir).rglob("*"))
    files = [f for f in files if f.suffix.lower() in {".mp3",".wav",".flac",".ogg",".aac",".opus"}]

    clip_samples = int(SAMPLE_RATE * clip_seconds)

    new_entries: list[dict] = []
    total_new = 0

    # Deferred file handle — only created on the first song that actually
    # produces new clips, so an empty run never touches cache.bin.
    f_out = None
    try:
        for i, f_audio in enumerate(files):
            song_new_entries: list[dict] = []
            try:
                h = hashlib.md5(str(f_audio).encode()).hexdigest()[:16]
                wav, sr = load_audio(f_audio, sample_rate=SAMPLE_RATE)

                # Trim leading silence.
                import librosa
                wav_np = wav.cpu().numpy().squeeze(0)
                wav_trimmed, _ = librosa.effects.trim(wav_np, top_db=40)
                if wav_trimmed.shape[-1] < clip_samples * 0.5:
                    print(f"skip (too short after trim): {f_audio.name}")
                    continue
                wav = torch.from_numpy(wav_trimmed).unsqueeze(0)

                # Peak-normalize to 0.99.
                peak = wav.abs().max()
                if peak > 0:
                    wav = wav / peak * 0.99

                wav_len = wav.shape[-1]

                if wav_len < clip_samples:
                    if wav_len >= clip_samples * 0.5:
                        n_clips = 1
                        offsets = [0]
                        pad_len = clip_samples - wav_len
                        wav = torch.nn.functional.pad(wav, (0, pad_len))
                    else:
                        print(f"skip (too short): {f_audio.name}")
                        continue
                else:
                    n_total = wav_len // clip_samples
                    n_clips = min(n_total, max_clips)
                    if n_total <= max_clips:
                        offsets = list(range(0, n_clips * clip_samples, clip_samples))
                    else:
                        if n_clips == 1:
                            offsets = [0]
                        else:
                            stride = (wav_len - clip_samples) / (n_clips - 1)
                            offsets = [round(i * stride) for i in range(n_clips)]

                clips_to_encode: list[torch.Tensor] = []
                stems_to_encode: list[str] = []
                for idx, off in enumerate(offsets):
                    stem = f"{h}_c{idx:02d}"
                    clip = wav[..., off:off + clip_samples]

                    # Skip near-silent clips.
                    if clip.square().mean().sqrt().item() < 1e-4:
                        continue

                    if stem not in existing_stems:
                        clips_to_encode.append(clip)
                        stems_to_encode.append(stem)
                    if augment > 0:
                        from .augment import augment_wav
                        import hashlib as _hl
                        for aug_idx in range(int(augment)):
                            aug_stem = f"{h}_c{idx:02d}_a{aug_idx:02d}"
                            if aug_stem in existing_stems:
                                continue
                            aug_seed = int(_hl.md5(
                                f"{h}_{idx}_{aug_idx}_aug".encode()).hexdigest()[:8], 16)
                            aug_clip = augment_wav(clip, SAMPLE_RATE, aug_seed)
                            clips_to_encode.append(aug_clip)
                            stems_to_encode.append(aug_stem)

                if not clips_to_encode:
                    continue

                ENCODE_BATCH = 34
                for b_start in range(0, len(clips_to_encode), ENCODE_BATCH):
                    b_end = min(b_start + ENCODE_BATCH, len(clips_to_encode))
                    batch = torch.stack(clips_to_encode[b_start:b_end], dim=0)
                    codes_batch = encode_audio(
                        batch, sample_rate=sr, device=device, bandwidth=bandwidth
                    )
                    batch_n_q = codes_batch.shape[1]
                    if cached_n_q is None:
                        cached_n_q = batch_n_q
                    elif batch_n_q != cached_n_q:
                        raise ValueError(
                            f"n_q mismatch: codec returned n_q={batch_n_q}, "
                            f"cache expects n_q={cached_n_q}"
                        )

                    for stem, codes in zip(stems_to_encode[b_start:b_end], codes_batch):
                        # Lazy-open cache.bin on the first real write.
                        if f_out is None:
                            f_out = open(bin_path, "ab")
                        arr = codes.t().contiguous().numpy().astype(np.int16)  # [T, n_q]
                        f_out.write(arr.tobytes())
                        T = arr.shape[0]
                        entry = {"stem": stem, "offset": offset_frames, "T": T}
                        new_entries.append(entry)
                        song_new_entries.append(entry)
                        offset_frames += T
                        total_new += 1
                        tag = "aug" if "_a" in stem else "clip"
                        idx_tag = stem.split("_c")[1].split("_")[0]
                        safe_name = f_audio.name.encode('ascii', 'replace').decode('ascii')
                        print(f"[{i+1}/{len(files)}] {tag} {idx_tag}: "
                              f"{safe_name} -> {(batch_n_q, T)}")
            except Exception as e:
                    safe_name = f_audio.name.encode('ascii', 'replace').decode('ascii')
                    print(f"skip (error): {safe_name} — {e}")

            # Commit after each song: flush the bin and update the index so
            # an interrupted run can pick up where it left off.
            if song_new_entries and f_out is not None:
                f_out.flush()
                all_entries = old_entries + new_entries
                meta = {"n_q": cached_n_q, "dtype": "int16", "frames": offset_frames, "files": all_entries}
                with open(idx_path, "w") as fh:
                    json.dump(meta, fh)
    finally:
        if f_out is not None:
            f_out.close()

    if total_new == 0:
        # Clean up leftover temp files from earlier aborted runs.
        for stale_suffix in (".bin.tmp", ".bin.final"):
            stale = bin_path.with_suffix(stale_suffix)
            if stale.exists():
                stale.unlink()
        print("All clips already cached. Nothing to do.")
        return

    size_gb = bin_path.stat().st_size / 1e9
    all_entries = old_entries + new_entries
    print(f"Done. Cached {total_new} new clips ({len(all_entries)} total). "
          f"cache.bin: {size_gb:.2f} GB.")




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

    def __init__(
        self,
        cache_dir: str | Path = CACHE_DIR,
        subset: str = "all",
        val_size: int = 0,
        seed: int = 42,
        cache_format: str = "auto",
    ):
        self.cache_dir = Path(cache_dir)

        # ---- pick backend: packed ``cache.bin``+``cache.index.json`` (fast,
        # memory-mapped) produced by ``precompute_cache``, or fallback to
        # legacy per-clip ``*.pt`` files (slow reads, zero extra RAM).
        bin_path = self.cache_dir / "cache.bin"
        idx_path = self.cache_dir / "cache.index.json"
        self._bin_mode = False
        self._memmap = None
        self._index: dict[str, tuple[int, int]] = {}
        if cache_format in ("auto", "bin") and bin_path.exists() and idx_path.exists():
            import json
            with open(idx_path, "r") as fh:
                meta = json.load(fh)
            self._n_q = int(meta["n_q"])
            total_frames = int(meta["frames"])
            self._index = {
                e["stem"]: (int(e["offset"]), int(e["T"])) for e in meta["files"]
            }
            np_dtype = np.dtype(meta.get("dtype", "int64"))
            self._memmap = np.memmap(
                str(bin_path), dtype=np_dtype, mode="r",
                shape=(total_frames, self._n_q),
            )
            self._bin_mode = True
            all_stems = [e["stem"] for e in meta["files"]]
        else:
            assert cache_format != "bin", (
                f"cache.bin / cache.index.json not found under {cache_dir}; "
                f"run `python -m src.dataset --audio_dir instrumentals --cache_dir {cache_dir}`"
            )
            all_files = sorted(self.cache_dir.glob("*_c*.pt"))
            assert len(all_files) > 0, "cache is empty; run precompute_cache() first"
            self._n_q = None
            all_stems = [p.stem for p in all_files]

        # ---- optional train/val split grouped by song hash (so clips from
        # the same song never leak across splits). Works for both backends
        # because we key the split on ``stem.split("_c")[0]``.
        if val_size > 0:
            assert subset in ("train", "val"), f"subset must be 'train' or 'val', got {subset}"
            songs: dict[str, list[str]] = {}
            for s in all_stems:
                sid = s.split("_c")[0]
                songs.setdefault(sid, []).append(s)
            song_ids = sorted(songs.keys())
            avg_clips_per_song = len(all_stems) / max(1, len(song_ids))
            val_songs = max(1, round(val_size / avg_clips_per_song))
            rng = random.Random(seed)
            rng.shuffle(song_ids)
            val_song_ids = set(song_ids[:val_songs])
            if subset == "train":
                subset_stems = [s for s in all_stems if s.split("_c")[0] not in val_song_ids]
            else:
                subset_stems = [s for s in all_stems if s.split("_c")[0] in val_song_ids]
        else:
            subset_stems = all_stems
        assert len(subset_stems) > 0, f"no files for subset '{subset}'"

        if self._bin_mode:
            self._entries = [self._index[s] for s in subset_stems]
            self.files = [self.cache_dir / f"{s}.pt" for s in subset_stems]
        else:
            stem_to_path = {p.stem: p for p in all_files}
            self.files = [stem_to_path[s] for s in subset_stems]
        self._subset_stems = subset_stems

    def __len__(self) -> int:
        return len(self._entries) if self._bin_mode else len(self.files)

    def __getitem__(self, idx: int) -> torch.Tensor:
        if self._bin_mode:
            off, T = self._entries[idx]
            arr = np.array(self._memmap[off:off + T], dtype=np.int64)  # copy out of mmap
            return torch.from_numpy(arr).long().contiguous()           # [T, n_q]
        codes = torch.load(self.files[idx], weights_only=True)         # [n_q, T]
        return codes.t().contiguous().long()                           # [T, n_q]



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

    Usage: python -m src.dataset [--max_clips 128] [--audio_dir instrumentals]
    """
    import argparse

    parser = argparse.ArgumentParser(description="Precompute DAC code cache")
    parser.add_argument("--audio_dir", type=str, default=AUDIO_DIR)
    parser.add_argument("--cache_dir", type=str, default=CACHE_DIR)
    parser.add_argument("--max_clips", type=int, default=MAX_CLIPS,
                        help="Safety cap: max contiguous 10s tiles per song (default: 128)")
    parser.add_argument("--bandwidth", type=float, default=LM_BANDWIDTH)
    parser.add_argument("--augment", type=int, default=2,
                        help="Number of augmented copies per clip (default: 2; "
                             "each augmented copy roughly doubles encode time)")
    parser.add_argument("--device", type=str,
                        default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    precompute_cache(
        audio_dir=args.audio_dir,
        cache_dir=args.cache_dir,
        bandwidth=args.bandwidth,
        max_clips=args.max_clips,
        augment=args.augment,
        device=args.device,
    )


if __name__ == "__main__":
    _cli()
