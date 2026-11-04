"""
dataset.py — Dataset over the audio collection.

Precomputes a cache of full-song DAC codes (one entry per song, not per tile),
then samples variable-length segments (8s or 14s) during training, weighted by
song RMS loudness.
"""

from __future__ import annotations

import gc
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .encode import (
    SAMPLE_RATE,
    CODEBOOK_SIZE,
    LM_N_CODEBOOKS,
    FRAME_RATE,
    encode_audio,
    decode_audio,
    load_audio,
)


# ============================================================================
#  Configuration constants
# ============================================================================
AUDIO_DIR: str = "train_data"
CACHE_DIR: str = "data/encoded_cache"
MIN_RMS: float = 0.01
MAX_SECONDS: int = 600
CHUNK_SECONDS: int = 30
LM_BANDWIDTH: float = 6.0

UNKNOWN_ARTIST: str = "__unknown__"


def extract_artist_name(f_audio: Path) -> str:
    """Extract artist name from filename ``Artist - Title`` pattern.
    
    If the stem contains `` - ``, returns the part before it.
    Otherwise returns ``UNKNOWN_ARTIST``.
    """
    name = f_audio.stem
    if " - " in name:
        return name.split(" - ")[0].strip()
    return UNKNOWN_ARTIST


def build_artist_map(
    audio_dir: str | Path = AUDIO_DIR,
    cache_dir: str | Path = CACHE_DIR,
    artist_overrides: dict[str, str] | None = None,
) -> None:
    """Scan *audio_dir* and write ``artist_map.json`` to *cache_dir*.

    Uses the same MD5 stem as ``precompute_cache`` so the map keys
    match ``cache.index.json`` stems.
    Idempotent -- existing stems are skipped.  Files whose stem lacks
    `` - `` are skipped (not written to map, treated as unconditioned
    by the dataset).

    *artist_overrides* maps a directory path (relative to *audio_dir* or
    absolute) to an artist name.  Any file whose full path contains the
    override key is assigned that artist, bypassing the normal
    ``extract_artist_name`` logic.

    Collaboration tracks (e.g. ``".diedlonely, jay karin - title"``) are
    split on ``", "`` so that *each* artist gets its own entry for the
    same stem.  The map stores ``{stem: [artist1, artist2, ...]}``.
    """
    import hashlib
    import json

    if artist_overrides is None:
        artist_overrides = {
            "Lucas King - Sad Piano Music": "piano",
        }

    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    map_path = cache_dir / "artist_map.json"

    # -- normalise override keys to forward-slash relative paths
    norm_overrides: dict[str, str] = {}
    for k, v in artist_overrides.items():
        norm_overrides[k.replace("\\", "/")] = v

    existing: dict[str, list[str]] = {}
    if map_path.exists():
        with open(map_path) as fh:
            raw = json.load(fh)
        # migrate old single-string entries to lists
        for k, v in raw.items():
            existing[k] = v if isinstance(v, list) else [v]

    files = sorted(Path(audio_dir).rglob("*"))
    files = [f for f in files
             if f.suffix.lower() in {".mp3", ".wav", ".flac", ".ogg", ".aac", ".opus"}]

    new_entries: dict[str, list[str]] = {}
    for f in files:
        h = hashlib.md5(str(f).encode()).hexdigest()[:16]
        if h in existing:
            continue

        # -- check folder overrides first
        f_posix = str(f).replace("\\", "/")
        artist_raw = None
        for override_key, override_name in norm_overrides.items():
            if override_key in f_posix:
                artist_raw = override_name
                break

        # -- normal filename-based extraction
        if artist_raw is None:
            artist_raw = extract_artist_name(f)
            if artist_raw == UNKNOWN_ARTIST:
                continue

        # -- split collaborators: "A, B, C" -> ["A", "B", "C"]
        artists = [a.strip() for a in artist_raw.split(", ") if a.strip()]
        new_entries[h] = artists

    if new_entries:
        existing.update(new_entries)
        with open(map_path, "w") as fh:
            json.dump(existing, fh, indent=2)
        print(f"artist_map: {len(new_entries)} new entries ({len(existing)} total)")
    else:
        print("artist_map: up to date")


# ============================================================================
#  Precompute the encoded cache  (full-song, one entry per song)
# ============================================================================
def precompute_cache(
    audio_dir: str | Path = AUDIO_DIR,
    cache_dir: str | Path = CACHE_DIR,
    bandwidth: float = LM_BANDWIDTH,
    min_rms: float = MIN_RMS,
    max_seconds: int = MAX_SECONDS,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
) -> None:
    """Encode every audio file into DAC codes (full song, no tiling).

    Writes ``cache.bin`` (int16 memmap) + ``cache.index.json``.
    Each index entry is one song: ``{"stem", "offset", "T", "rms"}``.

    Idempotent: re-running skips stems already in the index.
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
        cached_dtype = meta.get("dtype", "int16")
        old_entries = meta.get("songs", [])
        existing_stems = {e["stem"] for e in old_entries}
        offset_frames = meta["frames"]
        if not bin_path.exists():
            raise RuntimeError("cache.index.json exists but cache.bin is missing")
        elem_size = np.dtype(cached_dtype).itemsize
        expected_bytes = offset_frames * cached_n_q * elem_size
        actual_bytes = bin_path.stat().st_size
        if actual_bytes > expected_bytes:
            with open(bin_path, "r+b") as f:
                f.truncate(expected_bytes)
            print(f"Truncated cache.bin from {actual_bytes} to {expected_bytes}")
        elif actual_bytes < expected_bytes:
            raise RuntimeError(
                f"cache.bin smaller than index ({actual_bytes} < {expected_bytes})"
            )

    files = sorted(Path(audio_dir).rglob("*"))
    files = [f for f in files if f.suffix.lower() in {".mp3", ".wav", ".flac", ".ogg", ".aac", ".opus"}]

    new_entries: list[dict] = []
    total_new = 0

    f_out = None
    try:
        for i, f_audio in enumerate(files):
            wav = None
            try:
                h = hashlib.md5(str(f_audio).encode()).hexdigest()[:16]
                if h in existing_stems:
                    continue

                wav, sr = load_audio(f_audio, sample_rate=SAMPLE_RATE)

                # Trim leading silence.
                import librosa
                wav_np = wav.cpu().numpy().squeeze(0)
                wav_trimmed, _ = librosa.effects.trim(wav_np, top_db=40)
                del wav_np
                if wav_trimmed.shape[-1] < SAMPLE_RATE * 2:
                    print(f"skip (too short after trim): {f_audio.name}")
                    del wav_trimmed
                    continue
                wav = torch.from_numpy(wav_trimmed).unsqueeze(0)
                del wav_trimmed

                # Peak-normalize to 0.99.
                peak = wav.abs().max()
                if peak > 0:
                    wav = wav / peak * 0.99

                # Compute overall RMS.
                rms = wav.square().mean().sqrt().item()
                if rms < min_rms:
                    safe_name = f_audio.name.encode('ascii', 'replace').decode('ascii')
                    print(f"skip (rms={rms:.5f} < {min_rms}): {safe_name}")
                    continue

                # Truncate very long songs.
                max_samples = max_seconds * SAMPLE_RATE
                if wav.shape[-1] > max_samples:
                    safe_name = f_audio.name.encode('ascii', 'replace').decode('ascii')
                    print(f"truncate (>{max_seconds}s): {safe_name}")
                    wav = wav[..., :max_samples]

                # Encode chunks to keep VRAM bounded; write each chunk to disk
                # immediately instead of accumulating all chunks in memory.
                chunk_samples = CHUNK_SECONDS * SAMPLE_RATE
                n_chunks = (wav.shape[-1] + chunk_samples - 1) // chunk_samples
                first_n_q: int | None = None
                total_frames_written = 0
                for ci in range(n_chunks):
                    lo = ci * chunk_samples
                    hi = min(lo + chunk_samples, wav.shape[-1])
                    chunk = wav[..., lo:hi]
                    codes_chunk = encode_audio(chunk, sample_rate=sr, device=device, bandwidth=bandwidth)
                    if first_n_q is None:
                        first_n_q = codes_chunk.shape[1]
                        if cached_n_q is None:
                            cached_n_q = first_n_q
                    elif codes_chunk.shape[1] != first_n_q:
                        raise ValueError(f"n_q mismatch within song: {codes_chunk.shape[1]} != {first_n_q}")
                    codes_np = codes_chunk[0].t().contiguous().numpy().astype(np.int16)
                    if f_out is None:
                        f_out = open(bin_path, "ab")
                    f_out.write(codes_np.tobytes())
                    total_frames_written += codes_np.shape[0]

                entry = {"stem": h, "offset": offset_frames, "T": total_frames_written, "rms": round(rms, 6)}
                new_entries.append(entry)
                offset_frames += total_frames_written
                total_new += 1
                safe_name = f_audio.name.encode('ascii', 'replace').decode('ascii')
                print(f"[{i+1}/{len(files)}] {safe_name} -> ({cached_n_q}, {total_frames_written}, rms={rms:.4f})")

            except Exception as e:
                safe_name = f_audio.name.encode('ascii', 'replace').decode('ascii')
                print(f"skip (error): {safe_name} — {e}")

            # Delete large tensors before gc so they are eligible for immediate reclamation.
            del wav
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            # Commit after each song so interrupted runs can resume.
            if f_out is not None:
                f_out.flush()
                all_entries = old_entries + new_entries
                meta = {
                    "n_q": cached_n_q, "dtype": "int16",
                    "frames": offset_frames, "songs": all_entries,
                }
                tmp_path = idx_path.with_suffix(".index.tmp.json")
                with open(tmp_path, "w") as fh:
                    json.dump(meta, fh)
                tmp_path.replace(idx_path)

    finally:
        if f_out is not None:
            f_out.close()

    if total_new == 0:
        print("All songs already cached. Nothing to do.")
        return

    size_gb = bin_path.stat().st_size / 1e9
    all_entries = old_entries + new_entries
    print(f"Done. Cached {total_new} new songs ({len(all_entries)} total). "
          f"cache.bin: {size_gb:.2f} GB.")


# ============================================================================
#  Dataset
# ============================================================================
SUPPORTED_LENGTHS = (600, 750, 1050)  # frames for 8s / 10s / 14s at 75 fps


class AudioCodeDataset(Dataset):
    """Dataset of precomputed full-song DAC codes.

    Samples random-length segments (8s, 10s, or 14s) from songs, weighted by
    song RMS. Length selection is controlled by *target_lengths* and
    *length_weights* (default: uniform).
    The index argument is ignored — every call to ``__getitem__`` picks a random
    segment from a song (weighted by loudness).
    """

    batch_target_length: int | None = None

    def __init__(
        self,
        cache_dir: str | Path = CACHE_DIR,
        subset: str = "all",
        val_size: int = 0,
        seed: int = 42,
        max_items: int = 0,
        target_lengths: tuple[int, ...] = SUPPORTED_LENGTHS,
        length_weights: tuple[float, ...] | None = None,
        n_codebooks: int | None = None,
    ):
        import json

        self.cache_dir = Path(cache_dir)
        bin_path = self.cache_dir / "cache.bin"
        idx_path = self.cache_dir / "cache.index.json"
        map_path = self.cache_dir / "artist_map.json"

        assert bin_path.exists() and idx_path.exists(), (
            f"cache not found under {cache_dir}; run `python -m src.dataset` first"
        )

        with open(idx_path, "r") as fh:
            meta = json.load(fh)
        self._n_q_actual = int(meta["n_q"])
        self._n_q = n_codebooks if n_codebooks is not None else self._n_q_actual
        total_frames = int(meta["frames"])
        all_songs = meta.get("songs", meta.get("files", []))
        np_dtype = np.dtype(meta.get("dtype", "int16"))
        self._memmap = np.memmap(
            str(bin_path), dtype=np_dtype, mode="r",
            shape=(total_frames, self._n_q_actual),
        )

        # ---- artist map ----
        # New format: {stem: [artist1, artist2, ...]}
        # Old format: {stem: "artist"} -- auto-migrated on read
        stem_to_artists: dict[str, list[str]] = {}
        if map_path.exists():
            with open(map_path) as fh:
                raw = json.load(fh)
            for k, v in raw.items():
                stem_to_artists[k] = v if isinstance(v, list) else [v]
        all_artist_names = sorted(
            {UNKNOWN_ARTIST} | {a for artists in stem_to_artists.values() for a in artists}
        )
        self._artist_to_id = {name: i for i, name in enumerate(all_artist_names)}
        self._id_to_artist = {i: name for name, i in self._artist_to_id.items()}
        self._stem_to_artists = stem_to_artists
        self.num_artists = len(all_artist_names)

        # Build song list: one entry per (song, artist) pair.
        # Collaboration tracks produce multiple entries so each artist
        # is trained on the same audio independently.
        songs_raw = []
        for e in all_songs:
            stem = e["stem"]
            artists = stem_to_artists.get(stem, [UNKNOWN_ARTIST])
            for artist_name in artists:
                songs_raw.append({
                    "stem": stem,
                    "offset": int(e["offset"]),
                    "T": int(e["T"]),
                    "rms": float(e.get("rms", 1.0)),
                    "artist_id": self._artist_to_id[artist_name],
                })

        # ---- train/val split (by song) ----
        rng = random.Random(seed)
        if val_size > 0:
            assert subset in ("train", "val"), f"subset must be 'train' or 'val', got {subset}"
            rng.shuffle(songs_raw)
            n_val = min(val_size, len(songs_raw) // 4)
            val_songs = songs_raw[:n_val] if n_val > 0 else []
            train_songs = songs_raw[n_val:]
            selected = val_songs if subset == "val" else train_songs
        else:
            selected = songs_raw
        assert len(selected) > 0, f"no songs for subset '{subset}'"

        # ---- max_items (truncate song list) ----
        if max_items > 0:
            rng.shuffle(selected)
            selected = selected[:max_items]

        self._songs = selected

        # ---- RMS weights for biased sampling ----
        rms_vals = np.array([s["rms"] for s in self._songs], dtype=np.float64)
        rms_vals = np.maximum(rms_vals, 1e-6)
        self._song_weights = rms_vals ** 1.0  # linear bias toward loud (was ** 2)
        self._song_weights /= self._song_weights.sum()

        # ---- frame targets ----
        self._target_lengths = sorted(set(target_lengths))
        if length_weights is not None:
            if len(length_weights) != len(self._target_lengths):
                raise ValueError(
                    f"length_weights has {len(length_weights)} values but "
                    f"target_lengths has {len(self._target_lengths)}"
                )
            self._length_weights = [float(w) for w in length_weights]
        else:
            self._length_weights = [1.0] * len(self._target_lengths)
        self._rng = random.Random(seed)
        self.batch_target_length = None

    def __len__(self) -> int:
        return len(self._songs) * 64

    def __getitem__(self, _idx: int) -> tuple[torch.Tensor, int]:
        song = self._rng.choices(self._songs, weights=self._song_weights, k=1)[0]
        off, T_total = song["offset"], song["T"]
        artist_id = int(song["artist_id"])

        if self.batch_target_length is not None:
            target_frames = self.batch_target_length
        else:
            target_frames = self._rng.choices(self._target_lengths, weights=self._length_weights, k=1)[0]

        if T_total <= target_frames:
            start = 0
            n_read = T_total
        else:
            start = self._rng.randint(0, T_total - target_frames)
            n_read = target_frames

        arr = np.array(self._memmap[off + start:off + start + n_read], dtype=np.int64)
        codes = torch.from_numpy(arr).long()
        if self._n_q < self._n_q_actual:
            codes = codes[:, :self._n_q]

        if T_total < target_frames:
            pad = torch.full((target_frames - T_total, self._n_q), CODEBOOK_SIZE, dtype=torch.long)
            codes = torch.cat([codes, pad], dim=0)

        return codes, artist_id


# ============================================================================
#  Batch sampler for uniform-length batches
# ============================================================================
class UniformLengthBatchSampler:
    """Yields batches where all items share the same target length.

    For each batch, picks one length from ``lengths`` (weighted by ``weights``)
    and sets ``dataset.batch_target_length`` before yielding *batch_size* dummy
    indices.  Must be used with ``num_workers=0`` so the attribute is visible.

    The dataset's ``__getitem__`` ignores the dummy index and re-chooses data
    randomly, so the actual index values do not matter.
    """

    def __init__(
        self,
        dataset: AudioCodeDataset,
        batch_size: int,
        lengths: tuple[int, ...] | list[int] | None = None,
        weights: tuple[float, ...] | list[float] | None = None,
        seed: int = 42,
    ):
        self.dataset = dataset
        self.batch_size = batch_size
        if lengths is None:
            lengths = list(dataset._target_lengths)
        self.lengths = lengths
        n = len(lengths)
        self.weights = list(weights) if weights else [1.0 / n] * n
        self.rng = random.Random(seed)

    def __iter__(self):
        while True:
            length = self.rng.choices(self.lengths, weights=self.weights, k=1)[0]
            self.dataset.batch_target_length = length
            yield [0] * self.batch_size

    def __len__(self):
        return len(self.dataset) // self.batch_size


# ============================================================================
#  Collate function (padding + attention mask)
# ============================================================================
def collate_fn(
    batch: list[tuple[torch.Tensor, int]],
    pad_token: int = 1024,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    B = len(batch)
    tokens_list = [item[0] for item in batch]
    artist_ids = [item[1] for item in batch]
    T_max = max(t.shape[0] for t in tokens_list)
    n_q = tokens_list[0].shape[1]
    device = tokens_list[0].device
    tokens = torch.full((B, T_max, n_q), pad_token, dtype=torch.long, device=device)
    mask = torch.zeros((B, T_max), dtype=torch.bool, device=device)
    for i, t in enumerate(tokens_list):
        tokens[i, :t.shape[0], :] = t
        mask[i, :t.shape[0]] = True
    artist_ids_t = torch.tensor(artist_ids, dtype=torch.long, device=device)
    return tokens, mask, artist_ids_t


# ============================================================================
#  Augment existing cache  (post-hoc, decode-augment-reencode)
# ============================================================================
def augment_cache(
    cache_dir: str | Path = CACHE_DIR,
    bandwidth: float = LM_BANDWIDTH,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
    augment_seed: int = 42,
    max_seconds: int = 600,
) -> None:
    """Decode each cache entry, apply waveform augmentation, re-encode.

    Appends new entries to ``cache.bin`` / ``cache.index.json`` with
    the ``_aug1`` stem suffix.  Skips stems that already end in ``_aug1``
    so re-running is idempotent.

    Skips songs longer than *max_seconds* to keep VRAM bounded.
    """
    import hashlib
    import json
    from .augment import augment_wav

    cache_dir = Path(cache_dir)
    bin_path = cache_dir / "cache.bin"
    idx_path = cache_dir / "cache.index.json"

    if not bin_path.exists() or not idx_path.exists():
        print("Cache not found; run `python -m src.dataset` first.")
        return

    with open(idx_path, "r") as fh:
        meta = json.load(fh)
    n_q = meta["n_q"]
    total_frames = meta["frames"]
    dtype = np.dtype(meta.get("dtype", "int16"))
    entries: list[dict] = meta.get("songs", [])

    existing_stems = {e["stem"] for e in entries}
    to_augment = [e for e in entries
                  if not e["stem"].endswith("_aug1")
                  and f"{e['stem']}_aug1" not in existing_stems]

    if not to_augment:
        print("All songs already augmented. Nothing to do.")
        return

    max_frames = max_seconds * FRAME_RATE
    print(f"Augmenting songs <{max_seconds}s ({len(to_augment)} candidates, "
          f"{total_frames} frames, ~{total_frames/75/3600:.1f} hr audio)")

    # Read all entries from mmap, then close it before opening append handle
    from dataclasses import dataclass
    @dataclass
    class _SongData:
        stem: str
        codes: np.ndarray
        rms: float
        T_frames: int

    mmap = np.memmap(str(bin_path), dtype=dtype, mode="r", shape=(total_frames, n_q))
    song_data: list[_SongData] = []
    skipped_long = 0
    for entry in to_augment:
        off = entry["offset"]
        T_frames = entry["T"]
        if T_frames < 150:
            continue
        if T_frames > max_frames:
            skipped_long += 1
            continue
        codes_np = np.array(mmap[off:off + T_frames])
        song_data.append(_SongData(stem=entry["stem"], codes=codes_np, rms=entry.get("rms", 1.0), T_frames=T_frames))
    del mmap
    gc.collect()

    if skipped_long:
        print(f"  (skipped {skipped_long} songs over {max_seconds}s)")

    new_entries: list[dict] = []
    total_new_frames = 0
    offset_frames = total_frames

    f_out = open(bin_path, "ab")
    try:
        from tqdm import tqdm
        pbar = tqdm(total=len(song_data), unit="song", desc="Augmenting", ncols=80)
        _cache_clear_counter = 0
        _cache_clear_interval = 900
        for i, sd in enumerate(song_data):
            stem = sd.stem
            codes_np = sd.codes
            rms = sd.rms
            T_frames = sd.T_frames

            success = False
            try:
                codes_t = torch.from_numpy(codes_np).long().t().unsqueeze(0)
                del codes_np

                # Decode in chunks to avoid OOM in DAC decoder
                decode_chunk_frames = CHUNK_SECONDS * FRAME_RATE
                T_frames_codes = codes_t.shape[-1]
                wav_chunks = []
                for dc_off in range(0, T_frames_codes, decode_chunk_frames):
                    dc_codes = codes_t[:, :, dc_off:dc_off + decode_chunk_frames]
                    wav_chunk = decode_audio(dc_codes, sample_rate=SAMPLE_RATE, device=device)
                    wav_chunks.append(wav_chunk)
                    del dc_codes, wav_chunk
                del codes_t
                wav = torch.cat(wav_chunks, dim=-1)
                del wav_chunks

                wav_aug = augment_wav(wav, sr=SAMPLE_RATE, seed=augment_seed + i)
                del wav

                chunk_samples = CHUNK_SECONDS * SAMPLE_RATE
                n_chunks = max(1, (wav_aug.shape[-1] + chunk_samples - 1) // chunk_samples)
                total_new = 0
                for ci in range(n_chunks):
                    lo = ci * chunk_samples
                    hi = min(lo + chunk_samples, wav_aug.shape[-1])
                    chunk = wav_aug[..., lo:hi]
                    codes_chunk = encode_audio(chunk, sample_rate=SAMPLE_RATE, device=device, bandwidth=bandwidth)
                    codes_np_chunk = codes_chunk[0].t().contiguous().numpy().astype(np.int16)
                    f_out.write(codes_np_chunk.tobytes())
                    total_new += codes_np_chunk.shape[0]
                    del codes_chunk, codes_np_chunk, chunk
                del wav_aug

                new_stem = f"{stem}_aug1"
                new_entry = {"stem": new_stem, "offset": offset_frames, "T": total_new, "rms": round(rms, 6)}
                new_entries.append(new_entry)
                offset_frames += total_new
                total_new_frames += total_new
                success = True

            except Exception as e:
                pbar.write(f"  error: {stem} — {e}")

            finally:
                if torch.cuda.is_available():
                    try:
                        gc.collect()
                        torch.cuda.empty_cache()
                    except:
                        pass
                    _cache_clear_counter += 1
                    # On error, or periodically, evict model to defrag
                    if not success or _cache_clear_counter >= _cache_clear_interval:
                        try:
                            from .encode import clear_model_cache
                            clear_model_cache()
                        except:
                            pass
                        _cache_clear_counter = 0

            pbar.update(1)

            # Commit after each song so interrupted runs can resume.
            # Write to .tmp then rename for atomicity (prevents truncation on crash).
            f_out.flush()
            all_entries = entries + new_entries
            index_meta = {
                "n_q": n_q, "dtype": str(dtype),
                "frames": total_frames + total_new_frames,
                "songs": all_entries,
            }
            tmp_path = idx_path.with_suffix(".index.tmp.json")
            with open(tmp_path, "w") as fh:
                json.dump(index_meta, fh)
                fh.flush()
            import os as _os
            try:
                _os.replace(str(tmp_path), str(idx_path))
            except PermissionError:
                import time as _time
                _time.sleep(0.1)
                _os.replace(str(tmp_path), str(idx_path))

    finally:
        try: pbar.close()
        except: pass
        f_out.close()
        gc.collect()

    print(f"Done. Augmented {len(new_entries)} songs. "
          f"Cache now has {len(entries) + len(new_entries)} total entries, "
          f"~{(total_frames + total_new_frames)/75/3600:.1f} hr audio.")


# ============================================================================
#  CLI
# ============================================================================
def _cli() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Precompute / augment DAC code cache")
    parser.add_argument("--audio_dir", type=str, default=AUDIO_DIR)
    parser.add_argument("--cache_dir", type=str, default=CACHE_DIR)
    parser.add_argument("--min_rms", type=float, default=MIN_RMS,
                        help="Skip songs with RMS below this threshold (default: 0.01)")
    parser.add_argument("--max_seconds", type=int, default=MAX_SECONDS,
                        help="Truncate songs longer than this many seconds (default: 600)")
    parser.add_argument("--bandwidth", type=float, default=LM_BANDWIDTH)
    parser.add_argument("--device", type=str,
                        default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--build-artist-map", action="store_true",
                        help="Scan audio_dir and write artist_map.json (no encoding)")
    parser.add_argument("--augment-cache", action="store_true",
                        help="Post-hoc augment existing cache entries")
    parser.add_argument("--augment-seed", type=int, default=42,
                        help="Base seed for augmentation (incremented per song)")
    parser.add_argument("--max-augment-seconds", type=int, default=600,
                        help="Skip songs longer than this (default 600, set lower to save VRAM)")
    args = parser.parse_args()

    if args.build_artist_map:
        build_artist_map(audio_dir=args.audio_dir, cache_dir=args.cache_dir)
        return

    if args.augment_cache:
        augment_cache(
            cache_dir=args.cache_dir,
            bandwidth=args.bandwidth,
            device=args.device,
            augment_seed=args.augment_seed,
            max_seconds=args.max_augment_seconds,
        )
        return

    precompute_cache(
        audio_dir=args.audio_dir,
        cache_dir=args.cache_dir,
        bandwidth=args.bandwidth,
        min_rms=args.min_rms,
        max_seconds=args.max_seconds,
        device=args.device,
    )


if __name__ == "__main__":
    _cli()
