# EnCodec corpus v2 encoding

Run from the project root with the independent `.venv-ar` interpreter. Encoding
runs in the foreground and never launches training. Coordinate machine
availability first (GPU ~3 GB, several CPU decode threads).

```powershell
.\.venv-ar\Scripts\python.exe -m src.ar.encode --out-dir data/encodec_corpus_v2 --device cuda
# or double-click Encode_EnCodec.cmd
```

Stop with **Ctrl+C**; rerun the **same command** to resume. Each finished
recording is written atomically (`songs/<stem>.npy` + hash record) and is never
re-encoded. Sources, settings, codec weights and device are fingerprinted in
`job.json`; a changed setup refuses to resume into the same directory. Only one
writer may use an output directory. `manifest.json` (the trainer input) appears
only after every recording is done.

`--plan-only` prints recordings, title families and split counts without encoding.
`--limit N --out-dir <new dir>` encodes a bounded subset that keeps all three
splits (the smoke check used 8 recordings: ~100× realtime). `--stop-after N`
ends a run after N recordings.

## Inventory

The recording list, artist labels and exact-duplicate groups come from the
existing v1 cache (`--base-manifest`, default `data/encodec_corpus/manifest.json`).
Keep `data/encodec_corpus` until v2 is complete; v1 is also what the first run's
checkpoints were trained on.

Audio files under `--audio-dir` (default `train_data`, `""` disables) that the v1
inventory lacks are added too. Their stem is `n` + 15 hex digits of the SHA-256
of the path relative to the audio directory; they have no artist labels and are
tagged `origin: audio_dir` in `job.json`. Adding or moving files later changes
the plan fingerprint, so an unfinished job refuses to resume; use a new
`--out-dir` (finished per-recording outputs cannot be carried over).

As of 2026-11-07: 2,872 inventory recordings plus 551 new files (~28 h; minecraft,
blu velvet, cxlt, dear gravity, new_random, melowmark, owsey, ...) = 3,423
recordings in about 2,850 title families (3,059 train / 182 val / 182 test).

A source that fails to decode, or is under 2 s after trimming, gets
`songs/<stem>.skip.json` with the error and is left out; `complete.json` lists
skipped recordings. Exact-code duplicates the inventory did not know about (for
example a new file that copies an old song under another name) are detected at
assembly and moved to the split of their smallest stem (`duplicate_split_moves`).

## Per-recording processing

1. Decode (soundfile, or FFmpeg for AAC/Opus), mix channels to mono, resample to 32 kHz.
2. Trim leading/trailing audio quieter than 40 dB below the recording's peak
   (`librosa.effects.trim`); recordings under 2 s after trimming fail.
3. Keep only the **first 20 minutes** of what remains (`capped` is recorded).
4. Measure integrated loudness (ITU-R BS.1770 via `pyloudnorm`) and apply gain to
   reach **-16 LUFS**, at most +30 dB. If the 4×-oversampled true peak would
   exceed **-1 dBTP**, lower the gain until it does not. Gain only: no limiter or
   compression, so very dynamic tracks end below -16 LUFS. Material too quiet for
   the loudness gate falls back to peak scaling to -1 dBFS (bounded by +30 dB).
5. Encode in 30-second chunks (float32, TF32 off, deterministic kernels).

Each `songs/<stem>.json` records source hash, loader, trim bounds, samples before
and after the cap, measured loudness, applied gain and method
(`lufs`, `lufs_peak_limited`, `peak_fallback`, ...).

Decoded 30-second excerpts of the smoke subset measured about -17 to -23 LUFS
(intros are quieter than whole tracks) with peaks at or below -0.8 dBFS.

## Splits: song families

Splits are redrawn 90/5/5 over families rather than recordings. A family key is
the file name lower-cased with the bitrate tag, the `Artist - ` prefix and any
variant annotation removed (slowed, reverb, sped up, speed, pitched, nightcore,
loop, hour, extended, version, edit, remix, remaster, reprise, 8d, bass boosted;
bracketed or trailing). Recordings with equal keys, and exact duplicates from the
inventory, are unioned. Families are ordered by `sha256(seed:root)` (seed 42) and
filled by count. Unrelated songs that share a generic title ("memories") end up in
one family; that only keeps them in the same split.

Consequences: all versions of a song are in one split (v1 had e.g. a slowed
upload of a training song in test), and validation/test numbers are not directly
comparable with the first run's.

## Outputs

- `cache.bin` / `cache.index.json`: contiguous int16 codes with per-song provenance.
- `manifest.json`: trainer input with audited splits and fingerprints.
- `complete.json`: recordings, capped count, hours, split sizes.
- `job.json`: frozen plan (sources, splits, settings, weights hash).
- `songs/`: per-recording arrays and records (keep until the corpus is accepted).

Expected size: ~161 hours of audio (v1: ~181 h before the cap), ~230 MB of codes;
the smoke subsets ran at 100-130× realtime, so roughly 1.5-2.5 hours.
