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
re-encoded. Encoder settings, codec weights, device and the base inventory must
match `job.json`, or the job refuses to resume into that directory. Only one
writer may use an output directory. `manifest.json` (the trainer input) appears
only after every recording is done.

## Adding songs

Add files to `train_data` at any time and rerun the same command, during an
unfinished encode or after a finished one. The job prints how many sources were
added/removed, encodes only the new ones, reuses every finished recording, and
reassembles `cache.bin`/`manifest.json`. Existing families never change split
(see below). A file that was moved or renamed gets a new stem and is encoded again;
its old output is ignored. Reassembly changes the dataset fingerprint, so a
training run on the earlier manifest cannot silently resume on the new one; start
a new run (or use a new `out_dir`). Do not reassemble while a trainer reads the cache.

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
tagged `origin: audio_dir` in `job.json`.

As of 2026-11-08: 2,872 inventory recordings plus 593 new files (minecraft, blu
velvet, cxlt, dear gravity, new_random, melowmark, owsey, ...) = 3,465 recordings
(3,102 train / 172 val / 191 test).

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
4. **Boost-only loudness.** Measure integrated loudness (ITU-R BS.1770 via
   `pyloudnorm`). A recording quieter than **-16 LUFS** is raised toward it, by at
   most +30 dB and only as far as its 4×-oversampled true peak stays at or below
   **-1 dBTP**. A recording at or above -16 LUFS, or with no peak headroom, is left
   exactly as it is (`method` ends in `_unchanged`): nothing is ever turned down,
   and there is no limiter or compression. Material too quiet for the loudness gate
   falls back to raising its peak to -1 dBFS (bounded by +30 dB).
   `python -m bench.loudness_review measure|export` lists every recording's gain
   and writes before/after excerpts to judge the boost limit.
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
inventory, are unioned. A family's label is its smallest key; the first 32 bits
of `sha256("42:" + label)` mod 1000 pick train (<900), val (<950) or test. The
split therefore depends only on the family's own title, so adding recordings never
moves an existing family, and a new upload of a known song joins that song's
split. Ratios are 90/5/5 in expectation, not exactly. Unrelated songs that share a generic title ("memories") end up in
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
