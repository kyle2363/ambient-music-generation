# Resumable DAC-8 corpus encoding

Run from the project root using the independent `.venv-ar` interpreter. Encoding
runs in the foreground and never launches training. Original-only encoding is the
default. Coordinate machine availability before starting the corpus workload.

```powershell
.\.venv-ar\Scripts\python.exe -m src.ar.encode --audio-dir train_data --out-dir data/dac8_corpus --split-from data/ar_manifest.json --device cuda
```

Stop with **Ctrl+C**. To resume, run the **same command**. No `--resume` flag is
needed. Each completed 30-second audio chunk is saved atomically with a hash and
progress record. A stop during a chunk repeats only that unfinished chunk. A stop
after chunk publication but before its journal record also safely repeats that
uncommitted chunk. A partial cache never receives a trainable `manifest.json`.
Final cache assembly is also repeatable if interrupted.

Do not move/change source files, weights, encoder settings, device, or the encoder
implementation during the job. Resume validates them and checks saved chunk
hashes. Restarting may re-decode the current recording and check completed data;
it does not re-encode committed chunks. Two writers cannot share the same output.
Transient Windows file locks receive bounded retries without deleting old state.

The plan-only audit for this corpus found **2,833 recordings**, grouped into
2,539 training, 143 validation and 129 test source identities. Original recording
assignments are carried over. Old augmented aliases inherit their original's
assignment, resolving 526 old conflicts without rewriting old artifacts. Missing
sources, unknown recordings, ambiguous original assignments and cross-split exact
duplicates fail explicitly. The old run's leaked validation remains a limitation
of comparisons against that run.

For a no-GPU inventory audit, append `--plan-only` to the launch command. This
writes/validates the frozen plan and performs no audio encoding. The current
`data/dac8_corpus/` contains only that plan and a lock file; corpus encoding has
not been launched by implementation or tests.

During encoding, `chunks/` and `state/` contain resumable work. On completion:

- `cache.bin` / `cache.index.json`: contiguous int16 DAC-8 codes and provenance.
- `manifest.json`: trainer input, with audited splits and fingerprints.
- `complete.json`: completion status and source/duration/split summary.
- `job.json`: frozen source inventory, settings, weights and implementation hash.

Keep the chunks/state until the encode and listening review are accepted. They
allow interrupted final assembly to be repeated. Original-only codes are estimated
at about 484 MiB; allow at least 2 GiB free for shards, assembly and metadata, in
addition to the source recordings. The short benchmark projects roughly 2–3 hours
for the original corpus under similar machine load.

## Add augmentation later

After the original cache completes, this optional command creates a **separate**
cache containing the originals plus one deterministic pitch-shift variant per
training recording. Validation/test receive no augmentation. It resumes with the
same command, independently of the original job.

```powershell
.\.venv-ar\Scripts\python.exe -m src.ar.encode --base-cache data/dac8_corpus --out-dir data/dac8_corpus_pitch1 --augmentation pitch-v1 --variant 1 --device cuda
```

`pitch-v1` chooses a reproducible shift in [-2,+2] semitones using source identity,
variant number and seed, preserves duration, peak-normalizes to 0.99, and encodes
from the **original waveform**, rather than from decoded DAC audio. It is an
explicit optional recipe; it does not reuse the old pitch/stretch/EQ pipeline.
The original cache and its manifest are unchanged. For a different variant, use a
new output directory and `--variant 2`, still pointing at the original-only cache.
Each such output contains the originals plus the requested variant; these jobs
do not chain or automatically accumulate earlier variants.

The reader samples original/augmented alternatives deterministically within a
training source identity. Held-out crops always use originals. Adding augmentation
changes the dataset fingerprint, so a running trainer cannot silently resume
against the augmented dataset. Select that dataset explicitly for a new run.

## Recordings added after the encode started

Keep the completed cache intact and build a separate expanded dataset:

```powershell
.\.venv-ar\Scripts\python.exe -m src.ar.extend_cache --base-cache data/dac8_corpus --audio-dir train_data --out-dir data/dac8_corpus_expanded --device cuda
```

The extension inventories newly added audio paths, verifies that all original
recordings are present and unchanged, and reuses the original committed arrays
via hard links (or copies if links are unavailable). It clones progress journals
under a new job fingerprint, then uses the unchanged encoder to process only new
recordings. The completed base cache and frozen encoder implementation are not
rewritten. Existing source splits remain fixed. Exact file duplicates inherit the
existing source identity/split; other additions receive reproducible 90/5/5 hash
assignments based on seed and content hash. Conflicting exact-code duplicates
fail manifest preparation for explicit review.

Rerun the same extension command after stopping to resume. Add `--plan-only` for
an inventory/count audit without encoding. If additional recordings arrive after
an extension starts, finish that frozen extension first, then extend its completed
output into another new directory. The expanded `manifest.json` is a new dataset
fingerprint and must be selected explicitly for training. It is also usable as
the base for a later augmentation job.

Extension verification uses up to 24 workers to hash original sources and check
reused chunks in parallel. For caches up to 2 GiB of code arrays, verified arrays
are retained read-only in RAM through encoding/assembly. Cached reads are guarded
by the recorded hash, chunk shape and file size/mtime; changed files fall back to
full verification. This accelerates file handling without changing the frozen
audio encoder or its numerical settings. Completed copy journals are reused on
resume, and the core reader still rejects corrupted chunks.
