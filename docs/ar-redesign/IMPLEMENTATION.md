# AR v2 implementation status — November 4, 2026

Implemented on `feat/ar-v2`. The original snapshot and legacy runtimes are retained.
The new code is under `src/ar/`, with an independent `.venv-ar`, pinned dependencies,
pilot/base/overfit JSON recipes, regression tests, bounded smoke tooling, and a
separate AR-only GUI. The active command reference is the project README.

## Delivered

- Four delayed parallel codebook streams with separate embeddings/heads, one
  predictor, causal single-token/chunk KV caching, and exact prompt preservation.
- Coordinate-derived loss masks, fp32 CE, correctly bounded LR warmup/cosine floor,
  finite-gradient checks, deterministic crop sampling, and structured JSONL metrics.
- Atomic, weights-only-loadable v2 checkpoints with strict architecture/codec/data
  checks, optimizer/RNG/sampling counters, source hashes, and exact resumption.
- Routine/full validation candidate selection and explicit frozen-model evaluation;
  the training process does not consume test data.
- Read-only cache import, content and source-identity grouping, deterministic
  splits, codec fingerprints, review exports, code/audio collapse summaries.
- CLI generation and an AR-only GUI sharing the same generation function. The GUI
  defaults to CPU, disables analytics, and loads models only after user action.
- Safe prompt-duration bounds and exact 24 kHz output lengths. DAC's odd decoder
  stride produces eight fewer samples than T*320; continuous latent boundary
  extension fixes this before trimming, without changing discrete tokens.
- The shared `.venv` junction was not modified. The independent environment passes
  dependency checks, including audiotools' protobuf constraint.

## Verified

- 39 CPU regression tests pass in the independent environment. Coverage includes
  causality/cache chunks, prompt boundaries, masked losses, safe fresh-interpreter
  checkpoint loading, grouped data isolation, exact resume, bf16 arithmetic, GUI
  construction, LR boundaries, final candidate selection, and audio duration.
- Two production-path GPU checks used width-128/four-layer models on one four-second
  clip. Both seeds reached 100% exact free-generation token accuracy. Each completed
  1,000 updates in about 37 training seconds, within its 45-second training budget.
  Peak allocated tensor memory was about 119/134 MiB. Full/cached greedy outputs
  matched. These deliberately overfit a single excerpt and do not measure useful
  new music or held-out generalization.
- The production generation CLI loaded the tiny checkpoint in a fresh process and
  exported exactly 96,000 samples at 24 kHz. Its waveform matched the codec-only
  reference exactly (maximum absolute difference 0).
- The real cache contains 5,690 entries, 5,668 distinct encoded payloads, and 24
  repeated source IDs with different encoded payloads. Unioning those identities
  produces 5,644 source groups (~234.04 hours): 5,079 train, 282 validation, 283 test.
  No original cache bytes were rewritten. Acoustic near-duplicates remain possible.
- Five four-second codec review files were exported. Their listening review is
  pending; no auditory assessment is claimed.

Raw bounded-check evidence is in `implementation_checks.json`. Tests/checks use
the actual new production predictor/trainer/sampler, not the earlier prototype.

## Ready commands

Run from the project root using `.venv-ar/Scripts/python.exe`:

```powershell
.\.venv-ar\Scripts\python.exe -m pytest tests/ar -q
.\.venv-ar\Scripts\python.exe -m src.ar.gui
```

The current tiny overfit checkpoints are under `runs/ar_checks_initial/seed_42/`
and `seed_43/`. They are ignored by Git and are correctness fixtures, not usable
music generators. The new GUI can load them for interface checks.

## Not started / user coordination

**No pilot, main, full-corpus, or background training was started.** The GPU checks
finished and released their resources. Before sustained training, notify the user
and wait until their computer is ready. This resource rule is recorded in AGENTS.md.

Remaining gates, in order:

1. Listen to codec review examples and confirm recognizable musical content.
2. Run the eight-distinct-clip/two-second-prompt memorization check (up to 3,000
   updates), with computer availability coordinated first:
   `python -m bench.ar_v2_overfit_eight --device cuda --export-audio`.
3. Run/review the 2,000-update eight-second pilot in `configs/ar_pilot.json`.
4. Only after the pilot passes, run the 42M-parameter twenty-second main recipe.
5. Review musical quality, freeze a checkpoint, then evaluate once on test data.

Artist conditioning remains a separate follow-on. The GUI/CLI implementation is
ready for trained checkpoints; useful novel music remains unproven until these
quality gates are completed.
