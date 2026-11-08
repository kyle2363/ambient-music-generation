# DAC-8 phases 1–3 — November 5, 2026

The runtime supports DAC-4 and DAC-8 using the same frozen DAC weights. Existing
DAC-4 configs and cache/checkpoint files were left intact. Transformer and sampler
prediction code was unchanged. Optional codec preprocessing and GUI dependencies
remain outside the trainer import graph.

## Checks performed

- The existing `runs/ar_pilot/best.pt` produced a bit-identical greedy continuation
  against a reference captured before editing: 150 prompt frames plus ten new
  frames. Evidence: `runs/dac8_checks/dac4_regression.json` and reference tensor.
- Ten source recordings were selected by existing source identity from eight
  training groups, one validation group and one test group. Each excerpt is eight
  seconds starting ten seconds after full-recording trimming. The separate cache
  is `data/dac8_small_fp32/`, with original split memberships preserved.
- Every on-disk cached code matched a fresh encode; each cached/fresh decode had
  zero sample difference. `verification.json` and `cache.index.json` record source
  paths/hashes, settings, trim/crop positions and the DAC weights fingerprint.
- Two initial cache attempts exposed AAC backend support and GPU precision
  issues. FFmpeg handles AAC; full float32 deterministic encoding disables TF32.
  The failed directories `data/dac8_small`, `data/dac8_small_verified` and
  `data/dac8_small_deterministic` are diagnostic artifacts, not accepted datasets.
- The eight-clip width-128/four-layer gate completed 3,000 updates within its
  180-second training budget. It saved/reloaded at update 2,851. All eight prompts
  were preserved and all eight generated continuations had **100% token accuracy**,
  including every codebook. Evidence and WAVs: `runs/ar_overfit_eight_dac8/`.
- This intentionally overfit model's held-out validation CE was 13.2713. The gate
  demonstrates consistency and resumption, not generalization or musical quality.
- The full CPU suite passed **79 tests**, including both codec counts, delayed
  masks, two-second prompts, cache equivalence/causality, exact trainer resume,
  safe fresh-process loading, mismatch rejection, metrics, preprocessing/cache
  verification, duration and GUI construction/load/generation callbacks.
- The saved DAC-8 gate checkpoint also generated through `src.ar.generate` on CPU
  with a two-second audio prompt, writing exactly 48,960 samples for a 2.04-second
  output at `runs/dac8_checks/cli_continuation.wav`.
- `uv --cache-dir .uv-cache pip check --python .venv-ar/Scripts/python.exe`
  passed for all 123 installed packages. Sandbox temp restrictions required a
  workspace pytest base directory. GUI construction fixtures replace Gradio's
  lock/event factories to avoid opening local sockets; they do not launch a server.

## Remaining gates

Listening review of the new cache exports is pending. The original wobble passage
and the earlier three reviewed tracks could not be identified, so that exact
comparison remains unresolved. No claim of improved audio or music quality is made.

Corpus encoding and sustained pilot training have not started. They require the
user's machine-readiness confirmation. Plan: re-encode the corpus separately,
carry source split assignments over with a complete matching audit, train a fresh
width-256/six-layer model on eight-second clips for at most 10,000 updates, and
listen at 2,000/5,000/10,000 using the same held-out two-second prompts and seeds.
Score only the six generated seconds; compare per-codebook CE and coarse-stream
repetition. Better fidelity plus longer musical continuity earns consideration
for a larger run. Cleaner drones/screeches call for coarse-token investigation.

## Follow-up: encoding estimate and augmentation audit

The old cache contains 117.386 hours of original entries and 118.160 hours of
augmented entries. Original-only DAC-8 codes would occupy about 484 MiB, excluding
indexes/reviews. On this RTX 5080 Laptop GPU, three full-float32 30-second encode
timings were 0.379, 0.496 and 0.529 seconds after warmup: about 64 times real time.
GPU encoding alone projects to 110 minutes; budget roughly 2–3 hours including
source decoding, preprocessing, hashing and disk writes, with additional allowance
if the machine is shared or throttles. This is a short-chunk projection, not a
completed corpus benchmark. Evidence: `runs/dac8_checks/encoding_timing.json`.

An audit normalizing legacy `_augN` suffixes found **526 source identities spanning
different old splits**, including 255 spanning train/validation and 257 spanning
train/test. The importer had grouped repeated exact stems, but did not identify
these augmented aliases. Thus the old run's held-out metrics may be contaminated
by source overlap. Existing files/checkpoints/splits have not been rewritten.
Evidence: `runs/dac8_checks/augmentation_split_audit.json`.

Before corpus encoding/pilot preparation, resolve originals and augmented aliases
under a single source identity and freeze a clean split; flag any old conflicting
assignments rather than blindly transferring them. No augmentation is planned for
the new encode. Previous listening prompts remain useful for audible comparisons,
but old validation scores should not be treated as a clean generalization baseline.
