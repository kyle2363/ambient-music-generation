# AR music generator v2

## Current direction: EnCodec-32k (November 7, 2026)

Listening showed EnCodec-32k reconstructions (4 books, 2048 entries, 50 Hz) equal
to or better than DAC-4 on every ambient test clip, with a third of DAC-8's tokens
per second (200 vs 600). Earlier runs failed mainly from far too little training
(13–25 minute runs), so the plan is one 46M model trained in 1–2 hour bursts.
Compare codecs yourself with `Listen_Codecs.cmd` (`bench/codec_compare.py`).

```powershell
# 1. Encode the corpus (~2.5–3 h at ~65x realtime, GPU ~3 GB). Ctrl+C anytime; rerun to resume.
#    Reuses the DAC8 expanded corpus's recordings and exact train/val/test splits.
.\.venv-ar\Scripts\python.exe -m src.ar.encode_encodec --out-dir data/encodec_corpus --device cuda
# 2. Train in bursts (default 90 min; ~3.6 updates/s, ~2.7 GB VRAM -> ~19k updates/burst).
Train_EnCodec_Burst.cmd 90
# 3. Listen: samples/step_XXXXXX/ under runs/ar_encodec every 5,000 updates, or
.\.venv-ar\Scripts\python.exe -m src.ar.generate --checkpoint runs/ar_encodec/last.pt --seconds 10 --out runs/sample.wav
```

`configs/ar_encodec.json`: width 512, 12 layers, 8/4 heads, FF 1536 (46.2M params),
no dropout, 10-second crops, batch 8 x accumulation 2, LR 3e-4 cosine to 3e-5 over
100k updates (~5 bursts), duration-weighted source sampling, `last.pt` every 500
updates, full snapshots every 10k. Requires `requirements/ar-codec-review.txt`
(transformers, safetensors) only for encoding/decoding, not for the trainer.
EnCodec-32k weights are CC-BY-NC (non-commercial use).

The new unconditional AR implementation is `src/ar/`. It supports four or eight delayed DAC
codebook streams, separate embeddings/heads, and one predictor for training,
validation, and generation. Legacy flat AR and diffusion remain unchanged.

**No newly trained music model is bundled.** Short correctness tests are allowed;
pilot/main training must wait until the user has prepared computer availability.

## Independent environment

Use `.venv-ar`; `.venv` is a junction into another project and must not be modified.
The resolved Windows/Python 3.13 development and GUI dependencies are pinned:

```powershell
uv venv .venv-ar --python 3.13
uv pip install --python .venv-ar/Scripts/python.exe -r requirements/ar-windows-py313.lock --index-strategy unsafe-best-match --link-mode copy
uv pip check --python .venv-ar/Scripts/python.exe
```

Smaller input sets are `requirements/ar.txt`, `ar-dev.txt`, and `ar-gui.txt`.
The tested stack is PyTorch 2.13 CUDA 13, TorchAudio 2.11, DAC 1.0; audiotools'
declared protobuf constraint is satisfied with 3.19.6. Training imports no GUI,
plotting, TensorBoard, or legacy trainer modules.

## Data and short checks

The importer validates offsets, ranges, byte size and fingerprints without
changing cache bytes. It groups exact-code duplicates and variants sharing a
source ID before deterministic 90/5/5 splitting. Near-duplicates with different
IDs and different codes remain a limitation. Original encoding provenance is
unverified, but current cache and decoder weights are fingerprinted.

```powershell
.\.venv-ar\Scripts\python.exe -m src.ar.data --cache-dir data/encoded_cache --out data/ar_manifest.json
.\.venv-ar\Scripts\python.exe -m src.ar.review_codec --device cpu --out-dir runs/codec_review
.\.venv-ar\Scripts\python.exe -m pytest tests/ar -q
```

The importer/inference expect cached DAC weights at
`~/.cache/descript/dac/weights_24khz_8kbps_0.0.4.pth`. The importer also accepts
`--codec-weights`. Listen to the codec examples before training; they establish
the fidelity ceiling. Tests use CPU fixtures/tiny updates and no codec downloads.

Optional **tiny GPU check**, announce it before running: two width-128 models,
one four-second clip, at most 45 training seconds per seed. Use a fresh output
directory on repeats. It checks memorization, not general music quality.

```powershell
.\.venv-ar\Scripts\python.exe -m bench.ar_v2_smoke --device cuda --out-dir runs/ar_checks
```

After coordinating availability, the separate eight-clip gate has a 180-second
training-loop budget and a 3,000-update ceiling. It must pass before the pilot:

```powershell
.\.venv-ar\Scripts\python.exe -m bench.ar_v2_overfit_eight --device cuda --export-audio
```

## Training: coordinate availability first

These are manual launch commands, not completed training results:

```powershell
# Pilot: eight-second clips, 2,000 optimizer updates.
.\.venv-ar\Scripts\python.exe -m src.ar.train --config configs/ar_pilot.json --device cuda
# Main: ~42M parameters, twenty-second clips, 20,000 optimizer updates.
# Start only after the pilot's metrics and generated audio pass review.
.\.venv-ar\Scripts\python.exe -m src.ar.train --config configs/ar_base.json --device cuda
# Resume using the original configuration (out_dir may change).
.\.venv-ar\Scripts\python.exe -m src.ar.train --config configs/ar_pilot.json --resume runs/ar_pilot/last.pt --device cuda
```

Main defaults: batch four, accumulation eight, AdamW at 3e-4, 1,000 warmup updates,
cosine floor 3e-5, bf16 autocast. Pilot: batch four/accumulation four, 100 warmup
updates. No artist guidance, smoothing, melody loss, curriculum, or EMA. Metrics
include per-head CE/accuracy, source crops, LR, gradients, throughput and memory.

The foreground trainer saves `last.pt`, periodic states, up to five best routine
validation candidates, and `best.pt`. Final selection evaluates retained candidates
on full validation and writes `selection.json`. Listening review remains required;
training never accesses test data.

`--stop-after N --max-wall-seconds S --no-finalize` bounds debug invocations.
The deadline applies at optimizer boundaries, excluding initial validation and
serialization. Ctrl+C during accumulation retains the previous completed saved
checkpoint; partial gradients are not resumable. Nonfinite values/OOM stop with
diagnostics instead of changing the recipe or retrying silently.

## Generate, GUI, and final evaluation

```powershell
.\.venv-ar\Scripts\python.exe -m src.ar.generate --checkpoint runs/ar_pilot/best.pt --seconds 8 --seed 42 --out runs/sample.wav --device cuda
.\.venv-ar\Scripts\python.exe -m src.ar.generate --checkpoint runs/ar_pilot/best.pt --prompt input.wav --prompt-seconds 2 --seconds 8 --seed 42 --out runs/continuation.wav --device cuda
.\.venv-ar\Scripts\python.exe -m src.ar.gui
# Only after freezing the candidate; test data is not for model selection.
.\.venv-ar\Scripts\python.exe -m src.ar.evaluate --checkpoint runs/ar_pilot/best.pt --split test --out runs/test_report.json --device cpu
```

The AR-only GUI defaults to CPU and loads models on user action. It uses the CLI
generation function. The old `python -m src.gui` remains for legacy weights. The
new GUI is ready for checkpoint tests; musical quality still requires training.

Duration includes the prompt and must fit both 30 seconds and checkpoint context.
Sampling defaults: temperature 1, top-k 250, top-p 1, seed 42; temperature zero is
greedy. Prompt code coordinates and structural pads are forced consistently.
Output is 24 kHz mono at the exact sample count. An eight-sample DAC decoder
shortfall is handled by extending the continuous latent boundary before trimming,
without adding silence or inventing a codebook token.

V2 checkpoints use `weights_only=True`, strict architecture/codec/data checks,
plain configs, and optimizer/RNG/sampling/schedule state. Legacy weights are not
convertible by this loader; new training starts from scratch.

## History and remaining gates

Original baseline: `7e07be4`, tag `baseline/pre-ar-redesign-2026-11-04`.
Design: `docs/ar-redesign/PLAN.md`. Historical agent instructions:
`docs/legacy/AGENTS_PRE_AR_V2.md`. The old architecture, improvement, and diffusion
documents are historical, not the current runtime contract.

Still required: codec listening review, eight-clip memorization, coordinated pilot
and main training, musical assessment, and frozen-checkpoint test evaluation.
Artist conditioning is a separately gated follow-on. No pilot or main run is
automatically launched by testing or completing implementation.

## Lightweight monitoring and explicit listening exports

Routine pilot/main monitoring now exports one unconditional example and one
continuation, rather than twenty examples. Export duration is printed separately
and logged as audio_export. Saved checkpoints/configs from earlier runs are not
modified. Resume permits changing sample_every/sample_count/prompt_sample_count;
optimizer, data, and schedule settings must still match. Full validation candidate
selection at completion remains separate; --no-finalize skips it for short checks.

For a larger listening batch, run explicitly (this is inference, not training):

```powershell
.\.venv-ar\Scripts\python.exe -m src.ar.export_samples --checkpoint runs/ar_pilot/best.pt --out-dir runs/listening --count 4 --device cuda
```

For matched-reference codebook/sampling diagnostics:

```powershell
.\.venv-ar\Scripts\python.exe -m bench.ar_pilot_diagnose --device cuda --out outputs/pilot_diagnosis
```

The diagnostic uses two held-out excerpts, two-second real prompts and two-second
continuations. It exports matched references, real-history argmax predictions,
greedy continuations, normal sampling, and cooler sampling with one through four
DAC codebooks. Partial-codebook decoding is diagnostic and naturally lowers
fidelity. The runtime decodes all codebooks configured by the checkpoint by default.

To extend the completed 2,000-update pilot explicitly, use configs/ar_pilot_long.json with --resume runs/ar_pilot/last.pt --extend-steps 8000. This preserves optimizer/sampling state, uses a new 10,000-update cosine horizon, and writes runs/ar_pilot_long. For subsequent interruption recovery use that config and runs/ar_pilot_long/last.pt without --extend-steps. The extension raises LR from the old floor according to the new horizon; it is a deliberate schedule change, not an exact continuation of the old decay.

## DAC-8 compatibility and bounded checks

Set `model.n_codebooks` to 4 or 8. Codec metadata, caches, training metrics,
unigram baselines and strict checkpoint loading use that count. Existing DAC-4
configs/checkpoints retain their behavior. A model/cache count mismatch fails
before model construction or optimizer updates. DAC-8 starts from scratch;
DAC-4 model weights are not expanded or converted.

`src.ar.build_cache` writes a **new directory** and accepts at most ten excerpts
of at most ten seconds each. It matches the legacy channel mean, 24 kHz
resampling, 40 dB full-recording trim and peak normalization to 0.99 before
selecting the excerpt. Each selected excerpt is encoded as one window; edge
tokens can differ from an excerpt cropped out of an older 30-second encode.
AAC decoding uses FFmpeg if the installed audio backend cannot read it.
Source hashes, decoder choice, trim bounds, crop samples, encoder precision,
settings and DAC weight hash are recorded. Full float32 encoding with TF32
disabled avoids observed nearest-code changes in the eighth residual stream.

The source JSON is a list such as:

```json
[{"stem": "existing_source_stem", "path": "C:/audio/song.wav", "start_seconds": 10, "seconds": 8}]
```

Include eight training identities and at least one validation and test identity
for the eight-clip check. `--split-from` transfers assignments by existing source
stem, not token hash; missing matches and groups spanning different old splits
fail. This bounded cache is a subset, not a pilot dataset. Test recordings may
be codec-verified but are never passed to training or candidate selection.

```powershell
# Explicit short codec check; announce GPU use before running.
.\.venv-ar\Scripts\python.exe -m src.ar.build_cache --sources runs/dac8_checks/sources.json --out-dir data/dac8_small_fp32 --split-from data/ar_manifest.json --device cuda
# Refuses an existing directory. The trainable manifest appears only after verification.
# Decode reviews are under data/dac8_small_fp32/review/.

# Explicit tiny gate: at most 180 training seconds, <=3,000 updates, width <=128.
.\.venv-ar\Scripts\python.exe -m bench.ar_v2_overfit_eight --config configs/ar_overfit_eight_dac8.json --device cuda --max-wall-seconds 180 --check-resume --export-audio
```

The gate writes per-clip/per-stream continuation accuracy, prompt preservation,
resume status, validation metrics and reference/generated WAVs. Passing means
memorization consistency, not useful new music. Routine exports additionally
report `generated_codebooks`, excluding supplied prompt frames from repetition
statistics. Compare per-codebook validation losses; the eight-stream CE average
does not measure the same target mix as the four-stream average.

The initial DAC-8 checks are recorded in `docs/ar-redesign/DAC8_CHECKS.md`.
Corpus encoding and a fresh width-256, six-layer, eight-second pilot remain
pending machine availability. The proposed pilot budget is 10,000 updates, with
listening reviews at 2,000, 5,000 and 10,000, and two routine samples per export.
Use matched held-out two-second prompts, seeds and sampling settings; assess
only the six generated seconds. No test data is used to make this decision.

The resumable corpus encoder is now available as `python -m src.ar.encode`.
It defaults to no augmentation; rerunning the same command resumes completed
30-second chunks. Later pitch augmentation creates a separate dataset with
training-only variants and unchanged held-out originals. See
[`docs/ar-redesign/ENCODING.md`](docs/ar-redesign/ENCODING.md) for start/resume
commands, source split conflict resolution and the optional augmentation command.

## First-two-codebook pilot

`configs/ar_pilot_prefix2.json` trains a fresh two-head model on a fingerprinted,
read-only prefix view of the existing DAC8 corpus. It preserves source groups,
splits, crop descriptors, batch/accumulation, model width/depth and the original
10,000-update learning-rate horizon for a matched-recipe comparison. The
experiment stops at 2,000 updates for listening; 5,000 is the decision ceiling,
not permission to finish the configured 10,000-update schedule. Routine audio
exports are disabled; the explicit matched panel uses temperature 1.15/top-k 250.

```powershell
# Prepare once; never rewrites the original cache.
.\.venv-ar\Scripts\python.exe -m src.ar.project_codebooks --source data/dac8_corpus_expanded/manifest.json --out data/dac8_corpus_expanded/manifest_prefix2.json
# Sustained training requires confirmed computer readiness.
.\.venv-ar\Scripts\python.exe -m src.ar.train --config configs/ar_pilot_prefix2.json --device cuda --stop-after 2000 --no-finalize
.\.venv-ar\Scripts\python.exe -m bench.ar_prefix2_compare --checkpoint runs/ar_pilot_prefix2/last.pt --out-dir runs/ar_pilot_prefix2/listening_2000 --device cuda
```

The listening comparison generates three fixed validation prompts and prompt-free
samples at seeds 42 and 137 for each model. Both decode only their first two
books. It writes full eight-second WAVs and separate six-second generated tails;
reference WAVs contain real two-book codes. Listening remains required to assess
pulse, pitch changes and swells. Neither repetition counts nor validation loss
establish musical quality. No test sources are used and no larger run follows.

## Oracle slow-guide experiment

The separate `src.ar_guided` experiment tests whether a known future 4Hz
pitch-class/RMS guide improves a two-second-prompt/six-second continuation.
It supports correct, time-shuffled and absent continuation guides from one
checkpoint, plus the preserved two-book listening baseline. Reference audit
audio, a frozen seven-clip validation panel, training through the 5,000-update
ceiling and blind comparisons at 2,000 and 5,000 are complete. The early user
assessment found no clear musical win. Training is stopped for the final
musical-quality decision; matched blind A/B pairs compare both checkpoints. See
[the reproducible protocol](docs/ar-redesign/SLOW_GUIDE.md) for exact foreground
commands, resource estimates, checkpoint cadence, blind exports and the audible
stopping rule. Existing unconditional models and checkpoints remain usable.
