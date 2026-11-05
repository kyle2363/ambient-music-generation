# AR music generator v2

The new unconditional AR implementation is `src/ar/`. It uses four delayed DAC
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
fidelity. The runtime's default remains all four codebooks.

To extend the completed 2,000-update pilot explicitly, use configs/ar_pilot_long.json with --resume runs/ar_pilot/last.pt --extend-steps 8000. This preserves optimizer/sampling state, uses a new 10,000-update cosine horizon, and writes runs/ar_pilot_long. For subsequent interruption recovery use that config and runs/ar_pilot_long/last.pt without --extend-steps. The extension raises LR from the old floor according to the new horizon; it is a deliberate schedule change, not an exact continuation of the old decay.
