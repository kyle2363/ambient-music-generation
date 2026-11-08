# AR music generator v2

Unconditional delayed-parallel autoregressive music model over frozen
**EnCodec-32k** codes (4 codebooks × 2048 entries, 50 Hz, 32 kHz mono). Runtime:
`src/ar/`. Legacy flat AR, autoencoder and diffusion code (`src/*.py`) is kept
unchanged for old weights only.

**No trained model is bundled.** Short correctness tests are allowed; sustained
training or corpus encoding waits until the user says the computer is free.

## Workflow

```powershell
# 1. Encode corpus v2 (~1.5-2.5 h, GPU ~3 GB). Ctrl+C anytime; rerun the same command to resume.
Encode_EnCodec.cmd
# 2. Train in bursts (default 90 minutes). Rerun to continue from runs/ar_encodec_v2/last.pt.
Train_EnCodec_Burst.cmd 90
# 3. Listen: routine samples land in runs/ar_encodec_v2/samples/step_XXXXXX/ every 5,000 updates, or
.\.venv-ar\Scripts\python.exe -m src.ar.generate --checkpoint runs/ar_encodec_v2/best.pt --seconds 20 --out runs/sample.wav
# 4. Larger listening set + browser gallery (inference only, ~2 min on GPU):
.\.venv-ar\Scripts\python.exe -m bench.ar_encodec_listen --checkpoint runs/ar_encodec_v2/best.pt --out runs/ar_encodec_v2/listening
Listen_EnCodec.cmd
```

`Listen_EnCodec.cmd` serves `runs/ar_encodec/listening_final` (the first run);
point `--directory` at another listening folder to browse a newer set.

## Corpus v2

`python -m src.ar.encode` re-encodes every recording listed in the existing
`data/encodec_corpus` (the inventory: source paths, artists and exact-duplicate
groups), plus any audio file in `train_data` the inventory lacks (593 new files
as of 2026-11-08), into `data/encodec_corpus_v2`. Unreadable or too-short files
are skipped and listed in `complete.json`. **To add songs later**, put them in
`train_data` and rerun `Encode_EnCodec.cmd`: only new files are encoded and
existing songs keep their split. Per recording: mono, 32 kHz, 40 dB edge
trim, **first 20 minutes only**, then a **boost-only** loudness step: quieter
tracks are raised toward **-16 LUFS** (at most +30 dB, never past a **-1 dBTP**
true peak); nothing is turned down, limited or compressed.
`python -m bench.loudness_review measure|export` reviews the gains with
before/after excerpts.

Splits are redrawn 90/5/5 over **song families**. An original and its slowed,
reverb, sped-up, pitched, remix, extended or loop uploads share one family (the
title with artist, bitrate tag and variant annotations removed), and exact
duplicates are always joined, so no variant of a training song is held out.
`--plan-only` prints the family/split summary without encoding. Details:
[`docs/ar-redesign/ENCODING.md`](docs/ar-redesign/ENCODING.md).

Why: in corpus v1, 92 recordings of 15+ minutes (hour-long loops and mixes) were
44% of training audio under duration-weighted sampling; with the 20-minute cap
they are about 23%. v1 was peak-normalized only, so generations were quiet, and
slowed/sped-up uploads of training songs sat in validation/test.

## Training

`configs/ar_encodec_v2.json`: width 512, 12 layers, 8/4 heads, FF 1536 (46.2M
params), residual/feed-forward dropout 0.1, weight decay 0.1 (matrices only),
**20-second crops**, batch 8 × accumulation 2, AdamW 3e-4 with 1,000 warmup
updates and cosine to 3e-5 over **15k updates** (about eight passes over the
165.6 h training split; 8.6 h validation, 10.9 h test, 186.4 h total), duration-weighted source
sampling, validation every 500 updates, `last.pt` every 500, snapshots and audio
samples every 2,500. The first run plateaued while the LR was still near peak,
so the horizon is sized to finish annealing; `--extend-steps` re-stretches the
cosine and should not be used to lengthen a run that is already decaying.
v2 result: full-validation CE 4.038 at 15k (still improving, train/val gap 0.13);
prompted continuations held their level, but 4 of 6 unconditional samples
drifted quiet or into digital silence.
`configs/ar_encodec.json` is the first run's recipe (corpus v1, 10-second crops;
best validation CE ≈ 3.935 at ~26k updates, flat from 24k).

`configs/ar_encodec_v3.json` (what `Train_EnCodec_Burst.cmd` now runs, into
`runs/ar_encodec_v3`) is v2 plus **14 layers** (52.5M params), 20k updates and
**soft song-edge weighting**:
a crop start is accepted with a smoothstep weight ramping from `edge_floor` 0.25
at the song start (over 10 s) and at the song end (crop end within 20 s), so
fade-outs and intros are sampled less but never excluded. The source choice and
cache are unchanged; validation windows are unchanged, so CE compares with v2.
On corpus v2 it cuts crops ending within 15 s of a song end from 11.1% to 6.7%
and crops starting in the first 5 s from 3.7% to 1.8%. It barely changes exact
digital silence (0.70% to 0.67% of crop frames), which sits mostly in gaps
inside long mixes. Routine samples now use distinct mid-song validation
prompts (6 unconditional, 4 continuations) and log the quiet fraction (250 ms
windows below -45 dBFS) in `report.json` and `metrics.jsonl`.
v3 result: full-validation CE 3.931 at 20k (−0.107 vs v2; per codebook
2.95/3.87/4.28/4.62; train/val gap 0.19). Unconditional quiet fraction peaked
near 33% at 10k and fell to 4% by 20k; continuations stayed at 0%.

The trainer saves `last.pt`, periodic states, up to five best validation
candidates and `best.pt`; final selection evaluates the candidates on full
validation. Ctrl+C keeps the last completed checkpoint (partial accumulation is
not resumable). Nonfinite values or OOM stop with diagnostics; the recipe is
never changed silently. `--stop-after N --max-wall-seconds S --no-finalize`
bound debug invocations. Training never reads test data.

## Generate, GUI and evaluation

```powershell
.\.venv-ar\Scripts\python.exe -m src.ar.generate --checkpoint runs/ar_encodec/best.pt --prompt input.wav --prompt-seconds 5 --seconds 20 --seed 42 --out runs/continuation.wav --device cuda
.\.venv-ar\Scripts\python.exe -m src.ar.gui
# Only for a frozen candidate; test data is not for model selection.
.\.venv-ar\Scripts\python.exe -m src.ar.evaluate --checkpoint runs/ar_encodec_v2/best.pt --split test --out runs/test_report.json --device cpu
```

Duration includes the prompt and must fit 30 seconds and the checkpoint context.
Sampling defaults: temperature 1, top-k 250, top-p 1, seed 42 (temperature 0 is
greedy). In listening tests temperature 0.9/top-k 50 faded to silence more often
than 1.0/top-k 250. Prompt codes and structural pads are forced consistently.
Checkpoints use `weights_only=True` with strict architecture/codec/data checks
and optimizer/RNG/sampling state.

## Environment and checks

Use `.venv-ar`; `.venv` is a junction into another project and must not be modified.

```powershell
uv venv .venv-ar --python 3.13
uv pip install --python .venv-ar/Scripts/python.exe -r requirements/ar-windows-py313.lock --index-strategy unsafe-best-match --link-mode copy
uv pip check --python .venv-ar/Scripts/python.exe
.\.venv-ar\Scripts\python.exe -m pytest tests/ar -q
```

Inputs: `requirements/ar.txt` (trainer), `ar-codec-review.txt` (EnCodec
encode/decode, loudness), `ar-dev.txt`, `ar-gui.txt`. Stack: PyTorch 2.13 CUDA 13,
TorchAudio 2.11. EnCodec-32k weights are CC-BY-NC (non-commercial use). The
trainer imports no GUI, plotting or codec code; it reads cached codes.

Announced tiny GPU checks (memorization/correctness, not music quality):

```powershell
# Two width-128 models, one 4-second clip, at most 45 training seconds each.
.\.venv-ar\Scripts\python.exe -m bench.ar_v2_smoke --device cuda --out-dir runs/ar_checks
# Eight fixed 4-second clips, at most 180 training seconds and 3,000 updates.
.\.venv-ar\Scripts\python.exe -m bench.ar_v2_overfit_eight --device cuda --check-resume --export-audio
```

## History

Original baseline: `7e07be4` (tag `baseline/pre-ar-redesign-2026-11-04`). Design:
`docs/ar-redesign/PLAN.md`. The DAC-4/DAC-8 pilots, prefix-2 probe, oracle
slow-guide experiments and codec comparison were removed from the tree after
commit `1aee006`, which snapshots them. Historical agent instructions:
`docs/legacy/AGENTS_PRE_AR_V2.md`; older architecture/diffusion notes are in
`docs/legacy/`.
