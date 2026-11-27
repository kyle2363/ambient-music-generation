# Learning to generate ambient music

I built two ways to generate music, one that predicts compressed audio tokens and another that generates stereo audio in a continuous latent space. Drones were the most convincing result. Give the models a drum or pad prompt and they sometimes pick up the sound, but rarely develop it into much more. I stopped when the available data and the gains I heard from scaling stopped justifying larger runs.

![Frequency over time in a one-minute stereo diffusion generation](docs/project-review/media/one-minute.png)

**Listen** · [One minute of stereo diffusion](docs/project-review/media/ld-oscar.mp3) · [30 seconds of autoregressive generation](docs/project-review/media/ar-oscar.mp3) · [Generated continuation after an eight-second prompt](docs/project-review/media/ld-continuation.mp3)

**Try it from a fresh clone.** Open `docs/project-review/listen.html` in your browser to play all six examples. The gallery and audio are included and work offline. [Listening gallery](docs/project-review/listen.html)

The report follows the first one-clip experiment through the final runs on Brown’s Oscar cluster. It includes the same seed sampled at two checkpoints, a context-length experiment, and the full-validation result. [Project report](docs/project-review/REPORT.md)

## AR v2 command reference

Unconditional delayed-parallel autoregressive music model over frozen
**EnCodec-32k** codes (4 codebooks × 2048 entries, 50 Hz, 32 kHz mono). Runtime:
`src/ar/`. Legacy flat AR, autoencoder and diffusion code (`src/*.py`) is kept
unchanged for old weights only.

**No trained model is bundled.** Short correctness tests are allowed; sustained
training or corpus encoding waits until the user says the computer is free.

## Reproducing a training run

Set up the isolated Python environment described below. To encode corpus v2, the launcher needs the original v1 EnCodec inventory under `data/encodec_corpus` (manifest, binary cache, cache index and artist map), the recordings referenced by that inventory, and the codec weights. The inventory and recordings are local project inputs. If you already have an assembled v2 corpus at `data/encodec_corpus_v2`, start at step 2.

```powershell
# 1. Encode corpus v2 (~1.5-2.5 h, GPU ~3 GB). Ctrl+C anytime; rerun the same command to resume.
.\Encode_EnCodec.cmd
# 2. Train the v3 recipe on corpus v2. Rerun to resume runs/ar_encodec_v3/last.pt.
.\Train_EnCodec_Burst.cmd 90
# 3. The run exports samples every 2,500 updates. Generate another clip from its best checkpoint.
.\.venv-ar\Scripts\python.exe -m src.ar.generate --checkpoint runs/ar_encodec_v3/best.pt --seconds 20 --out runs/sample.wav
# 4. Larger listening set + browser gallery (inference only, ~2 min on GPU):
.\.venv-ar\Scripts\python.exe -m bench.ar_encodec_listen --checkpoint runs/ar_encodec_v3/best.pt --out runs/ar_encodec_v3/listening
.\.venv-ar\Scripts\python.exe -m http.server 7865 --bind 127.0.0.1 --directory runs/ar_encodec_v3/listening
```

Open `http://127.0.0.1:7865/` while the server is running. The historical `Listen_EnCodec.cmd` launcher serves the first run’s gallery.

## Corpus v2

`python -m src.ar.encode` re-encodes every recording listed in the existing
`data/encodec_corpus` (the inventory: source paths, artists and exact-duplicate
groups), plus any audio file in `train_data` the inventory lacks (593 new files
as of 2026-11-08), into `data/encodec_corpus_v2`. Unreadable or too-short files
are skipped and listed in `complete.json`. **To add songs later**, put them in
`train_data` and rerun `Encode_EnCodec.cmd`: only new files are encoded and
existing songs keep their split. Per recording: mono, 32 kHz, 40 dB edge
trim, a duration cap (60 minutes in the launcher, with per-recording overrides), then a **boost-only** loudness step: quieter
tracks are raised toward **-16 LUFS** (at most +30 dB, never past a **-1 dBTP**
true peak); nothing is turned down, limited or compressed.
`python -m bench.loudness_review measure|export` reviews the gains with
before/after excerpts.

Splits are redrawn 90/5/5 over **song families**. An original and its slowed,
reverb, sped-up, pitched, remix, extended or loop uploads share one family (the
title with artist, bitrate tag and variant annotations removed), and exact
duplicates are always joined, so no variant of a training song is held out.
`--plan-only` prints the family/split summary and how many recordings a run
would encode, without encoding. `--max-minutes N` changes the length cap and
`--cap-overrides file.json` (`{"file name": minutes}`) gives single recordings
their own cap; either re-encodes only recordings whose kept length changes.
`configs/encodec_v2_cap_overrides.json` holds the 18 long files found to be
loops or self-repeating mixes at 20 minutes; `Encode_EnCodec.cmd` runs with a
60-minute cap and that file. Details:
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

**V4 step 1 (small A/B pair, see docs/ar-redesign/V4_PLAN.md).**
`configs/ar_v4a_a.json` (control) and `configs/ar_v4a_b.json` (time conditioning)
are width 384, 8 layers (20.5M params), otherwise the v3 recipe, into
`runs/ar_v4a_a` and `runs/ar_v4a_b`. With `time_conditioning` the model adds
bucketed seconds-since-start and seconds-to-end embeddings (0-5, 5-15, 15-30,
30-60, 60+; "remaining" has an extra *unknown* bucket for recordings cut at the
20-minute cap). Sampling defaults to mid-song with 60+ s remaining. Harness:
`python -m bench.ar_v4_harness --checkpoint ... --out ...` (`--end-ramp` asks a
conditioned model for an ending; `--temperature 1,0.9,0.9,0.9` sets per-codebook
temperature). `src.ar.evaluate --other-dataset` scores an older checkpoint on
the current validation split.

Run C (`configs/ar_v4a_c.json`, `Train_V4a_C.cmd`, into `runs/ar_v4a_c`) is run
A with `exclude_end_seconds` 30 in place of the soft end ramp: no training crop
reaches the last 30 s of its recording, and recordings too short for one full
crop before the cutoff are never drawn (0 = off, the schedule is then
unchanged). The cache and validation windows are untouched.
Run D (`configs/ar_v4a_d.json`, `Train_V4a_D.cmd`, 20,000 updates in
`runs/ar_v4a_d`) uses `exclude_end_seconds` 15, then an S-curve over the 20 s
before the cutoff rising from `edge_end_floor` 0.05 to full weight
(`edge_end_floor` is the end ramp's own floor; unset, it equals `edge_floor`).
`python -m bench.ar_v4_diagnose --control ... --conditioned ... --out ...`
scores validation CE by track position, with conditioning ablations, and
measures quiet and level change on real validation audio.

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
encode/decode, loudness), `ar-dev.txt`, `ar-gui.txt`, `ld-vae.txt` (diffusers,
for the VAE below). Stack: PyTorch 2.13 CUDA 13,
TorchAudio 2.11. EnCodec-32k weights are CC-BY-NC (non-commercial use). The
trainer imports no GUI, plotting or codec code; it reads cached codes.

Announced tiny GPU checks (memorization/correctness, not music quality):

```powershell
# Two width-128 models, one 4-second clip, at most 45 training seconds each.
.\.venv-ar\Scripts\python.exe -m bench.ar_v2_smoke --device cuda --out-dir runs/ar_checks
# Eight fixed 4-second clips, at most 180 training seconds and 3,000 updates.
.\.venv-ar\Scripts\python.exe -m bench.ar_v2_overfit_eight --device cuda --check-resume --export-audio
```

## Latent-diffusion side test (`src/ld`)

Separate from `src/ar` and from the legacy diffusion modules. So far it is only
a frozen wrapper for the Stable Audio Open VAE (`src/ld/vae.py`: stereo
44.1 kHz, 64-channel latents at 21.5 per second), a codec ceiling test and the
latent corpus encoder (`src.ld.encode`), and a rectified-flow transformer with
its trainer (`src.ld.train`, config `configs/ld_v1_small.json`, 23M) and sampler
(`src.ld.generate`, decodes with the VAE; the trainer never imports diffusers). Plan, test results and the other options considered:
`docs/ld/PLAN.md`.

The VAE is gated on Hugging Face under the Stability AI Community License.
Accept the terms on the `stabilityai/stable-audio-open-1.0` page while signed
in, then fetch only its `vae` folder; no code here downloads it:

```powershell
.\.venv-ar\Scripts\hf.exe download stabilityai/stable-audio-open-1.0 --include "vae/*"
# Announced GPU check, inference only: 10 mid-song validation excerpts of 30 s.
.\.venv-ar\Scripts\python.exe -m bench.ld_vae_recon --device cuda
.\.venv-ar\Scripts\python.exe -m pytest tests/ld -q
# Sustained training, needs readiness. Stops and saves after --max-minutes; resume with --resume.
.\.venv-ar\Scripts\python.exe -m src.ld.train --config configs/ld_v1_small.json --device cuda --max-minutes 180
.\.venv-ar\Scripts\python.exe -m src.ld.train --config configs/ld_v1_small.json --device cuda --resume runs/ld_v1_small/last.pt
# Samples (EMA): unconditional windows and 8 s-prefix continuations of validation songs.
.\.venv-ar\Scripts\python.exe -m src.ld.generate --checkpoint runs/ld_v1_small/last.pt --device cuda
# 60 s windows, warm-started from ld_v1_base step 30k; needs readiness, plug the laptop in.
.\Train_LD_60s.cmd
# Long pieces from it can carry up to 30 s of context between windows.
.\.venv-ar\Scripts\python.exe -m src.ld.generate --checkpoint runs/ld_v1_base_60s/last.pt --device cuda --count 4 --prompts 4 --long 3 --long-seconds 180 --context-seconds 30
# Memorisation search over generated samples (announced short GPU check when wavs must be re-encoded).
.\.venv-ar\Scripts\python.exe -m src.ld.memorisation --samples runs/ld_v1_base/samples_030000 runs/ld_v1_base/long_030000 --device cuda
# Corpus-scale, foreground only, needs readiness. First time 20 files with seam checks:
.\.venv-ar\Scripts\python.exe -m src.ld.encode --out-dir data/sao_latents_v1 --device cuda --stop-after 20 --check-seams 3
# Rerun without --stop-after to resume and finish; manifest.json appears at the end.
.\.venv-ar\Scripts\python.exe -m src.ld.encode --out-dir data/sao_latents_v1 --device cuda
```

`src.ld.encode` re-encodes every corpus v2 song group (one recording each) from
its source file: the same trimmed and capped span, stereo at 44.1 kHz, corpus
v2's boost-only gain lowered where a stereo channel would pass -1 dBTP. It writes
float16 posterior means, the same splits as corpus v2, and per-channel
statistics over the training split. Corpus v2 is only read.

`bench.ld_vae_recon` writes `runs/ld_vae_recon/index.html`: each excerpt as the
source, the VAE reconstruction and the EnCodec reconstruction from the corpus
tokens, switchable at the same playback position. `--match "file name text"`
adds chosen songs. Its log-mel distances are a rough guide; listening decides.

## History

The original baseline is tagged `baseline/pre-ar-redesign-2026-11-04`.
See [the AR redesign plan](docs/ar-redesign/PLAN.md) for the design. The
`archive/dac-guided-experiments` tag preserves the DAC-4/DAC-8 pilots, prefix-2
probe, oracle slow-guide experiments and codec comparison. Older architecture
and diffusion notes are in [docs/legacy](docs/legacy/).

## License

This project's source code is licensed under the [Apache License 2.0](LICENSE).
Third-party training material and model weights are subject to their own terms.
