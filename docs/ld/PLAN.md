# Latent-diffusion side plan, and other options beyond data and model size

Prepared 2026-11-13. It records the options discussed on 2026-11-12/13 for when
more data and a larger AR model stop paying off, and the plan for the one chosen
to try first: a modern diffusion model on the Stable Audio Open VAE, kept as a
separate package (`src/ld`) in this repo.

**Implemented so far:** the frozen VAE wrapper (`src/ld/vae.py`), the codec
ceiling test (`bench/ld_vae_recon.py`), the resumable latent corpus encoder
(`src/ld/encode.py`; `data/sao_latents_v1` finished 2026-11-15: 8,632 groups,
431 h, corpus v2's splits 7,726/458/448, none skipped), and stage 2
(2026-11-15): `src/ld/data.py`, `model.py`, `flow.py`, `train.py`,
`generate.py`, `configs/ld_v1_small.json` and their CPU tests (`tests/ld`).

**Stage 2 results.** At the user's request the first run is a small test model:
23.1M parameters (width 384, 8 layers, 6 heads, FF 1,152), batch 32 of 640
latents, 4.65 updates/s and 5.7 GB peak on the RTX 5080 laptop GPU. GPU
memorisation check on one real validation window (2,000 updates, 50 Euler
steps): unconditional samples 0.13% and 8 s-prefix continuations 0.10%
relative error from the clip, prefix kept exactly. The first attempt had no
absolute position embedding and could not place the clip without a prefix
(error 1.7); a sinusoidal input position embedding fixed it. Not implemented
yet: ending conditioning, memorisation search over the training set, an
evaluation harness on decoded audio.

**Stage 3 results (2026-11-19).** `runs/ld_v1_base`: 95.2M parameters (width
640, 12 layers), 30,000 of 40,000 updates at 1.6 updates/s; validation flow
loss 1.032 and still falling slowly (1.042 at 20k; the 23M small run ended at
1.060). Listening (user, step 30k, three 180 s sliding-window pieces): no
audible seams; a fade happens once but the music recovers, unlike the AR
model; it holds the ambient drone but brings in no pads or other instruments;
one of three tried a chillstep-like song with incoherent drums. Memorisation
search (`src/ld/memorisation.py`, 10 s windows against every training window):
self-check 16/16, held-out validation baseline median 1.57, all 15 samples
1.53–1.75, nothing flagged, so no sign of copying. One validation song (an
Etherglow track) nearly duplicates a training recording (0.0001), a
cross-split duplicate. Not done yet: the remaining 10k updates, the stage 4
comparison with v3r on the same prompts, ending conditioning.

**Next: 60 s windows (decided 2026-11-19).** Hypothesis: pads and other
instruments never enter because a long piece only sees the last 10 s, and
entries in real songs are 30–60 s apart. `configs/ld_v1_base_60s.json`:
1,292 latents, warm start from step 30k (model and EMA weights, fresh optimizer,
peak LR 1e-4, 500 warmup, 16k updates), batch 16, prefixes up to 30 s, so long
pieces can carry 30 s of context. Time and style conditioning are deliberately
left out. Measured on the GPU: batch 16 with EMA allocates 14.1 GB and reserves 14.6 GB
of 15.9 GB, so it needs the GPU to itself (the user's call, 2026-11-19). A
first check of it spilled into shared memory while other memory was in use and
crawled at <0.01 updates/s, so the launcher caps PyTorch at 95% of GPU memory.
Speed on mains power is not measured yet (checks ran on battery, throttled).
Numbers marked *estimate* or *proposed*
are not measured. Corpus encoding and all training wait for the user's
readiness (see `AGENTS.md`).

## 1. Why look beyond data and model size

Where the AR model stands (details in `docs/ar-redesign/V4_PLAN.md`):

- v3r (52.5M, 341.7 training hours): full-validation CE 4.033, train/validation
  gap about 0.01. At this size the model is limited by capacity and updates, not
  by data.
- The 30 s warm start reached 3.964 on 20 s windows; the gain came from the
  extra updates, and evidence that the longer context is used is weak.
- The 126M model (V4 step 4) is untested, so the AR line is not at its ceiling
  yet.

Ceilings that neither more data nor a larger AR model removes:

- **Codec.** EnCodec-32k is mono, 2.2 kbps, four RVQ books. Nothing the AR model
  learns can sound better than its codec.
- **Compounding error.** Token-by-token sampling can slide into silence; three
  rounds of fade fixes (time conditioning, end cutoff, end weighting) reduced
  gradual level drops but not fades to silence.
- **Window length.** 20–30 s at 50 Hz is 1,000–1,500 positions; an 8-bar phrase
  at 70–90 BPM lasts 21–27 s.

## 2. Options considered

| Option | Ceiling it attacks | Cost | Status |
|---|---|---|---|
| Codec ceiling test | Shows whether EnCodec is the weakest link | No training | Done, section 3 |
| **Latent diffusion on the Stable Audio Open VAE** | Codec, compounding error, window length | New corpus encode, new package | Chosen as the side test; sections 4–7 |
| Fade guard at sampling: watch decoded level, rewind a few seconds and resample on collapse | Fades | Inference only | Not started |
| Look-ahead loudness conditioning: condition on the level of the next 5–10 s, hold it flat when generating | Fades. Unlike position, future level is not implied by the past, so the model has a reason to use it | One small A/B pair | Not started |
| Pretrain on general music, fine-tune on ambient (MTG-Jamendo, FMA, the EDM folder) | Data: about 10 times the hours, still own weights | *Estimate*: one pass over 3,000 h is about 34k updates at 52M | Not started |
| Varispeed augmentation, ±1–2 semitones, train-only cache | Data, cheaply | One cache | In V4 plan, not started |
| Rent a 24 GB GPU for the 126M run | The 3-hour session and 16 GB limits | Unpriced | Not started |
| Stereo as a second small model: side-channel tokens predicted from mono tokens | Mono output | New encode, small model | Superseded if the diffusion route works |
| Masked-token model on the same cache (MAGNeT/VampNet style) | Drift within a window; adds inpainting and looping | Reuses the corpus | Not started |
| MultiBand Diffusion decoder for the existing tokens | Codec artifacts only, stays mono | No training | Not tried |
| Use the AR model as a continuer: seed with 5 s, filter with the harness, crossfade windows | Unconditional weakness | Inference only | Not started |

Left out on purpose: training on MusicGen or Stable Audio output. That is
distillation and conflicts with "from scratch".

Not the old DiT. `src/dit.py` ran diffusion over a VAE of DAC token embeddings
and took an argmax back to codes: small latent errors flip tokens, and it
inherits the codec's ceiling. It stays untouched as legacy code.

## 3. Codec ceiling test (done)

`bench/ld_vae_recon.py`, run by the user on 2026-11-13 13:47
(`runs/ld_vae_recon`, corpus `d41d74aa…`, VAE weights sha256 `2131cdb5…`): ten
validation songs, one per source folder, 30 s from the middle of each. EnCodec
audio is decoded from the cached corpus tokens. 48 s on the GPU, 5.44 GB peak.

| Mean over 10 songs | VAE | EnCodec |
|---|---|---|
| Log-mel distance to the source, mono 32 kHz | 2.18 dB | 2.66 dB |
| Log-mel distance to the source, stereo 44.1 kHz | 2.00 dB | n/a (mono) |
| Side level relative to mid (source −5.50 dB) | −5.46 dB | n/a |

- The VAE is closer on every song, by 0.01 to 1.30 dB. The margin is modest; this
  metric averages over all bands and does not weigh what the ear notices.
- Stereo width is preserved to within 0.3 dB on every song.
- **Listening verdict: not recorded yet.** It is the gate for everything below.
  Compare the VAE with the stereo source, EnCodec with the mono source, and the
  two mono reconstructions with each other.
- Five of the ten stereo excerpts peak above full scale (up to 1.08), because
  the corpus gain was limited on the mono mix. The first run's files clipped
  those peaks in the source and VAE versions; the script now turns all five
  versions of a song down together instead. The numbers above are unaffected.
- Excerpt alignment was checked on a 44.1 kHz AAC and a 48 kHz Opus source: lag
  0.03 ms or less between the source and the EnCodec reconstruction.

## 4. Design (proposed)

### Representation

- Stable Audio Open 1.0's VAE through `diffusers.AutoencoderOobleck`: stereo
  44.1 kHz, hop 2,048, 64 channels, 21.53 latents per second. Frozen.
- Licence: Stability AI Community License (non-commercial use, and commercial
  use under a revenue limit; read the current text before sharing anything). A
  model trained on these latents needs the VAE to produce audio, so sharing it
  means pointing people to the gated VAE.
- `diffusers` 0.41.0 is pinned in `requirements/ld-vae.txt` and is imported only
  when a VAE is built. No trainer imports it.

### Corpus (`data/sao_latents_v1`, corpus-scale, needs readiness)

- **No new music is needed to start, but the corpus must be encoded again from
  the source files.** EnCodec tokens cannot be converted.
- Sources hold what the VAE can use: 6,677 records at 44.1 kHz and 1,174 at
  48 kHz, and 57 of 57 probed files are stereo. Bandwidth gain will be small
  (YouTube AAC is low-passed near 16 kHz, from memory); the gains are stereo and
  no RVQ artifacts.
- Reuse from `src.ar.encode`: the inventory, song-family splits, resume logic and
  per-recording atomic outputs. Reuse each finished recording's trim bounds and
  cap from corpus v2's records, so both corpora cover the same audio and the
  same splits, and validation songs stay held out for both models.
- Differences: keep both channels, resample to 44.1 kHz, and set the gain on the
  stereo signal (start from corpus v2's gain, lower it where a stereo channel
  would pass −1 dBTP; boost-only as before).
- Long recordings must be encoded in chunks with overlapping context, the
  overlap discarded. A test must show chunked and whole encoding agree.
- Store the posterior mean as float16 `[frames, 64]` (*proposed*; whether to
  keep the posterior scale as well is open). About 4 GB for 382 h.
- A manifest with its own fingerprint, the VAE weights hash and the encoder
  settings. `data/encodec_corpus_v2` is never written.
- Encode time, measured 2026-11-13 on the first 20 recordings (49 min of
  audio): 46 s, 64x realtime on an otherwise idle GPU (29x while the GPU was
  shared), so the full 382 h takes about 5–6 h. Batching chunks or smaller
  chunks did not help; fp16 was about 20% faster at 10x the error, not used. Deterministic mode (the EnCodec
  encoder's setting) ran at 5.7x; default float32 differs from it by under 0.2%
  of the latent std and is used instead. Chunked versus whole encoding on
  60 s pieces: at most 5e-4 of the latent std.

### Model and objective

- A diffusion transformer built from the AR model's blocks (pre-RMSNorm, RoPE,
  SwiGLU) with bidirectional attention. *Proposed* first size: width 512, 14
  layers, about 50M parameters, to match v3r.
- Input: linear 64 → width, plus a noise-level embedding. Output: linear
  width → 64, zero-initialised.
- Window: **640 latents = 29.7 s (decided 2026-11-13, to cut training
  cost)**, 64% of the AR model's 20 s sequence length. *Estimate*: at most
  v3r's cost per update (2 h per 20k updates, 5–6 GB).
- Flow matching with velocity prediction; noise levels drawn from a logit-normal
  distribution; Euler or Heun sampler, 50–100 steps (*proposed*).
- Latents scaled by statistics measured on the training split.
- EMA weights for sampling. Diffusion normally needs them; the "no EMA" rule
  stays for the AR model.

### Continuation and long-form

Continuations are what already sounds good, so they are designed in, not added
later.

- Train with a random clean prefix: each position has its own noise level, the
  prefix is given at noise level zero, and the loss covers only the noisy part.
  Prefix length drawn from zero to about half the window (*proposed*).
- Sampling keeps every supplied prefix latent exactly.
- Long-form: slide the window, carrying the last seconds over as the prefix.

### Endings and fades

- A window is generated jointly, so there is no token-by-token slide into
  silence. Windows that contain a track ending will still be generated at the
  rate training crops contain them.
- *Proposed*: condition on whether the window reaches the track end (and how far
  into the window), dropped at random in training so guidance can push away
  from endings. *Hypothesis*: unlike in the AR model, this signal is not
  redundant when the input is mostly noise, so the model should use it. The
  `ar_v4_diagnose` method (shuffle or zero the signal, measure the loss) checks
  that.

### Evaluation

- Validation CE does not exist here. Replace it with the flow-matching loss on
  fixed validation windows at fixed noise levels and fixed noise, reported per
  noise level. It compares diffusion runs with each other, not with the AR
  model.
- Across the two model families: listening on the same validation prompts, and
  the harness's quiet and fade statistics on decoded audio.
- Memorisation matters more than for the AR model at 342 training hours. The
  codebook-0 run check does not apply. *Proposed*: nearest training window by
  time-pooled latent, then a frame-level comparison of the best matches;
  flagged clips are listened to.
- Checkpoints: the AR format (plain dictionaries, `weights_only=True`, strict
  model, VAE and dataset checks).

### Package layout (*proposed*)

| File | Purpose | Status |
|---|---|---|
| `src/ld/vae.py` | Frozen VAE wrapper, stereo loader | Done |
| `src/ld/encode.py` | Resumable corpus encode | Done, CPU-tested |
| `src/ld/data.py` | Latent store, crops, scale statistics | To write |
| `src/ld/model.py` | Diffusion transformer | To write |
| `src/ld/flow.py` | Loss, noise schedule, sampler, prefix handling | To write |
| `src/ld/train.py`, `generate.py`, `evaluate.py` | Commands | To write |
| `tests/ld/` | CPU tests | VAE tests done |
| `bench/ld_vae_recon.py` | Codec ceiling test | Done |

`src/ar` and the legacy modules do not change.

## 5. Data

- 342 training hours is small for diffusion by published standards (Stable Audio
  Open used about 7,300 h, from memory) but workable for one genre. The risk is
  memorisation, not failure to train.
- More data helps both model families; both read `train_data`.
- For new collecting, stereo and bitrate now matter: prefer original uploads at
  the best available quality, and lossless where it exists.
- The EDM folder (about 80–100 new hours) stays out of the first test.
- A multi-session run cannot span a corpus update, as for the AR model: freeze
  the latent corpus before one starts.

## 6. Stages and gates

| Stage | What | Gate to pass |
|---|---|---|
| 0 | Codec ceiling test | **Listening:** the VAE clearly beats EnCodec on pads. If not, stop here. |
| 1 | `src/ld/encode.py`; chunked-encode test; time 20 files; then the full encode with the user's readiness | Chunked and whole encoding agree; manifest splits equal corpus v2's |
| 2 | Model, loss, sampler and CPU tests; one announced tiny GPU check that memorises a single clip, bounded like `bench.ar_v2_smoke` | Tests pass; the clip is reproduced; a supplied prefix is kept exactly |
| 3 | First session: about 50M, 29.7 s windows, one 3-hour resumable session | Validation loss still falling, no memorisation flags, samples are music |
| 4 | Compare with v3r / v3r_30s on the same validation prompts | Listening verdict decides: continue (more updates, larger model, ending control) or stop |

Stop conditions: the VAE does not sound better at stage 0; samples at stage 3
are copies of training audio; or stage 4 listening does not prefer it to v3r.

*Estimate* of effort before the first session: stages 1–2 are a few coding
sessions plus one corpus encode. GPU sessions compete with the AR plan's next
steps (the 126M model is about 11 h), so the order between them is the user's
call.

## 7. Unknowns

- Whether diffusion beats v3r at this data size at all.
- How many updates it needs; diffusion often needs more than AR at one size.
- Encode time and whether chunked encoding leaves audible seams.
- Whether the ending signal is used.
- GPU memory at 1,024 positions with bidirectional attention (expected near
  v3r's, not measured).

## 8. Rules to update when implementing

- `AGENTS.md` and `README.md` already describe `src/ld` as wrapper-only. Each
  later stage revises them in the same change that implements it.
- Add: EMA is allowed in `src/ld` only; the latent corpus is a separate
  directory and corpus v2 is never rewritten; the corpus encode is corpus-scale
  and foreground-only.
- Extend the lock file whenever a new dependency is added, with the same
  `--exclude-newer` convention.

## 9. Open questions

- The stage 0 listening verdict.
- Is the VAE's licence acceptable for what the user wants to do with a model?
- ~~Window length~~: 29.7 s (640 latents), decided 2026-11-13.
- Store the posterior mean only, or the scale too?
- Does the AR line (126M model) continue in parallel, and which gets the next
  GPU sessions?
