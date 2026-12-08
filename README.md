# Ambient music generation from scratch

![Python 3.13](https://img.shields.io/badge/python-3.13-3776AB)
![PyTorch](https://img.shields.io/badge/PyTorch-2.13-EE4C2C)
![License: Apache 2.0](https://img.shields.io/badge/license-Apache%202.0-blue)

I built and trained two music generators from scratch on top of frozen
pretrained audio codecs. One is an autoregressive transformer that predicts
compressed audio tokens. The other is a rectified-flow transformer that
generates stereo audio in a continuous latent space. I took both from a
single-clip memorization test to GPU runs on Brown University's Oscar cluster.

Drones were the most convincing result. Given a drum or pad prompt, the models
sometimes picked up the sound but rarely developed it into much more. I stopped
when the gains I could hear from scaling no longer justified larger runs.

![Spectrogram of a one-minute stereo diffusion generation](docs/project-review/media/one-minute.png)

**Listen** · [One minute of stereo diffusion](docs/project-review/media/ld-oscar.mp3) ·
[30 seconds of autoregressive generation](docs/project-review/media/ar-oscar.mp3) ·
[Continuation of an eight-second prompt](docs/project-review/media/ld-continuation.mp3) ·
[Project report](docs/project-review/REPORT.md)

| | |
|---|---|
| **383M** parameters | Largest diffusion model, trained on an L40S |
| **506 hours** of encoded audio | 9,983 group IDs, split 90/5/5 over song families |
| **44.1 kHz stereo** | Latent diffusion output (the AR model is 32 kHz mono) |
| **A40 / L40S** | Training runs on Brown's Oscar HPC cluster |

## What I built

- **Delayed-parallel autoregressive transformer** over four EnCodec codebooks
  (2,048 entries each, 50 frames per second), with one embedding table and
  output head per codebook, RoPE, grouped-query attention and SwiGLU. Training,
  validation and sampling share a single forward pass, and tests check that
  cached and uncached decoding agree exactly.
- **Rectified-flow transformer** over the frozen Stable Audio Open VAE latents
  (64 channels, 21.5 frames per second), trained with a clean audio prefix so
  it can continue a prompt. Windows grew from 30 to 60 seconds through a
  weights-only warm start.
- **Resumable corpus encoders** for both representations. They write each
  recording atomically and check plan fingerprints and array hashes, so an
  interrupted multi-hour encode restarts where it stopped.
- **Leak-resistant data splits.** Exact duplicates, along with slowed, reverb,
  sped-up and loop uploads of the same song, are grouped into one family before
  splitting, so no variant of a training song lands in validation or test.
  Loudness is normalized with boost-only gain toward -16 LUFS.
- **Exactly resumable training.** Checkpoints are plain tensors loaded with
  `weights_only=True` and strict config, codec and data checks, and they
  include optimizer, RNG and sampling-counter state. Nonfinite losses or
  gradients stop the run before an optimizer update.
- **Evaluation tooling**: cross-entropy by track position, quiet-output audits,
  codec reconstruction benchmarks, and a memorization search that compares
  generated audio against the training corpus.

## Architecture

| Approach | Audio entering the model | What the generator learns |
|---|---|---|
| Autoregressive (`src/ar`) | Four discrete codes per 20 ms of 32 kHz mono audio | Predict each delayed codebook from the preceding sequence |
| Latent diffusion (`src/ld`) | 64 continuous values per 2,048 samples of 44.1 kHz stereo audio | Learn a flow from noise toward audio latents, optionally with a clean prefix |

```mermaid
flowchart LR
    A[Training audio] --> B[EnCodec encoder]
    B --> C[Four staggered token streams]
    C --> D[Train next-token predictor]
    D --> E[Sample tokens]
    E --> F[EnCodec decoder · mono]
    A --> G[Stereo VAE encoder]
    G --> H[Continuous latent windows]
    H --> I[Train rectified-flow transformer]
    I --> J[Integrate from noise]
    J --> K[VAE decoder · stereo]
```

Both codecs stay frozen. Everything between the encoder and the decoder was
written and trained in this repository.

## Results

**Training context mattered.** I evaluated two AR models on 30-second windows
and measured cross-entropy on seconds 25–30. The model trained on 20-second
crops scored 4.85. The model trained on 30-second crops scored 3.92, a 19%
reduction on the part of the window the first model never saw during training.

![Cross-entropy by five-second interval for the two AR checkpoints](docs/project-review/media/context.png)

| Experiment | Result |
|---|---|
| Final Oscar AR model, full validation (1,608 windows) | 4.039 cross-entropy, against 6.881 for a unigram baseline |
| Deep diffusion run (157.5M parameters, 20 layers) | 16,000 updates in 3 h 39 min on an A40 |
| Largest diffusion run (383M parameters) | 24,000 updates on an L40S, 0.9956 EMA validation flow loss |
| Codec reconstruction, 10 clips at 32 kHz mono | Mel-spectrum error 2.18 dB for the VAE vs 2.66 dB for EnCodec |
| Copy screening | 0 of 46 generated sample entries crossed the configured threshold |
| Archived training metrics | 213,194 training observations from 15 local metric logs and 2 Oscar logs |

![Training and validation curves for the Oscar AR and diffusion runs](docs/project-review/media/validation.png)

## What I learned

- **Lower loss did not mean better music.** Predicting later audio improved
  measurably, but turning a drum or pad idea into something that develops
  stayed unreliable. No loss curve here measures rhythm, arrangement or
  listener preference, and there was no controlled listening study.
- **Data shape matters as much as data size.** In the first corpus, 92
  hour-long loops and mixes made up 44% of training audio under
  duration-weighted sampling. Capping recording length brought that to about
  23%.
- **Splits leak through near-duplicates.** Slowed and sped-up uploads of
  training songs had landed in validation until I grouped titles into
  families. The copy check still found a near-zero validation-to-training
  distance, so near-duplicate audio remains a known limitation.
- **The copy screen is not proof of originality.** It only covers the indexed
  material, the candidate retrieval and the windows it examined.

The [project report](docs/project-review/REPORT.md) walks through the whole
arc, from the single-clip experiments to the final runs, and links the archived
metrics behind every number above.

## Quick start

The correctness tests run on the CPU and need no trained weights or audio data.
The pinned environment targets Windows with Python 3.13.

```powershell
uv venv .venv-ar --python 3.13
uv pip install --python .venv-ar/Scripts/python.exe -r requirements/ar-windows-py313.lock --index-strategy unsafe-best-match --link-mode copy
.\.venv-ar\Scripts\python.exe -m pytest tests/ar tests/ld -q
```

The tests cover delay-pattern masks, causal cached decoding, prompt handling,
duplicate-aware splitting, strict checkpoint loading, exact resumption and
output duration. Encoding, training and generation commands are in
[docs/TRAINING.md](docs/TRAINING.md).

## Repository layout

| Path | Contents |
|---|---|
| `src/ar/` | Autoregressive model, data pipeline, trainer, sampler, evaluator and GUI |
| `src/ld/` | VAE wrapper, latent encoder, rectified-flow trainer and sampler, memorization check |
| `bench/` | Smoke tests, overfit checks, listening harnesses and codec benchmarks |
| `configs/` | Training recipes for every run in the report |
| `tests/` | CPU test suites for both models |
| `docs/` | Project report, training reference, design plans |
| `src/*.py`, `docs/legacy/` | Archived first-generation experiments (DAC tokens, autoencoder, diffusion), kept only to load old weights |

## What is and isn't included

Trained checkpoints and training recordings are not distributed. The six MP3s
in `docs/project-review/media/` are generated outputs. The pretrained codecs
are downloaded separately under their own terms. The EnCodec-32k weights are
CC-BY-NC (non-commercial use only). The Stable Audio Open VAE is gated under
the Stability AI Community License.

## License

This project's source code is licensed under the [Apache License 2.0](LICENSE).
Third-party training material and model weights are subject to their own terms.
