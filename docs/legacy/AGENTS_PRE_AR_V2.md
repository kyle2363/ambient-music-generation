# AGENTS.md

Mini audio-generation model: DAC tokenizer (frozen) + multiple training backends
(delay-pattern AR, coarse-to-fine AR, latent autoencoder, diffusion Transformer).
Single Python package, single consumer GPU (RTX 5080 / CUDA 12.6). All commands
below run from the repo root on Windows.

## Architecture (single mode)

- Codec is **DAC** 24 kHz mono, `LM_N_CODEBOOKS = 4` codebooks
  (`src/encode.py:21`). Frame rate 75 Hz, vocab 1024 (+1 → `CODEBOOK_SIZE=1024`
  is also the BOS/PAD id).
- LM uses **delay-pattern single-token** flat token stream (MusicGen-style):
  input `[B, T_flat]`, output `[B, T_flat, vocab_size]`, with per-slot
  `delay_emb` indicating which codebook slot each position belongs to.
  `src/delay_pattern.py` is on the training/generation path (`src/train.py`,
  `src/generate.py`).
- `ModelConfig` defaults (`src/model.py`): `d_model=768`, `n_heads=12`,
  `n_kv_heads=6` (GQA), `n_layers=10`, `d_ff=6144`, `dropout=0.05`,
  `max_seq_len=8192`, untied `lm_head`, RMSNorm, RoPE, SwiGLU.
- **Artist conditioning** (`num_artists`, `artist_emb`): learned embedding added
  to token + delay embeddings at all positions. 274 artists (273 from dreamscape
  `Artist - Title` filenames + 1 unknown). CFG dropout (10% → null/unknown)
  during training enables classifier-free guidance at inference.
- **BOS fix**: position 0 of the initial context (which becomes cb0's first
  decoded frame) is seeded with `CODEBOOK_SIZE // 2` instead of the out-of-range
  `CODEBOOK_SIZE` to avoid a silent clamp-to-1023.
- Four training modes (`src/train.py --mode`): `single` (delay-pattern AR),
  `two_stage` (legacy coarse→fine parallel-head AR),
  `ae` (latent autoencoder), `diffusion` (DiT in latent space).
- Two-stage mode uses `CoarseToFineAudioLM` (wrapping `_LegacyParallelAudioLM`),
  kept for backward compatibility with old checkpoints.

## Setup

1. Create `.venv` and install **torch + torchaudio first**, from the CUDA 12.6
   index (required for RTX 5080 / Blackwell). `requirements.txt` deliberately
   omits torch and assumes this was already run:
   `python -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu126`
2. Then: `.\.venv\Scripts\python.exe -m pip install -r requirements.txt`
3. GUI (optional): `pip install gradio`, then `python -m src.gui`.

## Commands

Always invoke via the project venv interpreter so imports resolve:
`.\.venv\Scripts\python.exe -m <module>`.

- Precompute code cache (needed before training/dataset tests):
  `python -m src.dataset --audio_dir instrumentals --cache_dir data/encoded_cache --max_seconds 600 --bandwidth 6.0 --device cuda`
- Build artist map (extracts Artist - Title from dreamscape filenames; needed for artist conditioning):
  `python -m src.dataset --build-artist-map --audio_dir train_data`
- Train (with artist conditioning — requires artist_map.json in cache_dir):
  `python -m src.train --batch_size 8 --grad_accum 4 --max_steps 50000 --lr 3e-4 --out_dir checkpoints [--resume path.pt] [--no-compile] [--melody_loss_weight 0.3] [--no-curriculum]`
- Train two-stage (coarse→fine):
  `python -m src.train --mode two_stage --coarse_codebooks 2 --fine_codebooks 4 --max_steps 50000`
- Train latent autoencoder:
  `python -m src.train --mode ae --ae_latent_dim 1024 --ae_downsample 2 --max_steps 50000`
- Train diffusion (DiT, requires frozen AE checkpoint):
  `python -m src.train --mode diffusion --ae_checkpoint checkpoints_ae/lm_best.pt --max_steps 20000`
- Generate from a checkpoint (with optional artist conditioning + CFG):
  `python -m src.generate --checkpoint checkpoints/lm_best.pt --out out.wav --seconds 10 --temperature 1.0 --top_p 0.9 --top_k 0 [--seed N] [--use_ema] [--device cuda] [--artist "Artist Name"] [--guidance_scale 3.0] [--eval]`
- Generate from diffusion checkpoint:
  `python -m src.generate --checkpoint checkpoints_dit/lm_best.pt --ae_checkpoint checkpoints_ae/lm_best.pt --n_steps 30 --out out.wav`
- Codec round-trip CLI:
  `python -m src.encode --in audio.mp3 --out recon.wav --device cuda`
- AE reconstruction comparison:
  `python -m src.reconstruct --checkpoint checkpoints_ae/lm_best.pt --in audio.mp3 --out_dir recon_out`
- GUI: `python -m src.gui`
- Precompute FAD reference stats (one-time, required before ``--eval``):
  `python -m src.eval --precompute-ref --audio_dir train_data --device cuda`
- Evaluate a single WAV against cached reference:
  `python -m src.eval --generated out.wav`
- Generate + auto-evaluate FAD:
  `python -m src.generate --checkpoint checkpoints/lm_best.pt --out out.wav --eval`

CLI defaults differ from `TrainConfig` dataclass defaults: CLI
`--batch_size 8 --grad_accum 4`; dataclass defaults `batch_size=16`,
`grad_accum=2`. Don't assume the docs' values.

## Training specifics (verified in `src/train.py`)

- bf16 autocast; `torch.compile(mode="default")` (use `--no-compile` to debug).
  "default" is intentional — "reduce-overhead" breaks on variable seq lengths.
- `DataLoader(num_workers=2, prefetch_factor=2)`. Train split `drop_last=True`.
- EMA on (`ema_decay=0.999`); `label_smooth=0.05`; `save_every=2000`;
  `eval_every=1000`; `val_size=336`; `eval_max_batches=50`; `max_steps=50000`; `warmup_steps=2000`;
  `eval_seconds=6.0`; cosine LR from `3e-4` to `0.1×` floor; grad clip `max_norm=1.0`.
- `codebook_weights` default: `(0.8, 0.9, 1.0, 1.1)` (4 values, one per codebook).
  **Note**: `train_step()` now actually applies these weights (Ph.1 fix). Previously the
  loss was a flat mean across all codebooks — weights were decorative.
- **Curriculum learning** (Ph.2, `--no-curriculum` to disable): codebook weights start
  heavily skewed toward cb0 (2.0, 0.5, 0.25, 0.125) for the first 30% of training,
  linearly transition to (0.8, 1.0, 1.0, 1.0) by 70%, and stay there. See
  `get_curriculum_weights()` in `src/train.py:188`.
- **Melody head** (Ph.3, `--melody_loss_weight 0.3`): `AudioLM.melody_head` is a
  separate `Linear(d_model, vocab_size)` that predicts cb0 tokens only. Its CE loss
  is added to the main weighted CE loss as an auxiliary signal, forcing the shared
  transformer body to learn melody-relevant features. The melody head is created only
  when `melody_loss_weight > 0` (`ModelConfig.use_melody_head`); at inference it's
  unused. Default weight 0.3. Old checkpoints load with `strict=False`.
- **Artist conditioning**: `artist_emb.weight` added to model; CFG dropout (10%
  → null) during training. Artist map (`artist_map.json`) in `CACHE_DIR`.
  `train_step()` accepts `artist_ids` tensor; dataset yields `(codes, artist_id)`.
  Old checkpoints loaded with `strict=False` (missing `artist_emb.weight` initted fresh).
- Checkpoint dict keys: `model`, `ema_model` (if EMA), `step`, `val_loss`,
  `config` (a `TrainConfig`). Resumed state dicts may carry the `_orig_mod.`
  prefix from `torch.compile`; resume code strips it.
- Two-stage mode: checkpoint has `coarse` + `fine` keys instead of `model`.
- Diffusion mode: checkpoint has `dit` + `ae_config` + `latent_scale` keys.
- AE mode: KL beta warms up linearly over `ae_kl_warmup_steps` (default 6000).
- Diffusion mode: auto-calibrates `latent_scale` from frozen AE at startup.

## Checkpoint / unpickling gotcha

`train.py` pickles `TrainConfig` as `__main__.TrainConfig`. Any code that
`torch.load`s a checkpoint (see `src/gui/inference.py` and
`tests/test_gui.py`) must, before loading, call
`torch.serialization.add_safe_globals(...)` and inject `TrainConfig` into the
`__main__` module via `setattr(sys.modules["__main__"], "TrainConfig", ...)`.
Reusing the GUI's `load_checkpoint` handles this; a new loader must replicate
it or checkpoints will fail to unpickle.

## Tests

- No pytest config file — uses defaults. Run with
  `.\.venv\Scripts\python.exe -m pytest tests/<file>.py -s` (the `-s` is what
  the in-file banners recommend, for download/shape prints).
- `tests/test_dataset.py`, `tests/test_train.py`, `tests/test_overfit.py`,
  `tests/test_model.py` need either real cached clips or `tests/`-friendly
  stubs; run `python -m src.dataset` first if `data/encoded_cache/` is empty.
- `tests/test_roundtrip.py` auto-skips its end-to-end case when no audio is
  found under `instrumentals/` (otherwise uses the first `.mp3/.flac/.wav/.ogg`
  there). Override with the `AUDIO_TEST_PATH` env var.
- `tests/test_model.py` asserts the param count is within [25M, 120M] — keep
  `ModelConfig` defaults in that range when editing.
- KV-cache (`use_cache=True`) generation is asserted bit-identical to
  re-feeding the full sequence at `temperature=0` (`test_generate.py`,
  `test_overfit.py`). Preserve that invariant.
- `tests/test_gui.py` uses a tiny model (`max_seq_len=512`); the GUI bounds
  check raises `ValueError` when `n_tokens` exceeds `model.config.max_seq_len`.
- `tests/test_dit.py`, `tests/test_scheduler.py`, `tests/test_latent_ae.py`
  cover the diffusion and AE backends.

## Layout

`src/` is the whole package (single package, no subpackages except
`src/gui/`). Entrypoints are runnable as modules (`-m src.encode`,
`-m src.dataset`, `-m src.train`, `-m src.generate`, `-m src.gui`,
`-m src.reconstruct`). `bench/` holds throwaway profiling scripts (not tests).
`instrumentals/` is the audio collection (gitignored, not committed).
`data/encoded_cache/` is the precomputed DAC-code cache (also gitignored).
`checkpoints/` holds `.pt` checkpoints and `samples/` eval wavs (gitignored).

Key source files:
- `src/encode.py` — DAC codec wrapper (load/encode/decode/save)
- `src/model.py` — AudioLM, FineAudioLM, CoarseToFineAudioLM
- `src/latent_ae.py` — LatentAE (continuous latent autoencoder)
- `src/dit.py` — DiT (Diffusion Transformer for latent space)
- `src/scheduler.py` — EDM noise schedule, DPM++ 2M sampler
- `src/dataset.py` — precompute cache + AudioCodeDataset + artist map extraction
- `src/train.py` — training loop (4 modes: single, two_stage, ae, diffusion)
- `src/generate.py` — AR sampling (with CFG) + diffusion sampling + DAC decode
- `src/eval.py` — FAD (Fréchet Audio Distance) evaluation via VGGish
- `src/reconstruct.py` — AE reconstruction comparison CLI
- `src/augment.py` — waveform augmentation (pitch shift, time stretch, EQ)
- `plot_training.py` — loss/LR plotting from CSV logs
- `plot_loss.py` — per-codebook loss plotting
- `gen_test.py` — interactive generation test script