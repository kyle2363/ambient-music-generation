# Latent Diffusion Music Generator — plan

Replaces the autoregressive AudioLM with a latent diffusion stack while
reusing the DAC codec, data pipeline, augmentation, checkpointing, and GUI.

## Architecture (locked decisions)

| Component | Spec | Params |
|---|---|---|
| **DAC codec** (frozen, reuse `src/encode.py`) | 24 kHz mono, n_q=6, 1024 vocab, 75 fps | 0 (frozen) |
| **Latent AE** (`src/latent_ae.py`) | 4× downsample → 188 latent frames; Embedding(1025) → 4× ResBlock → 512-dim latent; reverse decoder; 6 parallel CE heads + β=1e-4 KL | ~15-20M |
| **DiT** (`src/dit.py`) | latent_seq=188, in/out Linear(512↔768), d_model=768, n_heads=12, n_kv_heads=4 (GQA), n_layers=8, d_ff=3072, SwiGLU, RoPE, bidirectional, AdaLN-zero, EDM preconditioning | ~80-82M |
| **Scheduler** (`src/scheduler.py`) | Karras sigma schedule, LogNormal(-1.4, 1.0) train prior, DPM++ 2M Karras 30-step sampling | 0 |
| **Conditioning** (`src/conditioning.py`) | BPM (Fourier), key (24-class embed), section (8-class embed) → summed into timestep embed | ~1M |
| **Data cache** (extend `src/dataset.py`) | Reuse existing `cache.bin` (n_q=6) + add `cache.meta.json` for per-clip BPM/key/section | 0 |

## Deviations from original proposal

1. **4× downsample instead of 8×** (94→188 latent frames). At 94 frames over 10 s,
   one latent ≈ 0.1 s — below hi-hat spacing (128 BPM = 0.12 s). 4× gives
   16× attention reduction (188² vs 750²) while keeping per-beat resolution.
2. **EDM/Karras + DPM++ instead of 1000-step cosine**. Modern standard.
   1000 steps = ~30 s/sample on RTX 5080; 30 steps = ~1 s, same quality.
3. **Keep n_q=6 instead of bumping to 8**. Existing `cache.bin` was built at
   n_q=6; re-encoding the corpus for marginal 6→8 fidelity gain is premature.
   The fidelity ceiling is mono+24 kHz, not codebook count.

## Stage execution order

### Stage 1 — Latent AE (files: `src/latent_ae.py`, `tests/test_latent_ae.py`, modify `src/train.py`)
- Self-contained autoencoder: discrete codes in → discrete codes out.
- Reuses `RMSNorm` from `src/model.py`. Parallel CE head pattern mirrors `lm_heads`.
- Train standalone via `--mode ae`.
- **Gate**: val CE < 0.3 nats/codebook AND A/B listen test passes.
  If mushy → add through-DAC multi-STFT loss (fallback).

### Stage 2 — DiT unconditional (files: `src/dit.py`, `src/scheduler.py`, `tests/test_dit.py`)
- Reuses `RotaryEmbedding`, `CausalSelfAttention` (bidirectional), `FeedForward`,
  `TransformerBlock` from `src/model.py`. Adds AdaLN-zero modulation.
- Train via `--mode diffusion --ae_checkpoint <ae.pt>`.
- **Gate**: 30-step samples produce recognizable audio structure.
  Fail → raise β and retrain AE. Fail again → abort pivot, fall back to
  metadata-conditioned AR (smaller change).

### Stage 3 — Conditioning (files: `src/conditioning.py`, modify `src/dataset.py`)
- `librosa.beat.beat_track` for BPM, chroma-based key, RMS section detector.
- Cache metadata per-clip in `cache.meta.json`. Extend `__getitem__` to
  return `(tokens, mask, meta)`.
- **Gate**: BPM conditioning measurably affects output tempo.

### Stage 4 — GUI + integration (modify `src/gui/inference.py`, `src/generate.py`)
- `load_checkpoint` recognizes `{"dit", "ae"}` dict (unpickle gotcha already
  handled). Add BPM/key/section widgets.
- `sample_diffusion()`: DPM++ 2M Karras 30-step → AE.decode → DAC.decode.
- Old AR samplers stay for legacy checkpoint compat.

### Stage 5 — Docs sync
- Rewrite `architecture.md` and `AGENTS.md` to reflect diffusion stack
  (both already stale — said n_q=4, ~54M; actual was n_q=6, 59.8M).

## What's reused vs rewritten

| Layer | File | Status |
|---|---|---|
| DAC encode/decode | `src/encode.py` | Keep as-is |
| Data pipeline + cache | `src/dataset.py` | Extend, not rewrite |
| Audio augmentation | `src/augment.py` | Keep as-is |
| Transformer blocks (RMNorm, RoPE, GQA, SwiGLU) | `src/model.py` | Re-import in DiT |
| Loss functions | `src/model.py` | Keep + add new ones |
| Optimizer / LR / EMA / compile / checkpoint infra | `src/train.py` | Extend, not rewrite |
| Unpickle gotcha (TrainConfig in __main__) | `src/train.py` + `src/gui/inference.py` | Keep as-is |
| **AR AudioLM** | `src/model.py` | **Retired from train/gen path** (kept for reference) |
| **AR generate** | `src/generate.py` | **Replaced by diffusion sampler** |
| **AR tests** | `tests/test_generate.py` | **Retired** (KV-cache invariant) |
| **Model param range** | `tests/test_model.py` | Replace range [22M,80M] → [75M,95M] |
| Latent AE | `src/latent_ae.py` | **New** |
| DiT | `src/dit.py` | **New** |
| Scheduler / sampler | `src/scheduler.py` | **New** |
| Metadata conditioning | `src/conditioning.py` | **New** |

## Stage gates (sanity checks at each boundary)

| Gate | Pass condition | Fail action |
|---|---|---|
| AE recon val CE | < 0.3 nats / codebook | Add multi-STFT loss through DAC |
| AE A/B listen | Sounds nearly identical to original | Add multi-STFT loss through DAC |
| DiT unconditional samples | Recognizable audio, not noise | Raise β, retrain AE |
| DiT unconditional samples (v2) | Clear structure (> 2 s coherence) | Fall back to conditioning + AR |
| BPM conditioning | Temp 120 vs 140 samples differ in beat interval | Accept noisy conditioning |
| Unpickle checkpoint | GUI loads old and new checkpoints | Fix `__main__` injection |
