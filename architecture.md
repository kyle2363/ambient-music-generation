# Mini Audio Generation Model — Architecture

> Stage A (frozen DAC tokenizer) + Stage B (parallel-codebook-head Transformer LM).
> Sized for a single consumer GPU (RTX 5080 16 GB / CUDA 12.6).

---

## 1. Executive Summary

This is a faithful miniature reproduction of **Meta's MusicGen-style** unconditional music generation pipeline:

| Stage | Component | Trainable? | What it does |
|---|---|---|---|
| **A** | DAC 24 kHz mono codec | Frozen | Compresses PCM → discrete integer codes via Residual Vector Quantization (RVQ), n_q=6 |
| **B** | GPT‑style Transformer decoder | Trained | Predicts all `n_q` codebooks at each frame simultaneously via parallel LM heads |
| **C** | Latent Autoencoder (LatentAE) | Trained | Maps discrete codes through a continuous latent space with 2× temporal compression |
| **D** | Diffusion Transformer (DiT) | Trained | Denoises in the latent space via EDM-style diffusion (requires frozen Stage C) |
| — | DAC decoder | Frozen | Turns predicted codes back into a waveform |

Architecture: **~151M params** (12 layers, d_model=1024, 16 heads, GQA 8 kv-heads, SwiGLU, RMSNorm, untied lm_head), bf16 + `torch.compile`.

Improvement over MusicGen's original design: we use **parallel codebook heads** (instead of delay-pattern flattening), keeping sequence length equal to frame count. We also use **DAC** (MIT-licensed, higher fidelity) instead of EnCodec.

Four training modes are supported:
- **`single`** — Standard AR with parallel codebook heads (Stage B only)
- **`two_stage`** — Coarse→fine AR: Stage 1 predicts coarse codebooks, Stage 2 predicts fine codebooks conditioned on coarse hidden states
- **`ae`** — Latent autoencoder training (Stage C)
- **`diffusion`** — DiT training in latent space (Stage D, requires frozen Stage C)

---

## 2. The Big Picture

Audio generation models do **not** generate waveforms directly. A waveform at 24 kHz for 10 seconds is 240,000 numbers — far too long to autoregress over. The pipeline is split into two stages:

```
            STAGE A (frozen)              STAGE B (trained)
  audio ──────────────────► discrete ─────────────────────► audio
        neural audio codec      tokens      Transformer LM      codec
        (DAC)                (integers)    (next-token)        decoder
```

1. **Stage A — Tokenizer (frozen).** A neural codec compresses raw PCM into a short sequence of *discrete integer codes* via RVQ. This is the "audio alphabet" the LM will learn.
2. **Stage B — Language model (what we train).** A Transformer decoder predicts all `n_q` codebooks at each frame simultaneously using separate LM heads.
3. **Decode.** Frozen DAC decoder turns predicted codes back into audio.

Alternative backends (selected via `--mode`):

```
  two_stage:  coarse AudioLM → fine AudioLM (conditioned on coarse hidden states)
  ae:         discrete codes → LatentAE encoder → continuous latent → LatentAE decoder → logits
  diffusion:  discrete codes → frozen AE encoder → latent → DiT denoising → AE decoder → logits
```

---

## 3. Pipeline & Data-flow Diagram

```
                                                    STAGE A (frozen)
┌──────────┐   load_audio()    ┌─────────────┐   encode()      ┌─────────────────────┐
│  .wav    │ ────────────────► │ waveform     │ ──────────────► │ codes               │
│  .mp3    │  24 kHz mono      │ [1, T] f32   │   DAC enc       │ [1, n_q, T_frames]  │
│  .flac   │   T = 240k        │              │   n_q=6         │ dtype=long          │
└──────────┘                    └─────────────┘                  └──────────┬──────────┘
                                                                           │
                                                                           ▼
                                                              ┌─────────────────────┐
                                                              │ reshape [T, n_q]    │
                                                              │ (transposed + squeezed)
                                                              └──────────┬──────────┘
                                                                         │
                                                                         ▼        STAGE B (trained)
                                                              ┌──────────────────────────────────────┐
                                                              │ Transformer LM                        │
│ AudioLM (12 layers)                   │
│ d_model=1024, 16 heads, GQA 8 kv-heads│
                                                              │ Input:  [B, T, n_q]                   │
                                                              │ Output: [B, T, n_q, vocab_size]       │
                                                              └──────────────┬───────────────────────┘
                                                                             │
                                                                             ▼
                                                              ┌─────────────────────┐
                                                              │ argmax / sample     │
                                                              │ → codes [n_q, T]    │
                                                              └──────────┬──────────┘
                                                                         │
                                                                         ▼
                                                              ┌─────────────────────┐
                                                              │ decode_audio()      │
                                                              │ DAC decoder         │
                                                              │ → waveform [1, T]   │
                                                              └─────────────────────┘
```

### Tensor shapes (10-second clip, n_q=6)

| Step | Shape | dtype | Notes |
|---|---|---|---|
| Raw waveform | `[1, 240000]` | float32 | 10 s × 24 kHz |
| DAC codes | `[1, 6, 750]` | long | `T_frames = ceil(10 * 75) = 750` |
| LM input | `[B, T, 6]` | long | Reshaped codes, no flattening |
| LM logits | `[B, 750, 6, 1025]` | bf16/float32 | Per-frame, per-codebook scores |
| Decoded waveform | `[1, 240000]` | float32 | DAC decoder output |

---

## 4. Stage A — DAC Tokenizer (Frozen)

**Implementation:** `src/encode.py`

### 4.1 Codec

| Setting | Value |
|---|---|
| Model | `dac.model.DAC` (24 kHz variant) |
| Sample rate | 24 000 Hz |
| Channels | Mono (mean-mix left/right) |
| Frame stride | 320 samples |
| **Frame rate** | **75 Hz** (24 000 ÷ 320) |
| Codebook entries | 1 024 per codebook (vocab id ∈ [0, 1023]) |
| **Quantizers (LM mode)** | **6** (`LM_N_CODEBOOKS = 6`) |
| BOS / PAD token id | 1024 (same as `CODEBOOK_SIZE`) |

### 4.2 Residual Vector Quantization (RVQ)

For each encoder frame, RVQ iteratively quantizes the residual:

```
code[0] = argmin_c ||z - C0[c]||          ← coarse (bulk of energy)
code[1] = argmin_c ||(z - C0[c0]) - C1[c]|| ← refine residual
... repeat for each codebook k = 0 .. n_q-1
```

- Codebook 0 carries the most perceptual energy (rough shape).
- Higher codebooks refine finer detail (timbre, transients).
- 6 codebooks gives ~5.25 kbps (vs 384 kbps raw PCM → ~73× compression).

### 4.3 Compression Ratio

| Metric | Value |
|---|---|
| Raw PCM (16-bit mono 24 kHz) | 384 kbps |
| LM code rate (n_q=6 @ 75 Hz) | ~5.25 kbps |
| **Compression ratio** | **~73× vs waveform** |
| Token reduction | 240 000 samples → 6 × 750 = 4 500 codes for the LM |

### 4.4 API Surface

| Function | Signature | Purpose |
|---|---|---|
| `load_audio` | `(path, sr=24000, mono=True) → (Tensor[1,T], int)` | Load any format, resample, normalize |
| `encode_audio` | `(wav, sr, device, n_quantizers=6) → Tensor[1, n_q, T_frames]` | DAC encode via `_get_model()` |
| `decode_audio` | `(codes, sr=24000, device) → Tensor[1, T]` | DAC decode via `model.quantizer.from_codes` |
| `save_audio` | `(wav, path, sr=24000)` | Write float32 PCM to `.wav` via `soundfile` |
| `_get_model` | `(device) → nn.Module` | Lazy-load + cache one DAC model per device |

### 4.5 License

DAC **code and pretrained weights are MIT licensed** — suitable for research, learning, and commercial use.

---

## 5. Stage B — Transformer Language Model

**Implementation:** `src/model.py`

### 5.1 ModelConfig

```python
@dataclass
class ModelConfig:
    vocab_size:   int = 1025    # 1024 codes + 1 BOS/PAD token
    n_codebooks:  int = 6       # LM_N_CODEBOOKS
    d_model:      int = 1024
    n_heads:      int = 16      # head_dim = 64
    n_kv_heads:   int = 8       # GQA — 2:1 KV-head:head ratio
    n_layers:     int = 12
    d_ff:         int = 4096    # SwiGLU hidden = int(2/3 × 4096) ≈ 2730
    dropout:      float = 0.05
    max_seq_len:  int = 8192    # ~10 s (750 frames) + generous margin
    rope_theta:   float = 10000.0
    tie_weights:  bool = False  # lm_head NOT tied to token embedding
```

### 5.2 Parameter Count

| Component | Shape | Params (approx) |
|---|---|---|
| Token embedding | `[1025, 1024]` × n_q=6 | 6 297 600 |
| Q projection (×12 layers) | `[1024, 1024]` × 12 | 12 582 912 |
| KV projection (×12 layers) | `[1024, 2×8×64]=[1024,1024]` × 12 | 12 582 912 |
| Output projection (×12) | `[1024, 1024]` × 12 | 12 582 912 |
| SwiGLU w1 (×12 layers) | `[1024, 2730]` × 12 | 33 546 240 |
| SwiGLU w3 (×12 layers) | `[1024, 2730]` × 12 | 33 546 240 |
| SwiGLU w2 (×12 layers) | `[2730, 1024]` × 12 | 33 546 240 |
| RMSNorm (×25 = 24 block + 1 final) | `[1024]` × 25 | 25 600 |
| lm_head × n_q (untied) | `[1024, 1025]` × 6 | 6 297 600 |
| Dropout | — | 0 |
| **Total** | | **~151M** |

### 5.3 Component Breakdown

#### Token Embedding
- `nn.Embedding(vocab_size=1025, d_model=768)` — one embedding **per codebook** (6 total).
- Input tokens `[B, T, n_q]` → look up each codebook's embedding → summed `/sqrt(n_q)` → `[B, T, d_model]`.
- Token ids: 0–1023 = DAC codes; **1024 = BOS and PAD** (shared special token).

#### Rotary Positional Embedding (RoPE)
- `RotaryEmbedding(dim=head_dim=64, theta=10000.0, max_seq_len=8192)`.
- Precomputes `cos_cached`, `sin_cached` buffers of shape `[8192, 32]`.
- Applied to **query and key only** in `CausalSelfAttention`, GPT-NeoX-style interleaved half-rotation.
- RoPE enables clip-length changes without retraining positional embeddings.

#### CausalSelfAttention (GQA)
- **Separate Q and KV** projections:
  - `q_proj`: `nn.Linear(d_model, d_model, bias=False)` — 12 query heads.
  - `kv_proj`: `nn.Linear(d_model, 2 * n_kv_heads * head_dim, bias=False)` — 4 key/value heads (n_kv_heads=4), each head_dim=64.
- Reshapes q `[B, T, d]` → `[B, n_heads, T, head_dim]`, k/v → `[B, n_kv_heads, T, head_dim]`.
- Applies RoPE to q and k.
- **KV head expansion**: `k.repeat_interleave(n_rep=3, dim=1)` to match 12 query heads.
- Attention via **`F.scaled_dot_product_attention`** (Flash Attention path):
  - Full forward: `is_causal=True`.
  - KV-cache path: concatenates past `(k, v)` with current, `is_causal=False`.
- Separate `attn_drop` and `resid_drop` `nn.Dropout` layers.

#### FeedForward (SwiGLU)
- SwiGLU gated MLP: `Linear(d_model, hidden) × 2 (w1, w3) → act(w1(x)) * w3(x) → Linear(hidden, d_model) (w2)`.
- `hidden = int(2/3 * d_ff) = 2048`.
- Activation: `F.silu` (Sigmoid Linear Unit).

#### TransformerBlock
- **Pre-RMSNorm** residual: `x = x + attn(rmsnorm1(x))` → `x = x + ff(rmsnorm2(x))`.
- RMSNorm: `x * rms(x).rsqrt() * weight`, no bias or mean-centering.

#### Parallel Codebook Heads (`_ar_heads`)
- One `nn.Linear(d_model, vocab_size, bias=False)` per codebook (6 heads).
- Each head predicts the distribution for its codebook.
- **Autoregressive conditioning within a frame**: codebook-k is conditioned on codes 0..k-1 via `code_cond_emb`, an embedding lookup that is added to the transformer output before applying the k-th head.
- Output: `torch.stack(logits_list, dim=2)` → `[B, T, n_q, vocab]`.

### 5.4 Forward Pass

```python
def forward(tokens, cond_codes=None, past_kvs=None):
    # tokens: [B, T, n_q] long
    # cond_codes: optional conditioning codes (for CausalLM-style use)
    # past_kvs: optional list of per-block (k, v) for KV-cache

    x = self.token_emb(tokens)                         # [B, T, n_q, d_model]
    x = x.sum(dim=-2) / math.sqrt(self.n_codebooks)   # [B, T, d_model]

    if past_kvs is None:
        # Full forward (training)
        cos, sin = rope(T)
        x = drop(x)
        for block in blocks:
            x, _ = block(x, cos, sin, past_kv=None)
        x = ln_f(x)
        logits = self._ar_heads(x, cond_codes)          # [B, T, n_q, vocab]
        return logits

    else:
        # KV-cache path (generation)
        past_len = 0 if past_kvs[0] is None else past_kvs[0][0].size(2)
        T_new = tokens.size(1)
        cos, sin = rope(past_len + T_new)[past_len:]
        x = drop(x)
        present_kvs = []
        for i, block in enumerate(blocks):
            pk = past_kvs[i] if i < len(past_kvs) else None
            x, kv = block(x, cos, sin, past_kv=pk)
            present_kvs.append(kv)
        x = ln_f(x)
        logits = self._ar_heads(x, cond_codes)
        return logits, present_kvs
```

### 5.5 Loss Function

```python
def lm_loss(logits, targets, ignore_index=-100, label_smooth=0.05):
    # CE with label_smoothing baked in
    return F.cross_entropy(
        logits.transpose(1, 2),   # [B, V, T] for CE
        targets,
        ignore_index=ignore_index,
        label_smoothing=label_smooth
    )
```

Loss is computed **per codebook** and weighted by `codebook_weights = (1.0, 1.0, 1.0, 1.0, 1.0, 1.0)` — configurable per-codebook weighting.

### 5.6 FineAudioLM (Two-Stage Fine Model)

**Implementation:** `src/model.py:FineAudioLM`

Predicts remaining (fine) codebooks conditioned on coarse hidden states via prefix-prompt conditioning. The coarse body's hidden state is projected and prepended along the time axis; self-attention operates over `[prefix; fine_tokens]`.

| Component | Detail |
|---|---|
| Base | Same Transformer architecture as AudioLM |
| Conditioning | Coarse hidden state projected via `prefix_proj` (linear) and prepended as KV-cache prefix |
| `prime_prefix(coarse_hidden)` | Pre-computes and returns KV-cache for the coarse prefix |

### 5.7 CoarseToFineAudioLM (Two-Stage Wrapper)

**Implementation:** `src/model.py:CoarseToFineAudioLM`

Two-stage model wrapper. Stage 1 (`.coarse`) is an `AudioLM` predicting coarse codebooks (e.g., cb0–cb1). Stage 2 (`.fine`) is a `FineAudioLM` predicting fine codebooks (e.g., cb2–cb5) conditioned on coarse hidden states.

| Config | Default | Notes |
|---|---|---|
| `coarse_codebooks` | 2 | Number of codebooks predicted by stage 1 |
| `fine_codebooks` | 4 | Number of codebooks predicted by stage 2 (total n_q) |

Training forward returns `[B, T, n_codebooks, vocab]` — same shape as single-stage.

### 5.8 Latent Autoencoder (LatentAE)

**Implementation:** `src/latent_ae.py`

A continuous latent autoencoder that maps discrete DAC token sequences through a latent space with temporal compression. Used as a standalone training target (`--mode ae`) or as a frozen encoder/decoder for diffusion training (`--mode diffusion`).

#### LatentAEConfig

```python
@dataclass
class LatentAEConfig:
    vocab_size:    int   = 1025   # 1024 codes + 1 BOS/PAD
    n_codebooks:   int   = 6
    d_model:       int   = 1280   # hidden dim for ResBlocks
    latent_dim:    int   = 1024   # latent channel dim
    downsample:    int   = 2      # temporal compression factor
    kl_beta:       float = 1e-4
    n_blocks:      int   = 2      # ResBlocks per encoder/decoder side
```

#### Architecture

```
Input:  codes [B, T, 6]  →  embedding lookup + sum  →  [B, T, d_model]
  ↓
Encoder: Conv1d(d_model → latent_dim*2, kernel=1)
  ↓
DownsampleBlock × N:  strided Conv1d (temporal T → T/downsample)
  ↓
Reparameterize:  mu, logvar → z [B, T/downsample, latent_dim]
  ↓
UpsampleBlock × N:  ConvTranspose1d (temporal T/downsample → T)
  ↓
Decoder: Conv1d(latent_dim → d_model), ResBlocks, parallel codebook heads
  ↓
Output:  logits [B, T, 6, vocab_size]
```

#### Key Components

- **ConvRMSNorm** — RMSNorm for 1-D convolutions over the channel axis
- **ResBlock1D** — Pre-norm 1-D convolution residual block (Conv1d kernel=3, SiLU activation)
- **DownsampleBlock / UpsampleBlock** — 2× temporal scale change using strided Conv1d / ConvTranspose1d

#### Loss Function

```python
def ae_loss(logits, targets, mu, logvar, kl_beta, codebook_weights):
    # Per-codebook CE + KL divergence
    ce = sum(w * cross_entropy(logits[:,:,c,:], targets[:,:,c]) for c, w in enumerate(codebook_weights))
    kl = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp()).sum(dim=-1).mean()
    return ce + kl_beta * kl
```

KL beta warms up linearly over `ae_kl_warmup_steps` (default 6000) during training.

### 5.9 Diffusion Transformer (DiT)

**Implementation:** `src/dit.py`

A bidirectional (non-causal) GQA Transformer with AdaLN-zero modulation (DiT-2 style), trained as an epsilon-prediction denoiser in the latent space of a frozen LatentAE.

#### DiTConfig

```python
@dataclass
class DiTConfig:
    latent_dim:    int   = 512
    d_model:       int   = 768
    n_heads:       int   = 12
    n_kv_heads:    int   = 4
    n_layers:      int   = 8
    d_ff:          int   = 3072
    dropout:       float = 0.05
    max_seq_len:   int   = 8192
    rope_theta:    float = 10000.0
    sigma_min:     float = 0.002
    sigma_max:     float = 80.0
    sigma_loc:     float = -1.4
    sigma_scale:   float = 1.0
```

#### Architecture

```
Input:  noisy latent x [B, T, latent_dim]  +  sigma (noise level)
  ↓
TimestepEmbedding:  log(sigma)/4 → sinusoidal → 2-layer MLP → conditioning c
  ↓
Input projection:  Linear(latent_dim → d_model)
  ↓
DiTBlock × N:  AdaLN-zero modulation
  - SelfAttention (bidirectional, GQA, RoPE)
  - FeedForward (SwiGLU)
  - Each block produces 6 modulation values from c: scale1, shift1, gate1, scale2, shift2, gate2
  - Gate weights are zero-initialized (block starts as identity)
  ↓
Output projection:  Linear(d_model → latent_dim)
  ↓
Output:  predicted noise ε [B, T, latent_dim]
```

#### Key Components

- **TimestepEmbedding** — Sinusoidal embedding of `log(sigma)/4` followed by a 2-layer MLP (SiLU). EDM-style timestep conditioning.
- **SelfAttention** — Bidirectional GQA self-attention with RoPE (no KV-cache, `is_causal=False`). Reuses `RotaryEmbedding` from `model.py`.
- **DiTBlock** — Transformer block with AdaLN-zero modulation. Each block receives conditioning `c` from the timestep MLP.

### 5.10 Diffusion Scheduler

**Implementation:** `src/scheduler.py`

Implements the full EDM noise schedule, training loss, and sampling pipeline.

#### Training

| Function | Purpose |
|---|---|
| `karras_sigmas(n, sigma_min, sigma_max, rho)` | Karras noise schedule producing descending sigmas with zero sentinel |
| `lognormal_sigma(batch_size, loc, scale)` | Samples noise levels from LogNormal distribution (EDM-style training prior) |
| `edm_precondition(sigma, sigma_data)` | Returns preconditioning coefficients `(c_in, c_out, c_skip)` |
| `diffusion_loss(dit, x, sigma, ...)` | Full training loss with EDM preconditioning + Min-SNR-5 weighting |

#### Sampling

| Function | Purpose |
|---|---|
| `dpmpp_2m_karras(model, shape, sigmas, ...)` | DPM++ 2M Karras sampler — 2nd-order corrected, iterates high→low sigma |

The sampler produces a latent that is then decoded through the frozen AE's decoder to get logits, which are argmax'd to get codes for DAC decoding.

---

## 6. Data Pipeline

**Implementation:** `src/dataset.py`

### 6.1 Source Audio

| Property | Value |
|---|---|
| Directory | `instrumentals/` |
| Formats | `.mp3` (primary), `.wav`, `.flac`, `.ogg` |

### 6.2 Precompute Cache (`precompute_cache()`)

For each track:

1. Load and resample to 24 kHz mono.
2. Generate evenly-spaced 10-second clips (capped by `MAX_CLIPS=128`).
3. Encode with **DAC `n_quantizers=6`**: `encode_audio(clip, sr, n_quantizers=6)`.
4. Transpose → `[T_frames, n_q]` int64; save as `.npy` (or `.pt`).
5. If augmentation is enabled, generate augmented copies (pitch shift + time stretch + EQ) using `src/augment.py`.

| Result | Value |
|---|---|
| Cache directory | `data/encoded_cache/` |
| Per-file shape | `[T, 6]` int64 |

Edge cases:
- Tracks that don't fill one full clip: padded with zeros.
- Tracks < 5 s: skipped entirely.

### 6.3 AudioCodeDataset

At construction time:

1. Reads all cached clip files from `CACHE_DIR`.
2. Splits: last `val_size` files → validation; remainder → training.
3. Stores raw code arrays `[T, n_q]` in memory (no flattening, no delay-pattern applied).

| Property | Value |
|---|---|
| Train/val split | Song-aware holdout (`val_size` clips from held-out songs), deterministic by seed |
| Per-clip shape | `[T=750, n_q=6]` int64 |

### 6.4 Collate Function

```python
def collate_fn(batch, pad_token=1024):
    # Pads [T_i, n_q] → [T_max, n_q] with CODEBOOK_SIZE (1024)
    # Returns (tokens [B, T_max, n_q], mask [B, T_max] bool)
```

- `mask[i, j] = True` at real frame positions, `False` at padding positions.
- Training loss ignores padded positions via `ignore_index=pad_token`.

---

## 7. Training Loop

**Implementation:** `src/train.py`

### 7.1 TrainConfig

```python
@dataclass
class TrainConfig:
    batch_size:      int   = 16       # ⚠ CLI default: 8
    grad_accum:      int   = 2        # ⚠ CLI default: 4
    lr:              float = 3e-4
    weight_decay:    float = 0.1
    warmup_steps:    int   = 2000
    max_steps:       int   = 50000
    eval_every:      int   = 1000
    save_every:      int   = 2000
    out_dir:         str   = "checkpoints"
    bf16:            bool  = True
    label_smooth:    float = 0.05
    seed:            int   = 42
    val_size:        int   = 336
    patience:        int   = 15
    ema_decay:       float = 0.999
    use_ema:         bool  = True
    eval_generate:   bool  = True
    eval_seconds:    float = 3.0
    log_csv:         str   = "checkpoints/training_log.csv"
    resume:          str   = None
    num_workers:     int   = 2
    prefetch_factor: int   = 2
    no_compile:      bool  = False
    codebook_weights: tuple = (1.0, 1.0, 1.0, 1.0, 1.0, 1.0)
    lr_floor:        float = 0.01     # fraction of peak LR
    mode:            str   = "single"  # single | two_stage | ae | diffusion
    # Two-stage mode
    coarse_codebooks:  int = 2
    fine_codebooks:    int = 4
    # AE mode
    ae_latent_dim:     int   = 1024
    ae_kl_beta:        float = 5e-4
    ae_kl_warmup_steps: int  = 6000
    ae_downsample:     int   = 2
    ae_d_model:        int   = 1280
    ae_n_blocks:       int   = 2
    ae_codebook_weights: tuple = (1.0, 1.0, 1.0, 1.0, 1.0, 1.0)
    # Diffusion mode
    ae_checkpoint:     str   = None    # frozen AE .pt path
    latent_scale:      float = 0.0     # 0 = auto-calibrate at startup
    diff_lr:           float = 1e-4
    diff_sigma_min:    float = 0.002
    diff_sigma_max:    float = 10.0
    diff_sigma_loc:    float = -1.4
    diff_sigma_scale:  float = 1.0
    n_sample_steps:    int   = 30
```

### 7.2 Optimizer & Schedule

| Setting | Value |
|---|---|
| Optimizer | **AdamW**, betas = `(0.9, 0.95)` |
| Weight decay | 0.1 |
| Peak learning rate | 3e-4 |
| Warmup | Linear 0 → lr over 2 000 steps |
| Decay schedule | **Cosine** from lr → `lr * lr_floor` over remaining steps |
| Floor | `lr * 0.1` after `max_steps` (configurable via `lr_floor`) |
| Gradient clipping | `max_norm = 1.0` |

### 7.3 Training Step

```python
def train_step(model, tokens, mask, pad_token, label_smooth):
    # tokens: [B, T, n_q=6]
    logits = model(tokens)[:, :-1, :, :]       # shift left for next-frame
    targets = tokens[:, 1:, :]                   # target next frame
    targets = targets.masked_fill(~mask[:, 1:, None], pad_token)
    # Per-codebook weighted CE loss
    loss = 0.0
    for c in range(n_q):
        loss += codebook_weights[c] * F.cross_entropy(
            logits[:, :, c, :].transpose(1, 2), targets[:, :, c],
            ignore_index=pad_token, label_smoothing=label_smooth
        )
    return loss / sum(codebook_weights)
```

### 7.4 Main Loop Summary

```
1. Seed RNG (42).
2. Build model based on config.mode:
   - "single"     → AudioLM(ModelConfig())
   - "two_stage"  → CoarseToFineAudioLM(coarse_codebooks, fine_codebooks)
   - "ae"         → LatentAE(LatentAEConfig())
   - "diffusion"  → DiT(DiTConfig()) + frozen LatentAE (from ae_checkpoint)
   Send to GPU.
3. [Resume] Load checkpoint, handle _orig_mod prefix, restore EMA + optimizer.
4. torch.compile(raw_model, mode="default").
5. Dataset → train/val split → DataLoader(num_workers=2, prefetch_factor=2, drop_last=True).
6. AdamW(..., betas=(0.9, 0.95), weight_decay=0.1)
7. EMA model: clone of raw_model, updated via ema_p *= 0.999; ema_p += model_p * (1 - 0.999)

8. For each step:
   a. Loop over grad_accum micro-batches:
      - with torch.autocast("cuda", dtype=bfloat16): loss = train_step(...)
      - (loss / grad_accum).backward()
   b. clip_grad_norm_(max_norm=1.0)
   c. Update LR via cosine schedule
   d. optimizer.step(); optimizer.zero_grad(set_to_none=True)
   e. EMA update

9. Every eval_every steps: val loss + sample generation.
10. Every save_every steps: save checkpoint.
```

### 7.5 Checkpoint Format

**Single mode (`--mode single`):**
```python
{
    "model":     raw_model_state_dict,    # possibly _orig_mod. prefix
    "step":      int,
    "val_loss":  float,
    "config":    TrainConfig instance,
    "ema_model": ema_state_dict,          # present if use_ema=True
}
```

**Two-stage mode (`--mode two_stage`):**
```python
{
    "coarse":    coarse_model_state_dict,
    "fine":      fine_model_state_dict,
    "step":      int,
    "val_loss":  float,
    "config":    TrainConfig instance,
    "ema_model": {"coarse": ..., "fine": ...},  # present if use_ema=True
}
```

**AE mode (`--mode ae`):**
```python
{
    "model":     ae_state_dict,
    "step":      int,
    "val_loss":  float,
    "config":    TrainConfig instance,
    "ema_model": ema_state_dict,          # present if use_ema=True
}
```

**Diffusion mode (`--mode diffusion`):**
```python
{
    "dit":           dit_state_dict,
    "ae_config":     {"latent_dim": int, "d_model": int, ...},
    "latent_scale":  float,
    "step":          int,
    "val_loss":      float,
    "config":        TrainConfig instance,
    "ema_model":     ema_state_dict,      # present if use_ema=True
}
```

---

## 8. Sampling / Generation

**Implementation:** `src/generate.py`

### 8.1 Sampling Modes

| Mode | How | When |
|---|---|---|
| **KV-cache** (default) | Feed one frame per step, cache past K/V. | Fast for long generations. |
| **Re-feed** | Re-feed the full growing sequence each step. | Testing / debugging only. |

Cache and non-cache produce **exact identical outputs** at temperature=0.

### 8.2 Decoding Parameters

```python
sample(model, n_frames, n_q=6,
       temperature=1.0,   # 0.0 = greedy argmax
       top_k=0,           # 0 = disabled
       top_p=0.9,         # nucleus sampling
       rep_penalty=1.0,   # 1.0 = disabled; >1 penalizes repeated tokens
       device=auto,
       use_cache=True) → Tensor[n_frames, n_q]
```

### 8.3 End-to-End Generation Pipeline

```python
def generate_audio(model, seconds=10.0, n_q=6,
                   temperature=1.0, top_k=0, top_p=0.9,
                   device=auto, use_cache=True) → Tensor[1, T]:

    n_frames = int(seconds * 75)              # 10 s → 750
    codes    = sample(model, n_frames, ...)   # [n_frames, n_q]
    wav      = decode_audio(codes.permute(1,0).unsqueeze(0))  # [1, n_q, T] → [1, 240000]

    return wav
```

### 8.4 Diffusion Generation Pipeline

```python
def sample_diffusion(dit, ae, latent_scale, seconds, n_steps=30,
                     sigma_max=10.0, sigma_min=0.002, device=auto) → Tensor[1, T_latent, latent_dim]:
    # Sample latent from pure noise via DPM++ 2M Karras
    z = dpmpp_2m_karras(dit, shape, sigmas, ...)
    return z * latent_scale  # scale to match AE training distribution

def decode_from_z(z, ae, seconds, device) → Tensor[1, T]:
    logits = ae.decode(z)              # [B, T, n_q, vocab]
    codes  = logits.argmax(dim=-1)     # [B, T, n_q]
    wav    = decode_audio(codes.permute(1,0).unsqueeze(0))
    return wav
```

Diffusion generation auto-detects sibling `ae_best.pt` / `ae_last.pt` files or accepts an explicit `--ae_checkpoint` path.

### 8.5 Context Limits

At `max_seq_len = 8192` and `n_q = 6`:
- Maximum frames: `8192`
- Maximum duration: `8192 ÷ 75 ≈ 109 seconds`

The GUI enforces a reasonable bound (typically 30 s) and raises `ValueError` on overlong requests exceeding `model.config.max_seq_len`.

---

## 9. GUI Surface

**Implementation:** `src/gui/` (Gradio 6.x)

### 9.1 Layout

| Panel | Controls |
|---|---|
| Checkpoint selector | Dropdown (refreshable from `checkpoints/` dir) + custom path textbox |
| AR Sampling settings | Seconds (1–30), Temperature (0–2), Top-p (0–1), Top-k (0–1024), Repetition penalty (1–2), Seed |
| Diffusion settings | n_steps, latent_scale (auto-hidden/shown based on checkpoint type) |
| AE checkpoint | Separate directory + dropdown + refresh button (for DiT checkpoints) |
| Device | Radio: auto / cuda / cpu |
| Output | `gr.Audio` player + Save path + Save button |

### 9.2 Inference Engine (`src/gui/inference.py`)

- **Checkpoint auto-detection:** `detect_checkpoint_type()` inspects checkpoint keys:
  - `"dit"` key → Diffusion mode; shows diffusion controls, hides AR controls
  - `"coarse"` key → Two-stage AR mode
  - `"model"` key → Single-stage AR mode
- **Checkpoint loading:** unpickle bootstrap (`add_safe_globals` for `TrainConfig`), builds appropriate model.
- **EMA toggle:** loads `ema_model` when `use_ema=True`; else loads raw model. Strips `_orig_mod.` prefix.
- **Model cache:** Models are cached by file path to avoid repeated disk reads. Separate `_ae_cache` for LatentAE models.
- **Bounds check:** `n_tokens > model.config.max_seq_len` raises `ValueError`.

---

## 10. Benchmarks

**Implementation:** `bench/`

| Script | Purpose |
|---|---|
| `bench_batch_sweep.py` | GPU occupancy: times fwd-loss-bwd at various batch sizes to find SM saturation point. |
| `bench_gpu_vs_overhead.py` | Bottleneck diagnosis: distinguishes GPU-compute-bound vs CPU-overhead-bound training. |
| `bench/overfit.py` | Single-clip sanity: verifies LM can memorize one clip and reconstruct with primed generation. |
| `bench/overfit_diffusion.py` | Overfit test for the diffusion (DiT) path. |
| `bench/eval_ae.py` | Autoencoder evaluation script. |
| `bench/recon_ae.py` | Autoencoder reconstruction script. |
| `bench/bench_train.py` | Training loop benchmarking/profiling. |
| `bench/bench_profile.py` | General profiling script. |

---

## 11. Test Coverage

| Test file | What it validates |
|---|---|
| `tests/test_roundtrip.py` | DAC encode/decode/save round-trip; codes ∈ [0, 1023]; recon length ratio ∈ [0.93, 1.07] |
| `tests/test_delay_pattern.py` | (Legacy) `apply ∘ revert = identity` for delay pattern — not in training path |
| `tests/test_dataset.py` | Multi-clip generation; short-song padding; too-short skip; cache integrity |
| `tests/test_model.py` | Param count ∈ [25M, 100M]; forward shape `[B, T, n_q, 1025]`; causality; loss is finite; also tests `FineAudioLM` and `CoarseToFineAudioLM` |
| `tests/test_train.py` | Smoke train (5 steps) produces checkpoint + CSV; resume correctness |
| `tests/test_generate.py` | `sample(T=0)` cache vs no-cache identical; returned shape `[n_frames, n_q]`; two-stage sampling shape and cache equivalence |
| `tests/test_overfit.py` | Overfit loss decreases ≥10×; primed greedy match > 70%; KV-cache equivalence |
| `tests/test_gui.py` | Checkpoint load/save (single, two-stage, DiT, DiT+AE); missing-key error; generation smoke; too-long raises `ValueError` |
| `tests/test_dit.py` | DiT shapes, param count (75-95M), identity init (AdaLN gates zero), diffusion loss finite/positive, deterministic output |
| `tests/test_scheduler.py` | Karras sigma shape/monotonic/endpoints, LogNormal positivity, EDM preconditioning, DPM++ 2M sampler, min-SNR weighting |
| `tests/test_latent_ae.py` | LatentAE forward shapes, variable-length handling, loss, overfit to near-zero CE, param count (30-85M) |

---

## 12. Full Hyperparameter Reference

### 12.1 Stage A — DAC (Frozen)

| Parameter | Value | Source |
|---|---|---|
| Model | `dac.model.DAC` (24 kHz) | `src/encode.py:_get_model` |
| Sample rate | 24 000 Hz | `src/encode.py:SAMPLE_RATE` |
| Channels | Mono | `src/encode.py:MONO` |
| Frame stride | 320 samples | DAC fixed |
| Frame rate | 75 Hz | 24 000 ÷ 320 |
| Codebook entries | 1 024 | DAC fixed |
| n_q (LM) | **6** | `src/encode.py:LM_N_CODEBOOKS` |
| Vocab id range | 0 – 1 023 | DAC fixed |
| BOS / PAD token id | **1 024** | `src/encode.py:CODEBOOK_SIZE` |
| Target bandwidth | 6.0 (round-trip) | `src/encode.py:TARGET_BANDWIDTH` |

### 12.2 Stage B — Transformer LM

| Parameter | Value | Source |
|---|---|---|
| vocab_size | 1 025 | `src/model.py:ModelConfig` |
| n_codebooks | **6** | `src/model.py:ModelConfig` |
| d_model | **1024** | `src/model.py:ModelConfig` |
| n_heads | **16** | `src/model.py:ModelConfig` |
| n_kv_heads | **8** | `src/model.py:ModelConfig` — GQA |
| head_dim | **64** | d_model ÷ n_heads |
| n_layers | **12** | `src/model.py:ModelConfig` |
| d_ff | **4 096** | `src/model.py:ModelConfig` (SwiGLU hidden = 2 730) |
| dropout | **0.05** | `src/model.py:ModelConfig` |
| max_seq_len | **8 192** | `src/model.py:ModelConfig` |
| rope_theta | 10 000.0 | `src/model.py:ModelConfig` |
| Activation | SwiGLU (`F.silu` gated) | `src/model.py:FeedForward` |
| Normalization | Pre-RMSNorm | `src/model.py:TransformerBlock` |
| Attention | `F.scaled_dot_product_attention` (Flash) | `src/model.py:CausalSelfAttention` |
| RoPE application | q and k only, GPT-NeoX interleave | `src/model.py:RotaryEmbedding` |
| lm_head weight tie | **No** (untied) | `src/model.py:AudioLM` |
| Codebook heads | 6 separate `nn.Linear`, per-codebook conditioning via `code_cond_emb` | `src/model.py:AudioLM._ar_heads` |
| Codebook weight loss | (1.0, 1.0, 1.0, 1.0, 1.0, 1.0) | `src/train.py:TrainConfig` |
| Label smoothing | **0.05** | `src/train.py:TrainConfig` |
| **~Parameter count** | **~151M** | `AudioLM.num_params()` |

### 12.3 Training

| Parameter | Value | Source |
|---|---|---|
| Optimizer | AdamW | `src/train.py` |
| Betas | (0.9, 0.95) | `src/train.py` |
| Weight decay | 0.1 | `src/train.py:TrainConfig` |
| Peak learning rate | 3e-4 | `src/train.py:TrainConfig` |
| LR warmup | 2 000 steps (linear 0→lr) | `src/train.py` |
| LR decay | Cosine → lr_floor (default 0.01× peak) | `src/train.py:get_lr` |
| Max steps | 50 000 | `src/train.py:TrainConfig` |
| Batch size (TrainConfig default) | **16** | `src/train.py:TrainConfig` |
| Batch size (CLI default) | **8** | `src/train.py:_cli` |
| Grad accum (TrainConfig default) | **2** | `src/train.py:TrainConfig` |
| Grad accum (CLI default) | **4** | `src/train.py:_cli` |
| Gradient clip max_norm | 1.0 | `src/train.py` |
| Precision | bf16 autocast | `src/train.py:TrainConfig` |
| torch.compile mode | `"default"` (inductor) | `src/train.py` |
| EMA decay | 0.999 | `src/train.py:TrainConfig` |
| Seed | 42 | `src/train.py:TrainConfig` |
| Val hold-out | **336** cached clips | `src/train.py:TrainConfig` |
| Eval interval | 1 000 steps | `src/train.py:TrainConfig` |
| Save interval | **2 000** steps | `src/train.py:TrainConfig` |
| Eval sample seconds | 3.0 s | `src/train.py:TrainConfig` |
| DataLoader workers | **2** (prefetch_factor=2) | `src/train.py:TrainConfig` |

### 12.4 Sampling

| Parameter | Default | Source |
|---|---|---|
| temperature | 1.0 (0.0 = greedy) | `src/generate.py:sample` |
| top_k | 0 (disabled) | `src/generate.py:sample` |
| top_p | 0.9 (nucleus) | `src/generate.py:sample` |
| rep_penalty | 1.0 (disabled; >1 penalizes repeats) | `src/generate.py:sample` |
| n_q | LM_N_CODEBOOKS (6) | `src/generate.py:generate_audio` |
| use_cache | True (KV-cache) | `src/generate.py:sample` |
| n_decode_codebooks | None (use all) | `src/generate.py:generate_audio` |

### 12.5 Latent Autoencoder (Stage C)

| Parameter | Value | Source |
|---|---|---|
| vocab_size | 1 025 | `src/latent_ae.py:LatentAEConfig` |
| n_codebooks | **6** | `src/latent_ae.py:LatentAEConfig` |
| d_model | **1 280** | `src/latent_ae.py:LatentAEConfig` |
| latent_dim | **1 024** | `src/latent_ae.py:LatentAEConfig` |
| downsample | **2** | `src/latent_ae.py:LatentAEConfig` |
| n_blocks | **2** | `src/latent_ae.py:LatentAEConfig` |
| kl_beta | **5e-4** (with warmup) | `src/train.py:TrainConfig` |
| kl_warmup_steps | **6 000** | `src/train.py:TrainConfig` |
| Activation | SiLU | `src/latent_ae.py:ResBlock1D` |
| Normalization | ConvRMSNorm | `src/latent_ae.py` |
| **~Parameter count** | **~50-85M** | `LatentAE.num_params()` |

### 12.6 Diffusion Transformer (Stage D)

| Parameter | Value | Source |
|---|---|---|
| latent_dim | **512** | `src/dit.py:DiTConfig` |
| d_model | **768** | `src/dit.py:DiTConfig` |
| n_heads | **12** | `src/dit.py:DiTConfig` |
| n_kv_heads | **4** | `src/dit.py:DiTConfig` — GQA |
| n_layers | **8** | `src/dit.py:DiTConfig` |
| d_ff | **3 072** | `src/dit.py:DiTConfig` |
| dropout | **0.05** | `src/dit.py:DiTConfig` |
| max_seq_len | **8 192** | `src/dit.py:DiTConfig` |
| Modulation | AdaLN-zero (DiT-2 style) | `src/dit.py:DiTBlock` |
| Timestep conditioning | Sinusoidal `log(σ)/4` → MLP | `src/dit.py:TimestepEmbedding` |
| Attention | Bidirectional GQA + RoPE (no KV-cache) | `src/dit.py:SelfAttention` |
| **~Parameter count** | **~75-95M** | `DiT.num_params()` |

### 12.7 Diffusion Scheduler

| Parameter | Value | Source |
|---|---|---|
| sigma_min | **0.002** | `src/scheduler.py:karras_sigmas` |
| sigma_max | **80.0** (training), **10.0** (config default) | `src/scheduler.py` / `src/train.py:TrainConfig` |
| rho (Karras schedule) | **7.0** | `src/scheduler.py:karras_sigmas` |
| LogNormal loc | **-1.4** | `src/scheduler.py:lognormal_sigma` |
| LogNormal scale | **1.0** | `src/scheduler.py:lognormal_sigma` |
| Min-SNR gamma | **5.0** | `src/scheduler.py:diffusion_loss` |
| sigma_data (EDM) | **1.0** | `src/scheduler.py:edm_precondition` |
| Sampler | DPM++ 2M Karras | `src/scheduler.py:dpmpp_2m_karras` |
| Training noise prior | LogNormal | `src/scheduler.py:lognormal_sigma` |
| n_sample_steps | **30** | `src/train.py:TrainConfig` |

### 12.5 Dataset

| Parameter | Value | Source |
|---|---|---|
| CLIP_SECONDS | 10.0 | `src/dataset.py` |
| CLIP_SAMPLES | 240 000 | `src/dataset.py` |
| MAX_CLIPS (per song cap) | 128 | `src/dataset.py` |
| LM_N_CODEBOOKS | 6 | `src/encode.py` |

---

## 13. Architectural Design Notes

### Strengths

- **Modern MusicGen-inspired design.** Parallel codebook heads, shared vocabulary, RoPE, pre-RMSNorm, GQA, SwiGLU, and DAC integration.
- **Efficient sequence length.** Parallel heads keep sequence length = frame count (750 for 10 s), unlike delay-pattern's n_q× expansion.
- **Multiple training backends.** AR (single), coarse-to-fine AR (two-stage), latent autoencoder (AE), and diffusion Transformer (DiT) — all sharing the same DAC tokenizer and data pipeline.
- **Production-style training.** EMA with restored weights, step-based resume (handles `_orig_mod` prefixes), periodic checkpointing + eval + sample generation, CSV logging.
- **Modern GPU path.** GQA + `F.scaled_dot_product_attention` (Flash) + bf16 + `torch.compile`.
- **Sampling correctness.** KV-cache generation produces bit-identical results to re-feeding (verified at T=0).
- **Diffusion in latent space.** DiT operates on compressed latents from the frozen AE, enabling high-quality generation with fewer diffusion steps (DPM++ 2M Karras).
- **Benchmarks for diagnosis.** GPU-occupancy and overhead-vs-compute profiling scripts.

### Limitations

- **Unconditional.** No text, genre, tempo, or structure conditioning. Outputs are random draws from the aggregate distribution.
- **Limited dataset diversity.** The model's quality depends on the instrumentals dataset available.
- **Untied lm_head.** Weights are untied from token embedding (controlled by `tie_weights` toggle).
- **No objective audio quality metric.** Quality assessed via cross-entropy loss and manual listening only — no FAD, VISQOL, or PESQ.
- **Single-GPU only.** No DDP/FSDP support (by design).
- **Delay-pattern code is legacy.** `src/delay_pattern.py` exists but is not used in the training or generation path. Imported only for tools/round-trip scripts.
- **Diffusion requires two models.** DiT generation requires both a trained DiT checkpoint and a frozen AE checkpoint, adding complexity to deployment.

---

## 14. File Index

| File | Role |
|---|---|
| `src/encode.py` | Stage A: DAC load/encode/decode/save wrapper |
| `src/augment.py` | Waveform augmentation (pitch shift, time stretch, EQ) |
| `src/delay_pattern.py` | Legacy delay-pattern functions (not in training/generation path) |
| `src/model.py` | Stage B: Transformer LM (RMSNorm, RoPE, GQA attention, SwiGLU FFN, parallel codebook heads), FineAudioLM, CoarseToFineAudioLM |
| `src/latent_ae.py` | Stage C: Latent autoencoder (Conv1d ResBlocks, downsample/upsample, KL loss) |
| `src/dit.py` | Stage D: Diffusion Transformer (AdaLN-zero, bidirectional GQA, sinusoidal timestep embedding) |
| `src/scheduler.py` | EDM noise schedule, Karras sigmas, LogNormal sampling, DPM++ 2M sampler |
| `src/dataset.py` | AudioCodeDataset: precompute cache + in-memory raw codes + collate |
| `src/train.py` | Training loop: AdamW, cosine LR, EMA, compile, resume, checkpointing (4 modes) |
| `src/generate.py` | Autoregressive sampling + diffusion sampling + DAC decode to waveform |
| `src/reconstruct.py` | AE reconstruction comparison CLI |
| `src/gui/app.py` | Gradio UI layout + callbacks (AR + diffusion modes) |
| `src/gui/inference.py` | Checkpoint loading (single, two-stage, DiT+AE), model cache, generation dispatch |
| `src/gui/audio_io.py` | tensor↔numpy + save_wav helpers |
| `plot_training.py` | Loss/LR plotting from CSV logs |
| `plot_loss.py` | Per-codebook loss plotting |
| `architecture.md` | This document |
