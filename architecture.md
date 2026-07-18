# Mini Audio Generation Model — Architecture

> Stage A (frozen DAC tokenizer) + Stage B (delay-pattern single-token Transformer LM).
> Sized for a single consumer GPU (RTX 5080 16 GB / CUDA 12.6).

---

## 1. Executive Summary

This is a faithful miniature reproduction of **Meta's MusicGen-style** music generation pipeline, extended with **artist-name conditioning** and **classifier-free guidance (CFG)**:

| Stage | Component | Trainable? | What it does |
|---|---|---|---|---|
| **A** | DAC 24 kHz mono codec | Frozen | Compresses PCM → discrete integer codes via Residual Vector Quantization (RVQ), n_q=4 |
| **B** | GPT‑style Transformer decoder | Trained | Predicts all `n_q` codebooks via delay-pattern flat token stream (MusicGen-style) with single LM head |
| **C** | Latent Autoencoder (LatentAE) | Trained | Maps discrete codes through a continuous latent space with 2× temporal compression |
| **D** | Diffusion Transformer (DiT) | Trained | Denoises in the latent space via EDM-style diffusion (requires frozen Stage C) |
| — | DAC decoder | Frozen | Turns predicted codes back into a waveform |

Architecture: **~114M params** (10 layers, d_model=768, 12 heads, GQA 6 kv-heads, SwiGLU, RMSNorm, untied lm_head), bf16 + `torch.compile`.

Follows MusicGen's design: **delay-pattern flattening** with a single causal Transformer head,
plus per-codebook-slot embeddings (`delay_emb`). Uses **DAC** (MIT-licensed, higher fidelity) instead of EnCodec.

Four training modes are supported:
- **`single`** — Standard AR with delay-pattern single-token LM (Stage B, primary path)
- **`two_stage`** — Legacy coarse→fine AR (parallel-head, kept for backward compat)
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
2. **Stage B — Language model (what we train).** A Transformer decoder predicts codes via the delay pattern — a flat token stream where codebook-k tokens are shifted by k positions, and a single LM head predicts the next token.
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
│  .flac   │   T = 240k        │              │   n_q=4         │ dtype=long          │
└──────────┘                    └─────────────┘                  └──────────┬──────────┘
                                                                           │
                                                                           ▼        STAGE B (trained)
                                                              ┌──────────────────────────────────────┐
                                                              │ build_delay_input                    │
                                                              │ codes [B, n_q, T] → flat [B, T_flat] │
                                                              └──────────────────┬───────────────────┘
                                                                                 │
                                                                                 ▼
                                                              ┌──────────────────────────────────────┐
                                                               │ Transformer LM                        │
                                                               │ AudioLM (10 layers)                   │
                                                               │ d_model=768, 12 heads, GQA 6 kv-heads│
                                                              │ single lm_head, per-slot delay_emb   │
                                                              │ Input:  [B, T_flat]                  │
                                                              │ Output: [B, T_flat, vocab_size]      │
                                                              └──────────────┬───────────────────────┘
                                                                             │
                                                                             ▼
                                                              ┌─────────────────────────────┐
                                                              │ argmax / sample → flat      │
                                                              │ flat_to_codes [B, n_q, T]   │
                                                              │ → codes [n_q, T]            │
                                                              └──────────┬──────────────────┘
                                                                         │
                                                                         ▼
                                                              ┌─────────────────────┐
                                                              │ decode_audio()      │
                                                              │ DAC decoder         │
                                                              │ → waveform [1, T]   │
                                                              └─────────────────────┘
```

### Tensor shapes (10-second clip, n_q=4)

| Step | Shape | dtype | Notes |
|---|---|---|---|
| Raw waveform | `[1, 240000]` | float32 | 10 s × 24 kHz |
| DAC codes | `[1, 4, 750]` | long | `T_frames = ceil(10 * 75) = 750` |
| Flat LM input | `[B, T_flat]` where `T_flat = (750 + 4 - 1) × 4 = 3012` | long | Delay-pattern interleaved, BOS/PAD prepended |
| LM logits | `[B, 3012, 1025]` | bf16/float32 | Per-position scores (single head) |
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
| **Quantizers (LM mode)** | **4** (`LM_N_CODEBOOKS = 4`) |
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
- 4 codebooks gives ~3.5 kbps (vs 384 kbps raw PCM → ~109× compression).

### 4.3 Compression Ratio

| Metric | Value |
|---|---|
| Raw PCM (16-bit mono 24 kHz) | 384 kbps |
| LM code rate (n_q=4 @ 75 Hz) | ~3.5 kbps |
| **Compression ratio** | **~109× vs waveform** |
| Token reduction | 240 000 samples → 4 × 750 = 3 000 codes; flat stream = (750+4-1)×4 = 3 012 tokens |

### 4.4 API Surface

| Function | Signature | Purpose |
|---|---|---|
| `load_audio` | `(path, sr=24000, mono=True) → (Tensor[1,T], int)` | Load any format, resample, normalize |
| `encode_audio` | `(wav, sr, device, n_quantizers=4) → Tensor[1, n_q, T_frames]` | DAC encode via `_get_model()` |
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
    n_codebooks:  int = 4       # LM_N_CODEBOOKS
    d_model:      int = 768
    n_heads:      int = 12      # head_dim = 64
    n_kv_heads:   int = 6       # GQA — 2:1 KV-head:head ratio
    n_layers:     int = 10
    d_ff:         int = 6144    # SwiGLU hidden = int(2/3 × 6144) ≈ 4096
    dropout:      float = 0.05
    max_seq_len:  int = 8192    # ~109 s at 75 fps
    rope_theta:   float = 10000.0
    tie_weights:  bool = False  # lm_head NOT tied to token embedding
    num_artists:  int = 274     # artist-name conditioning embedding size (matched to dataset)
```

### 5.2 Parameter Count

| Component | Shape | Params (approx) |
|---|---|---|
| Token embedding | `[1025, 768]` | 787 200 |
| Delay embedding (`delay_emb`) | `[4, 768]` | 3 072 |
| Artist embedding (`artist_emb`) | `[274, 768]` | 210 432 |
| Q projection (×10 layers) | `[768, 768]` × 10 | 5 898 240 |
| KV projection (×10 layers) | `[768, 2×6×64]=[768,768]` × 10 | 5 898 240 |
| Output projection (×10) | `[768, 768]` × 10 | 5 898 240 |
| SwiGLU w1 (×10 layers) | `[768, 4096]` × 10 | 31 457 280 |
| SwiGLU w3 (×10 layers) | `[768, 4096]` × 10 | 31 457 280 |
| SwiGLU w2 (×10 layers) | `[4096, 768]` × 10 | 31 457 280 |
| RMSNorm (×21 = 20 block + 1 final) | `[768]` × 21 | 16 128 |
| lm_head (untied) | `[768, 1025]` | 787 200 |
| Dropout | — | 0 |
| **Total** | | **~114M** |

### 5.3 Delay-Pattern Codebook Interleaving

Unlike parallel-codebook heads (which predict all `n_q` codebooks per frame simultaneously),
the delay pattern serializes codebooks into a flat token stream, where each position belongs
to exactly one codebook slot. This lets a single causal LM head approximate the full joint
distribution over codebooks without approximation error from parallel heads.

Given parallel codes `[n_q, T]`, the delay pattern shifts codebook `k` right by `k` positions:

```
T=0     T=1     T=2     T=3     T=4     T=5
cb0:  a0      a1      a2      a3      —       —
cb1:  —       b0      b1      b2      b3      —
cb2:  —       —       c0      c1      c2      c3
```

The matrix is read column-by-column to form a flat sequence:
`[a0, PAD, PAD, a1, b0, PAD, a2, b1, c0, a3, b2, c1, PAD, b3, c2, PAD, PAD, c3]`

### 5.4 Component Breakdown

#### Token Embedding
- Single shared `nn.Embedding(vocab_size=1025, d_model=768)` — one embedding for all codebooks.
- Token ids: 0–1023 = DAC codes; **1024 = BOS and PAD** (shared special token).

#### Delay Embedding (`delay_emb`)
- `nn.Embedding(n_codebooks=4, d_model=768)` — a learned per-slot embedding added to each flat position.
- Slot = `position % n_codebooks`, identifying which codebook the token belongs to.
- Allows the transformer to distinguish codebook-0 tokens from codebook-3 tokens in the flat stream.

#### Rotary Positional Embedding (RoPE)
- `RotaryEmbedding(dim=head_dim=64, theta=10000.0, max_seq_len=8192)`.
- Precomputes `cos_cached`, `sin_cached` buffers of shape `[8192, 32]`.
- Applied to **query and key only** in `CausalSelfAttention`, GPT-NeoX-style interleaved half-rotation.
- RoPE enables clip-length changes without retraining positional embeddings.

#### CausalSelfAttention (GQA)
- **Separate Q and KV** projections:
  - `q_proj`: `nn.Linear(d_model, d_model, bias=False)` — 12 query heads.
  - `kv_proj`: `nn.Linear(d_model, 2 * n_kv_heads * head_dim, bias=False)` — 6 key/value heads (n_kv_heads=6), each head_dim=64.
- Reshapes q `[B, T, d]` → `[B, n_heads, T, head_dim]`, k/v → `[B, n_kv_heads, T, head_dim]`.
- Applies RoPE to q and k.
- **KV head expansion**: `torch.cat([k] * n_rep, dim=1)` to match 12 query heads.
- Attention via **`F.scaled_dot_product_attention`** (Flash Attention path):
  - Full forward: `is_causal=True`.
  - KV-cache path: concatenates past `(k, v)` with current, `is_causal=False`.
- Separate `attn_drop` and `resid_drop` `nn.Dropout` layers.

#### FeedForward (SwiGLU)
- SwiGLU gated MLP: `Linear(d_model, hidden) × 2 (w1, w3) → F.silu(w1(x)) * w3(x) → Linear(hidden, d_model) (w2)`.
- `hidden = int(2/3 * d_ff) = 4096`.
- Activation: `F.silu` (Sigmoid Linear Unit). Two dropout layers (one after element-wise gate, one after w2).

#### TransformerBlock
- **Pre-RMSNorm** residual: `x = x + attn(rmsnorm1(x))` → `x = x + ff(rmsnorm2(x))`.
- RMSNorm: `x * rms(x).rsqrt() * weight`, no bias or mean-centering.

### 5.5 Forward Pass

```python
def forward(tokens, past_kvs=None, artist_ids=None):
    # tokens: [B, T_flat] — flat delay-pattern input

    x = token_emb(tokens)                          # [B, T, d_model]
    slot_ids = arange(T) % n_codebooks
    x = x + delay_emb(slot_ids)                    # [B, T, d_model]
    if artist_ids is not None:
        x = x + artist_emb(artist_ids).unsqueeze(1)  # [B, 1, d_model] broadcast

    if past_kvs is None:
        cos, sin = rope(T)
        x = drop(x)
        for block in blocks:
            x, _ = block(x, cos, sin, past_kv=None)
        x = ln_f(x)
        logits = lm_head(x)                         # [B, T, vocab]
        return logits
    else:
        # KV-cache path
        past_len = 0 if past_kvs[0] is None else past_kvs[0][0].size(2)
        T_new = tokens.size(1)
        cos, sin = rope(past_len + T_new)
        cos = cos[past_len:past_len + T_new]
        sin = sin[past_len:past_len + T_new]
        x = drop(x)
        present_kvs = []
        for i, block in enumerate(blocks):
            x, kv = block(x, cos, sin, past_kv=past_kvs[i])
            present_kvs.append(kv)
        h = ln_f(x)
        logits = lm_head(h)
        return logits, present_kvs
```

### 5.6 Loss Function

```python
def lm_loss(logits, targets, ignore_index=-100, label_smooth=0.05):
    # Single-head CE on flat sequence
    return F.cross_entropy(
        logits.reshape(-1, logits.size(-1)),
        targets.reshape(-1),
        ignore_index=ignore_index,
        label_smoothing=label_smooth,
    )
```

During training, the model receives `flat[:, :-1]` (input) and predicts `flat[:, 1:]` (target).
Pad positions (delay slots filled with `CODEBOOK_SIZE`) are ignored via `ignore_index`.

Per-codebook losses are computed by grouping the flat loss by `(position + 1) % n_q`:

```python
positions = arange(T_flat)
cb_idx = (positions + 1) % n_q  # which codebook this target belongs to
ce_valid = ce_all[valid_mask]    # only non-pad positions
for k in range(n_q):
    per_cb_loss[k] = ce_valid[cb_idx == k].mean()
```

Weighted by `codebook_weights = (0.8, 0.9, 1.0, 1.1)` — higher weights for finer codebooks.

### 5.7 Artist Conditioning & Classifier-Free Guidance

**Implementation:** `src/model.py:AudioLM.body_forward` (line 261–262, 277–278)

Artist conditioning is injected as a **learned bias vector** added to the token + delay
embedding at every position:

```python
x = token_emb(tokens) + delay_emb(slot_ids)  # [B, T, d_model]
if artist_ids is not None:
    x = x + artist_emb(artist_ids).unsqueeze(1)  # [B, 1, d_model], broadcast
```

| Property | Value |
|---|---|
| `num_artists` | 274 (273 from dreamscape `Artist - Title` filenames + 1 `__unknown__`) |
| `artist_emb.shape` | `[274, 768]` = 210k params |
| Data source | Only the `train_data/dreamscape/` folder has filenames with `Artist - Title` pattern |
| Unconditioned folders | Ambiqo, ascendia., trapeia, Union Entertainment, Valley View Records (1,643 files) |

**Training (CFG dropout).** 10% of samples in each batch have their `artist_id` replaced
with 0 (null/unknown). This teaches the model to generate unconditionally, enabling
classifier-free guidance at inference.

**Inference (CFG).** At each autoregressive step, the model runs two forward passes:
one with the real artist embedding and one with null (artist_id=0). Logits are combined:

```python
logits = logits_uncond + guidance_scale * (logits_cond - logits_uncond)
```

The KV cache is maintained separately for each pass (2× memory during generation).
Implemented in `src/generate.py:_sample_delay` via `guidance_scale` and `artist_id`
parameters.

### 5.8 Legacy Models (Backward Compatibility)

#### `_LegacyParallelAudioLM`
**Implementation:** `src/model.py:_LegacyParallelAudioLM`

The original parallel-codebook-head design, moved to a legacy class. Uses per-codebook
`token_emb` (ModuleList of n_q embeddings), per-codebook `lm_heads`, and within-frame
`code_cond_emb` for autoregressive conditioning. Input `[B, T, n_q]`, output `[B, T, n_q, vocab]`.
Kept for loading old checkpoints.

#### `FineAudioLM` (Legacy)
**Implementation:** `src/model.py:FineAudioLM`

Predicts fine codebooks conditioned on coarse hidden states via prefix-prompt conditioning.
Uses `coarse_proj` to project coarse hidden states and prepend them along the time axis.

| Component | Detail |
|---|---|
| Base | `_LegacyParallelAudioLM`-style architecture |
| Conditioning | Coarse hidden → `coarse_proj` (linear) → prepended as prefix |
| `prime_prefix(coarse_hidden)` | Pre-computes KV-cache for the coarse prefix |

#### `CoarseToFineAudioLM` (Legacy)
**Implementation:** `src/model.py:CoarseToFineAudioLM`

Two-stage wrapper. Stage 1 (`.coarse`) is `_LegacyParallelAudioLM` predicting coarse codebooks
(e.g., cb0–cb1). Stage 2 (`.fine`) is `FineAudioLM` predicting fine codebooks (e.g., cb2–cb3)
conditioned on coarse hidden states.

| Config | Default | Notes |
|---|---|---|
| `coarse_codebooks` | 2 | Number of codebooks predicted by stage 1 |
| `fine_codebooks` | 2 | Number of codebooks predicted by stage 2 (total n_q = 4) |

Training forward returns `[B, T, n_codebooks, vocab]` — kept for backward compat with old two-stage checkpoints.

### 5.9 Latent Autoencoder (LatentAE)

**Implementation:** `src/latent_ae.py`

A continuous latent autoencoder that maps discrete DAC token sequences through a latent space with temporal compression. Used as a standalone training target (`--mode ae`) or as a frozen encoder/decoder for diffusion training (`--mode diffusion`).

#### LatentAEConfig

```python
@dataclass
class LatentAEConfig:
    vocab_size:    int   = 1025   # 1024 codes + 1 BOS/PAD
    n_codebooks:   int   = 4      # LM_N_CODEBOOKS
    d_model:       int   = 1280   # hidden dim for ResBlocks
    latent_dim:    int   = 1024   # latent channel dim
    downsample:    int   = 2      # temporal compression factor
    kl_beta:       float = 1e-4
    dropout:       float = 0.05
    n_blocks:      int   = 2      # ResBlocks per encoder/decoder side
```

#### Architecture

```
Input:  codes [B, T, 4]  →  embedding lookup + sum  →  [B, T, d_model]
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
Output:  logits [B, T, 4, vocab_size]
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

### 5.10 Diffusion Transformer (DiT)

**Implementation:** `src/dit.py`

A bidirectional (non-causal) GQA Transformer with AdaLN-zero modulation (DiT-2 style), trained as an epsilon-prediction denoiser in the latent space of a frozen LatentAE.

#### DiTConfig

```python
@dataclass
class DiTConfig:
    latent_dim:    int   = 512    # AE latent dimension (auto-detected from checkpoint)
    d_model:       int   = 1024   # transformer width
    n_heads:       int   = 16
    n_kv_heads:    int   = 8      # GQA ratio = 2:1
    n_layers:      int   = 12
    d_ff:          int   = 4096   # SwiGLU hidden = int(2/3 × 4096) ≈ 2730
    dropout:       float = 0.05
    max_seq_len:   int   = 8192
    rope_theta:    float = 10000.0
    sigma_min:     float = 0.002
    sigma_max:     float = 80.0
    sigma_loc:     float = -1.4   # LogNormal mean for train σ
    sigma_scale:   float = 1.0    # LogNormal scale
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

### 5.11 Diffusion Scheduler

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
| Formats | `.mp3`, `.wav`, `.flac`, `.ogg`, `.aac`, `.opus` |

### 6.2 Precompute Cache (`precompute_cache()`)

Encodes full songs (no tiling) into a single binary memory-mapped file for fast random access.

For each track:

1. Load and resample to 24 kHz mono.
2. Trim leading silence via `librosa.effects.trim(top_db=40)`.
3. Peak-normalize to 0.99.
4. Reject tracks < 2 s after trim, RMS < 0.01, or longer than `MAX_SECONDS=600`.
5. Encode in chunks (30 s at a time) with **DAC `n_quantizers=LM_N_CODEBOOKS=4`** to keep VRAM bounded.
6. Write codes as contiguous int16 bytes to `cache.bin`, append entry to `cache.index.json`.

| Result | Value |
|---|---|
| Cache directory | `data/encoded_cache/` |
| Binary file | `cache.bin` — flat int16 `[total_frames, n_q]` memmap |
| Index file | `cache.index.json` — song list with `{stem, offset, T, rms}` |
| Per-song shape | `[T_total, 4]` int64 (read via memmap slice) |

Edge cases:
- Songs > 600 s: truncated.
- Songs < 2 s after silence trim or RMS < 0.01: skipped.
- Idempotent: re-running skips already-cached stems (identified by MD5 hash).

### 6.3 AudioCodeDataset

At construction time:

1. Opens `cache.bin` as `np.memmap` and reads `cache.index.json`.
2. Splits: `val_size` songs → validation; remainder → training (by song, deterministic by seed).
3. Weighted sampling: songs are sampled proportional to `RMS²` (louder songs seen more often).
4. Random-length segments (600, 750, or 1050 frames ≈ 8 s, 10 s, 14 s) drawn from random positions within the selected song.

| Property | Value |
|---|---|
| Train/val split | Song-aware holdout (`val_size` songs held out), deterministic by seed |
| Sample shape | `[T_segment, n_q=4]` int64 — raw codes in parallel format |
| Length selection | Uniform random from `SUPPORTED_LENGTHS = (600, 750, 1050)` |
| Batch strategy | `UniformLengthBatchSampler` — all items in a batch share same target length |

### 6.4 Collate Function

```python
def collate_fn(batch, pad_token=1024):
    # Pads [T_i, n_q] → [T_max, n_q] with CODEBOOK_SIZE (1024)
    # Returns (tokens [B, T_max, n_q], mask [B, T_max] bool)
```

- `mask[i, j] = True` at real frame positions, `False` at padding positions.
- The delay pattern is applied inside `train_step` via `build_delay_input(codes, pad_token)`.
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
    eval_seconds:    float = 6.0
    eval_max_batches: int  = 50
    log_csv:         str | None = None   # auto-generated from out_dir when None
    resume:          str   = None
    num_workers:     int   = 2
    prefetch_factor: int   = 2
    no_compile:      bool  = False
    codebook_weights: tuple = (0.8, 0.9, 1.0, 1.1)   # 4 values, one per codebook
    lr_floor:        float = 0.01     # fraction of peak LR
    mode:            str   = "single"  # single | two_stage | ae | diffusion
    # AR model architecture overrides (passed to ModelConfig at init)
    d_model:             int = 768
    n_heads:             int = 12
    n_kv_heads:          int = 6
    d_ff:                int = 6144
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
    ae_codebook_weights: tuple = (1.0, 1.0, 1.0, 1.0)
    # Diffusion mode
    ae_checkpoint:     str   = None    # frozen AE .pt path
    latent_scale:      float = 0.0     # 0 = auto-calibrate at startup
    diff_lr:           float = 1e-4
    diff_sigma_min:    float = 0.002
    diff_sigma_max:    float = 10.0
    diff_sigma_loc:    float = -1.4
    diff_sigma_scale:  float = 1.0
    n_sample_steps:    int   = 30
    eval_sigma_max:    float = 2.0
    min_snr_gamma:     float = 5.0
    # DiT architecture overrides
    dit_d_model:       int   = 1024
    dit_n_heads:       int   = 16
    dit_n_kv_heads:    int   = 8
    dit_n_layers:      int   = 12
    dit_d_ff:          int   = 4096
    subset_n:          int   = 0     # limit dataset to N songs (0 = all)
    target_length:     int   = None  # fixed frame length for all items
    profile:           bool  = False
    profile_steps:     int   = 50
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

### 7.3 Training Step (Delay-Pattern)

```python
def train_step(model, tokens, mask, pad_token, label_smooth, codebook_weights):
    # tokens: [B, T, n_q=4] — parallel codes from collate_fn
    codes = tokens.transpose(1, 2)              # [B, n_q, T]
    flat = build_delay_input(codes, pad_token)  # [B, (T+n_q-1)*n_q]

    logits = model(flat[:, :-1])                # [B, T_flat-1, vocab]
    tgt = flat[:, 1:]                           # shift by 1

    ce_all = F.cross_entropy(
        logits.reshape(-1, logits.size(-1)),
        tgt.reshape(-1),
        ignore_index=pad_token,
        label_smoothing=label_smooth,
        reduction="none",
    )
    valid_mask = (tgt != pad_token).reshape(-1)
    loss = ce_all[valid_mask].mean()

    # Per-codebook grouping
    positions = arange(T_flat)
    cb_idx = ((positions + 1) % n_q)[valid_mask]
    per_cb = [ce_all[valid_mask][cb_idx == k].mean() for k in range(n_q)]

    return loss, per_cb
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
5. Dataset → AudioCodeDataset (full-song cache.bin with random-length segments)
   → UniformLengthBatchSampler (all items in batch share same target length)
   → DataLoader(num_workers=0, batch_sampler=..., collate_fn=collate_fn)
6. AdamW(..., betas=(0.9, 0.95), weight_decay=0.1)
7. EMA model: clone of raw_model, updated via ema_p *= 0.999; ema_p += model_p * (1 - 0.999)

8. For each step:
   a. Loop over grad_accum micro-batches:
      - with torch.autocast("cuda", dtype=bfloat16): loss = train_step(...) (or train_step_ae / train_step_diffusion)
      - (loss / grad_accum).backward()
   b. clip_grad_norm_(max_norm=1.0)
   c. Update LR via cosine schedule
   d. optimizer.step(); optimizer.zero_grad(set_to_none=True)
   e. EMA update

9. Every eval_every steps: val loss (using delay-pattern build_delay_input for single mode) + sample generation.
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

### 8.2 Delay-Pattern Sampling

The primary sampling path (`_sample_delay`) generates a flat token stream and converts back to parallel codes:

```
BOS context: n_q tokens (cb0 position seeded with CODEBOOK_SIZE//2, rest CODEBOOK_SIZE)
For each position from n_q .. total_tokens-1:
    if CFG enabled (guidance_scale > 1, artist_id set):
        # Two KV-cache forward passes
        h_uncond, kvs_u = body_forward(token, kvs_uncond, artist_ids=[0])
        h_cond,   kvs_c = body_forward(token, kvs_cond,   artist_ids=[artist_id])
        logits = lm_head(h_uncond) + guidance_scale * (lm_head(h_cond) - lm_head(h_uncond))
    else:
        logits = lm_head(h[:, -1:])      # single head
    token  = sample(logits)
    feed token back as next input
flat = [BOS tokens; generated tokens]
codes = flat_to_codes(flat, n_q, n_frames)  # [B, n_q, n_frames]
codes = clamp(0, CODEBOOK_SIZE-1)  # BOS seed now safe, no clamp artifacts
```

The BOS position 0 (which becomes cb0's first decoded frame) was originally `CODEBOOK_SIZE`
(out of valid DAC range [0, 1023]), causing a silent clamp-to-1023. Fixed by seeding with
`CODEBOOK_SIZE // 2` (512) — a valid, non-degenerate token.

### 8.3 Decoding Parameters

```python
sample(model, n_frames, n_q=4,
       temperature=1.0,   # 0.0 = greedy argmax
       top_k=0,           # 0 = disabled
       top_p=0.9,         # nucleus sampling
       rep_penalty=1.0,   # 1.0 = disabled; >1 penalizes repeated tokens
       device=auto,
       use_cache=True) → Tensor[n_q, n_frames]
```

The `sample()` function auto-detects model type: delay-pattern `AudioLM` (primary), legacy
`CoarseToFineAudioLM`, or legacy `_LegacyParallelAudioLM` — dispatching to the correct
inner sampler.

### 8.4 End-to-End Generation Pipeline

```python
def generate_audio(model, seconds=10.0, n_q=4,
                   temperature=1.0, top_k=0, top_p=0.9,
                   device=auto, use_cache=True) → Tensor[1, T]:

    n_frames = int(seconds * 75)              # 10 s → 750
    codes    = sample(model, n_frames, ...)   # [n_q, n_frames]
    codes    = codes.unsqueeze(0)             # [1, n_q, n_frames]
    wav      = decode_audio(codes, device=device)  # [1, 240000]

    return wav
```

### 8.5 Diffusion Generation Pipeline

```python
def sample_diffusion(dit, ae, latent_scale, seconds, n_steps=30,
                     sigma_max=2.0, sigma_min=0.002, device=auto) → Tensor[1, T_latent, latent_dim]:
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

### 8.6 Context Limits

At `max_seq_len = 8192` and `n_q = 4`:
- Maximum flat tokens: `8192`
- Maximum frames: `(8192 / n_q) - n_q + 1 ≈ 2045`
- Maximum duration: `2045 ÷ 75 ≈ 27 seconds`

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
|---|---|---|
| `bench/overfit.py` | Single-clip sanity: verifies LM can memorize one clip (delay-pattern training loop) and reconstruct with primed generation. |
| `bench/overfit_diffusion.py` | Overfit test for the diffusion (DiT) path. |
| `bench/eval_ae.py` | Autoencoder evaluation script. |
| `bench/recon_ae.py` | Autoencoder reconstruction script. |
| `bench/bench_train.py` | Training loop benchmarking/profiling. |
| `bench/bench_profile.py` | General profiling script. |

---

## 11. Test Coverage

| Test file | What it validates |
|---|---|---|
| `tests/test_roundtrip.py` | DAC encode/decode/save round-trip; codes ∈ [0, 1023]; recon length ratio ∈ [0.93, 1.07] |
| `tests/test_delay_pattern.py` | Delay-pattern functions: `apply ∘ revert = identity`, batched `build_delay_input` / `flat_to_codes` roundtrip, loss mask, truncation |
| `tests/test_dataset.py` | Multi-clip generation; short-song padding; too-short skip; cache integrity (`cache.bin` + `cache.index.json`) |
| `tests/test_model.py` | Param count ∈ [25M, 100M]; forward shape `[B, T_flat, vocab]`; causality; loss is finite; also tests `_LegacyParallelAudioLM`, `FineAudioLM` and `CoarseToFineAudioLM` |
| `tests/test_train.py` | Smoke train (5 steps) with fake cache; checkpoint + CSV produced; resume correctness |
| `tests/test_generate.py` | `sample(T=0)` cache vs no-cache identical; returned shape `[n_frames, n_q]`; two-stage sampling shape and cache equivalence |
| `tests/test_overfit.py` | Overfit loss decreases to <0.1 via delay-pattern `overfit_train`; KV-cache equivalence |
| `tests/test_gui.py` | Checkpoint load/save (single, two-stage, DiT, DiT+AE); missing-key error; generation smoke; too-long raises `ValueError`; `detect_checkpoint_type`; AE checkpoint detection |
| `tests/test_dit.py` | DiT shapes, param count (180-250M), identity init (AdaLN gates zero), diffusion loss finite/positive, deterministic output |
| `tests/test_scheduler.py` | Karras sigma shape/monotonic/endpoints, LogNormal positivity, EDM preconditioning, DPM++ 2M sampler (oracle denoiser, step count), min-SNR weighting, diffusion loss masking |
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
| n_q (LM) | **4** | `src/encode.py:LM_N_CODEBOOKS` |
| Vocab id range | 0 – 1 023 | DAC fixed |
| BOS / PAD token id | **1 024** | `src/encode.py:CODEBOOK_SIZE` |
| Target bandwidth | 6.0 (round-trip) | `src/encode.py:TARGET_BANDWIDTH` |

### 12.2 Stage B — Transformer LM (Delay-Pattern)

| Parameter | Value | Source |
|---|---|---|
| vocab_size | 1 025 | `src/model.py:ModelConfig` |
| n_codebooks | **4** | `src/model.py:ModelConfig` |
| d_model | **768** | `src/model.py:ModelConfig` |
| n_heads | **12** | `src/model.py:ModelConfig` |
| n_kv_heads | **6** | `src/model.py:ModelConfig` — GQA (2:1 ratio) |
| head_dim | **64** | d_model ÷ n_heads |
| n_layers | **10** | `src/model.py:ModelConfig` |
| d_ff | **6 144** | `src/model.py:ModelConfig` (SwiGLU hidden = 4 096) |
| dropout | **0.05** | `src/model.py:ModelConfig` |
| max_seq_len | **8 192** | `src/model.py:ModelConfig` |
| rope_theta | 10 000.0 | `src/model.py:ModelConfig` |
| Architecture | Delay-pattern single-token (flat `[B, T_flat]` → single `lm_head`) | `src/model.py:AudioLM` |
| Slot embedding | `delay_emb`: per-codebook-slot identity (`position % n_codebooks`) | `src/model.py:AudioLM` |
| Activation | SwiGLU (`F.silu` gated) | `src/model.py:FeedForward` |
| Normalization | Pre-RMSNorm | `src/model.py:TransformerBlock` |
| Attention | `F.scaled_dot_product_attention` (Flash) | `src/model.py:CausalSelfAttention` |
| RoPE application | q and k only, GPT-NeoX interleave | `src/model.py:RotaryEmbedding` |
| lm_head weight tie | **No** (untied) | `src/model.py:AudioLM` |
| Codebook weight loss | (0.8, 0.9, 1.0, 1.1) | `src/train.py:TrainConfig` |
| Label smoothing | **0.05** | `src/train.py:TrainConfig` |
| **~Parameter count** | **~114M** | `AudioLM.num_params()` |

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
| patience | 15 (early-stop) | `src/train.py:TrainConfig` |
| Seed | 42 | `src/train.py:TrainConfig` |
| Val hold-out | **336** songs | `src/train.py:TrainConfig` |
| Eval interval | 1 000 steps | `src/train.py:TrainConfig` |
| Save interval | **2 000** steps | `src/train.py:TrainConfig` |
| Eval sample seconds | 6.0 s | `src/train.py:TrainConfig` |
| Eval max batches | 50 | `src/train.py:TrainConfig` |
| DataLoader workers | **2** (prefetch_factor=2) | `src/train.py:TrainConfig` |
| Target lengths | (600, 750, 1050) frames (8–14 s) | `src/dataset.py:AudioCodeDataset` |
| Sigma loc (diffusion) | -1.4 | `src/train.py:TrainConfig` |
| Sigma scale (diffusion) | 1.0 | `src/train.py:TrainConfig` |
| Min-SNR gamma | 5.0 | `src/train.py:TrainConfig` |
| DiT d_model override | 1 024 | `src/train.py:TrainConfig` |
| DiT n_heads | 16 | `src/train.py:TrainConfig` |
| DiT n_kv_heads | 8 | `src/train.py:TrainConfig` |
| DiT n_layers | 12 | `src/train.py:TrainConfig` |
| DiT d_ff | 4 096 | `src/train.py:TrainConfig` |
| subset_n | 0 (0 = all songs) | `src/train.py:TrainConfig` |
| target_length | None (random per batch) | `src/train.py:TrainConfig` |
| profile | False | `src/train.py:TrainConfig` |
| profile_steps | 50 | `src/train.py:TrainConfig` |

### 12.4 Sampling

| Parameter | Default | Source |
|---|---|---|
| temperature | 1.0 (0.0 = greedy) | `src/generate.py:sample` |
| top_k | 0 (disabled) | `src/generate.py:sample` |
| top_p | 0.9 (nucleus) | `src/generate.py:sample` |
| rep_penalty | 1.0 (disabled; >1 penalizes repeats) | `src/generate.py:sample` |
| n_q | LM_N_CODEBOOKS (4) | `src/generate.py:generate_audio` |
| use_cache | True (KV-cache) | `src/generate.py:sample` |
| n_decode_codebooks | None (use all) | `src/generate.py:generate_audio` |
| Sampling algorithm | Delay-pattern flat stream → `flat_to_codes` | `src/generate.py:_sample_delay` |
| Legacy fallback | `_sample_single_legacy` / `_sample_two_stage` for old checkpoints | `src/generate.py:sample` |

### 12.5 Latent Autoencoder (Stage C)

| Parameter | Value | Source |
|---|---|---|
| vocab_size | 1 025 | `src/latent_ae.py:LatentAEConfig` |
| n_codebooks | **4** | `src/latent_ae.py:LatentAEConfig` |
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
| latent_dim | **512** (auto-detected from AE checkpoint) | `src/dit.py:DiTConfig` |
| d_model | **1024** (configurable via `--dit_d_model`) | `src/dit.py:DiTConfig` |
| n_heads | **16** (configurable via `--dit_n_heads`) | `src/dit.py:DiTConfig` |
| n_kv_heads | **8** (configurable via `--dit_n_kv_heads`) | `src/dit.py:DiTConfig` — GQA |
| n_layers | **12** (configurable via `--dit_n_layers`) | `src/dit.py:DiTConfig` |
| d_ff | **4 096** (configurable via `--dit_d_ff`) | `src/dit.py:DiTConfig` |
| dropout | **0.05** | `src/dit.py:DiTConfig` |
| max_seq_len | **8 192** | `src/dit.py:DiTConfig` |
| Modulation | AdaLN-zero (DiT-2 style) | `src/dit.py:DiTBlock` |
| Timestep conditioning | Sinusoidal `log(σ)/4` → MLP | `src/dit.py:TimestepEmbedding` |
| Attention | Bidirectional GQA + RoPE (no KV-cache) | `src/dit.py:SelfAttention` |
| Input/output projections | Linear bridging when latent_dim ≠ d_model | `src/dit.py:DiT` |
| **~Parameter count** | **~180-250M** (depends on config) | `DiT.num_params()` |

### 12.7 Diffusion Scheduler

| Parameter | Value | Source |
|---|---|---|
| sigma_min | **0.002** | `src/scheduler.py:karras_sigmas` |
| sigma_max | **80.0** (Karras schedule default) | `src/scheduler.py:karras_sigmas` |
| diff_sigma_max | **10.0** (training default) | `src/train.py:TrainConfig` |
| eval_sigma_max | **2.0** (eval sampling) | `src/train.py:TrainConfig` |
| rho (Karras schedule) | **7.0** | `src/scheduler.py:karras_sigmas` |
| LogNormal loc | **-1.4** | `src/scheduler.py:lognormal_sigma` |
| LogNormal scale | **1.0** | `src/scheduler.py:lognormal_sigma` |
| Min-SNR gamma | **5.0** | `src/scheduler.py:diffusion_loss` |
| sigma_data (EDM) | **1.0** | `src/scheduler.py:edm_precondition` |
| Sampler | DPM++ 2M Karras | `src/scheduler.py:dpmpp_2m_karras` |
| Training noise prior | LogNormal | `src/scheduler.py:lognormal_sigma` |
| n_sample_steps | **30** | `src/train.py:TrainConfig` |

### 12.8 Dataset

| Parameter | Value | Source |
|---|---|---|
| Audio directory | `instrumentals/` | `src/dataset.py:AUDIO_DIR` |
| Cache directory | `data/encoded_cache/` | `src/dataset.py:CACHE_DIR` |
| Cache format | `cache.bin` (int16 memmap) + `cache.index.json` | `src/dataset.py:precompute_cache` |
| Max song length | 600 s | `src/dataset.py:MAX_SECONDS` |
| Min RMS threshold | 0.01 | `src/dataset.py:MIN_RMS` |
| Chunk encoding size | 30 s | `src/dataset.py:CHUNK_SECONDS` |
| LM bandwidth | 6.0 | `src/dataset.py:LM_BANDWIDTH` |
| LM_N_CODEBOOKS | 4 | `src/encode.py` |
| Sample lengths | (600, 750, 1050) frames = 8–14 s | `src/dataset.py:SUPPORTED_LENGTHS` |
| Sampling strategy | RMS²-weighted song selection + random position | `src/dataset.py:AudioCodeDataset` |
| Batch strategy | `UniformLengthBatchSampler` — shared length per batch | `src/dataset.py:UniformLengthBatchSampler` |

---

## 13. Architectural Design Notes

### Strengths

- **MusicGen-style delay pattern.** Single causal LM head approximates the joint codebook distribution exactly, avoiding the approximation error of parallel heads.
- **Small and fast.** ~114M params, 10 layers, fast enough for real-time beam search on a single consumer GPU.
- **Multiple training backends.** AR via delay-pattern LM (single), coarse-to-fine AR (two-stage, legacy), latent autoencoder (AE), and diffusion Transformer (DiT) — all sharing the same DAC tokenizer and data pipeline.
- **Production-style training.** EMA with restored weights, step-based resume (handles `_orig_mod` prefixes), periodic checkpointing + eval + sample generation, CSV logging.
- **Modern GPU path.** GQA + `F.scaled_dot_product_attention` (Flash) + bf16 + `torch.compile`.
- **Sampling correctness.** KV-cache generation produces bit-identical results to re-feeding (verified at T=0).
- **Diffusion in latent space.** DiT operates on compressed latents from the frozen AE, enabling high-quality generation with fewer diffusion steps (DPM++ 2M Karras).
- **Benchmarks for diagnosis.** Single-clip overfit tests and profiling scripts.

### Limitations

- **Unconditional.** No text, genre, tempo, or structure conditioning. Outputs are random draws from the aggregate distribution.
- **Limited dataset diversity.** The model's quality depends on the instrumentals dataset available.
- **Fixed flat sequence length.** Delay-pattern expands sequence by ~4× (from 750 frames to 3012 tokens for 10 s), limiting maximum duration at `max_seq_len=8192` to ~27 s.
- **Untied lm_head.** Weights are untied from token embedding (controlled by `tie_weights` toggle).
- **No objective audio quality metric.** Quality assessed via cross-entropy loss and manual listening only — no FAD, VISQOL, or PESQ.
- **Single-GPU only.** No DDP/FSDP support (by design).
- **Diffusion requires two models.** DiT generation requires both a trained DiT checkpoint and a frozen AE checkpoint, adding complexity to deployment.

---

## 14. File Index

| File | Role |
|---|---|
| `src/encode.py` | Stage A: DAC load/encode/decode/save wrapper |
| `src/augment.py` | Waveform augmentation (pitch shift, time stretch, EQ) |
| `src/delay_pattern.py` | Delay-pattern codebook interleaving (`build_delay_input`, `flat_to_codes`, `build_delay_loss_mask`) |
| `src/model.py` | Stage B: Transformer LM (RMSNorm, RoPE, GQA, SwiGLU, delay-pattern single-token AudioLM), plus legacy `_LegacyParallelAudioLM`, `FineAudioLM`, `CoarseToFineAudioLM` |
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
| `gen_test.py` | Interactive generation test script |
| `architecture.md` | This document |
