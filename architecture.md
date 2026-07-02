# Mini Audio Generation Model — Architecture

> Stage A (frozen DAC tokenizer) + Stage B (parallel-codebook-head Transformer LM).
> Sized for a single consumer GPU (RTX 5080 16 GB / CUDA 12.6).

---

## 1. Executive Summary

This is a faithful miniature reproduction of **Meta's MusicGen-style** unconditional music generation pipeline:

| Stage | Component | Trainable? | What it does |
|---|---|---|---|
| **A** | DAC 24 kHz mono codec | Frozen | Compresses PCM → discrete integer codes via Residual Vector Quantization (RVQ), n_q=4 |
| **B** | GPT‑style Transformer decoder | Trained | Predicts all `n_q` codebooks at each frame simultaneously via parallel LM heads |
| — | DAC decoder | Frozen | Turns predicted codes back into a waveform |

Architecture: **~54M params** (8 layers, d_model=768, 12 heads, GQA 4 kv-heads, SwiGLU, RMSNorm, untied lm_head), bf16 + `torch.compile`.

Improvement over MusicGen's original design: we use **parallel codebook heads** (instead of delay-pattern flattening), keeping sequence length equal to frame count. We also use **DAC** (MIT-licensed, higher fidelity) instead of EnCodec.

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
                                                                           ▼
                                                              ┌─────────────────────┐
                                                              │ reshape [T, n_q]    │
                                                              │ (transposed + squeezed)
                                                              └──────────┬──────────┘
                                                                         │
                                                                         ▼        STAGE B (trained)
                                                              ┌──────────────────────────────────────┐
                                                              │ Transformer LM                        │
                                                              │ AudioLM (8 layers)                    │
                                                              │ d_model=768, 12 heads, GQA 4 kv-heads│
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

### Tensor shapes (10-second clip, n_q=4)

| Step | Shape | dtype | Notes |
|---|---|---|---|
| Raw waveform | `[1, 240000]` | float32 | 10 s × 24 kHz |
| DAC codes | `[1, 4, 750]` | long | `T_frames = ceil(10 * 75) = 750` |
| LM input | `[B, T, 4]` | long | Reshaped codes, no flattening |
| LM logits | `[B, 750, 4, 1025]` | bf16/float32 | Per-frame, per-codebook scores |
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
- 4 codebooks gives ~3.5 kbps (vs 384 kbps raw PCM → ~110× compression).

### 4.3 Compression Ratio

| Metric | Value |
|---|---|
| Raw PCM (16-bit mono 24 kHz) | 384 kbps |
| LM code rate (n_q=4 @ 75 Hz) | ~3.5 kbps |
| **Compression ratio** | **~110× vs waveform** |
| Token reduction | 240 000 samples → 4 × 750 = 3 000 codes for the LM |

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
    n_kv_heads:   int = 4       # GQA — 3:1 KV-head:head ratio
    n_layers:     int = 8
    d_ff:         int = 3072    # SwiGLU hidden = int(2/3 × 3072) ≈ 2048
    dropout:      float = 0.05
    max_seq_len:  int = 8192    # ~10 s (750 frames) + generous margin
    rope_theta:   float = 10000.0
    tie_weights:  bool = False  # lm_head NOT tied to token embedding
```

### 5.2 Parameter Count

| Component | Shape | Params (approx) |
|---|---|---|
| Token embedding | `[1025, 768]` × n_q=4 | 3 148 800 |
| Q projection (×8 layers) | `[768, 768]` × 8 | 4 718 592 |
| KV projection (×8 layers) | `[768, 2×4×64]=[768,512]` × 8 | 3 145 728 |
| Output projection (×8) | `[768, 768]` × 8 | 4 718 592 |
| SwiGLU w1 (×8 layers) | `[768, 2048]` × 8 | 12 582 912 |
| SwiGLU w3 (×8 layers) | `[768, 2048]` × 8 | 12 582 912 |
| SwiGLU w2 (×8 layers) | `[2048, 768]` × 8 | 12 582 912 |
| RMSNorm (×17 = 16 block + 1 final) | `[768]` × 17 | 13 056 |
| lm_head × n_q (untied) | `[768, 1025]` × 4 | 3 148 800 |
| Dropout | — | 0 |
| **Total** | | **~56.5M** |

### 5.3 Component Breakdown

#### Token Embedding
- `nn.Embedding(vocab_size=1025, d_model=768)` — one embedding **per codebook** (4 total).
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
- One `nn.Linear(d_model, vocab_size, bias=False)` per codebook (4 heads).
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

Loss is computed **per codebook** and weighted by `codebook_weights = (1.0, 1.5, 2.0, 2.5)` — higher codebooks get higher weight.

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
3. Encode with **DAC `n_quantizers=4`**: `encode_audio(clip, sr, n_quantizers=4)`.
4. Transpose → `[T_frames, n_q]` int64; save as `.npy` (or `.pt`).
5. If augmentation is enabled, generate augmented copies (pitch shift + time stretch + EQ) using `src/augment.py`.

| Result | Value |
|---|---|
| Cache directory | `data/encoded_cache/` |
| Per-file shape | `[T, 4]` int64 |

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
| Per-clip shape | `[T=750, n_q=4]` int64 |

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
    codebook_weights: tuple = (1.0, 1.5, 2.0, 2.5)
    lr_floor:        float = 0.01     # fraction of peak LR
    mode:            str   = "single"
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
    # tokens: [B, T, n_q]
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
2. Build AudioLM(ModelConfig()) → send to GPU.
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

```python
{
    "model":     raw_model_state_dict,    # possibly _orig_mod. prefix
    "step":      int,
    "val_loss":  float,
    "config":    TrainConfig instance,
    "ema_model": ema_state_dict,          # present if use_ema=True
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
sample(model, n_frames, n_q=4,
       temperature=1.0,   # 0.0 = greedy argmax
       top_k=0,           # 0 = disabled
       top_p=0.9,         # nucleus sampling
       device=auto,
       use_cache=True) → Tensor[n_frames, n_q]
```

### 8.3 End-to-End Generation Pipeline

```python
def generate_audio(model, seconds=10.0, n_q=4,
                   temperature=1.0, top_k=0, top_p=0.9,
                   device=auto, use_cache=True) → Tensor[1, T]:

    n_frames = int(seconds * 75)              # 10 s → 750
    codes    = sample(model, n_frames, ...)   # [n_frames, n_q]
    wav      = decode_audio(codes.permute(1,0).unsqueeze(0))  # [1, n_q, T] → [1, 240000]

    return wav
```

### 8.4 Context Limits

At `max_seq_len = 8192` and `n_q = 4`:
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
| Sampling settings | Seconds (1–30), Temperature (0–2), Top-p (0–1), Top-k (0–1024), Seed |
| Device | Radio: auto / cuda / cpu |
| Output | `gr.Audio` player + Save path + Save button |

### 9.2 Inference Engine (`src/gui/inference.py`)

- **Checkpoint loading:** unpickle bootstrap (`add_safe_globals` for `TrainConfig`), builds `AudioLM(ModelConfig())`.
- **EMA toggle:** loads `ckpt["ema_model"]` when `use_ema=True`; else loads raw `model`. Strips `_orig_mod.` prefix.
- **Model cache:** Non-EMA models are cached by file path to avoid repeated disk reads.
- **Bounds check:** `n_tokens > model.config.max_seq_len` raises `ValueError`.

---

## 10. Benchmarks

**Implementation:** `bench/`

| Script | Purpose |
|---|---|
| `bench_batch_sweep.py` | GPU occupancy: times fwd-loss-bwd at various batch sizes to find SM saturation point. |
| `bench_gpu_vs_overhead.py` | Bottleneck diagnosis: distinguishes GPU-compute-bound vs CPU-overhead-bound training. |
| `bench/overfit.py` | Single-clip sanity: verifies LM can memorize one clip and reconstruct with primed generation. |

---

## 11. Test Coverage

| Test file | What it validates |
|---|---|
| `tests/test_roundtrip.py` | DAC encode/decode/save round-trip; codes ∈ [0, 1023]; recon length ratio ∈ [0.93, 1.07] |
| `tests/test_delay_pattern.py` | (Legacy) `apply ∘ revert = identity` for delay pattern — not in training path |
| `tests/test_dataset.py` | Multi-clip generation; short-song padding; too-short skip; cache integrity |
| `tests/test_model.py` | Param count ∈ [25M, 100M]; forward shape `[B, T, n_q, 1025]`; causality; loss is finite |
| `tests/test_train.py` | Smoke train (5 steps) produces checkpoint + CSV; resume correctness |
| `tests/test_generate.py` | `sample(T=0)` cache vs no-cache identical; returned shape `[n_frames, n_q]` |
| `tests/test_overfit.py` | Overfit loss decreases ≥10×; primed greedy match > 70%; KV-cache equivalence |
| `tests/test_gui.py` | Checkpoint load/save; missing-key error; generation smoke; too-long raises `ValueError` |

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

### 12.2 Stage B — Transformer LM

| Parameter | Value | Source |
|---|---|---|
| vocab_size | 1 025 | `src/model.py:ModelConfig` |
| n_codebooks | **4** | `src/model.py:ModelConfig` |
| d_model | **768** | `src/model.py:ModelConfig` |
| n_heads | **12** | `src/model.py:ModelConfig` |
| n_kv_heads | **4** | `src/model.py:ModelConfig` — GQA |
| head_dim | **64** | d_model ÷ n_heads |
| n_layers | **8** | `src/model.py:ModelConfig` |
| d_ff | **3 072** | `src/model.py:ModelConfig` (SwiGLU hidden = 2 048) |
| dropout | **0.05** | `src/model.py:ModelConfig` |
| max_seq_len | **8 192** | `src/model.py:ModelConfig` |
| rope_theta | 10 000.0 | `src/model.py:ModelConfig` |
| Activation | SwiGLU (`F.silu` gated) | `src/model.py:FeedForward` |
| Normalization | Pre-RMSNorm | `src/model.py:TransformerBlock` |
| Attention | `F.scaled_dot_product_attention` (Flash) | `src/model.py:CausalSelfAttention` |
| RoPE application | q and k only, GPT-NeoX interleave | `src/model.py:RotaryEmbedding` |
| lm_head weight tie | **No** (untied) | `src/model.py:AudioLM` |
| Codebook heads | 4 separate `nn.Linear`, per-codebook conditioning via `code_cond_emb` | `src/model.py:AudioLM._ar_heads` |
| Codebook weight loss | (1.0, 1.5, 2.0, 2.5) | `src/train.py:TrainConfig` |
| Label smoothing | **0.05** | `src/train.py:TrainConfig` |
| **~Parameter count** | **~54-57M** | `AudioLM.num_params()` |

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
| n_q | LM_N_CODEBOOKS (4) | `src/generate.py:generate_audio` |
| use_cache | True (KV-cache) | `src/generate.py:sample` |

### 12.5 Dataset

| Parameter | Value | Source |
|---|---|---|
| CLIP_SECONDS | 10.0 | `src/dataset.py` |
| CLIP_SAMPLES | 240 000 | `src/dataset.py` |
| MAX_CLIPS (per song cap) | 128 | `src/dataset.py` |
| LM_N_CODEBOOKS | 4 | `src/encode.py` |

---

## 13. Architectural Design Notes

### Strengths

- **Modern MusicGen-inspired design.** Parallel codebook heads, shared vocabulary, RoPE, pre-RMSNorm, GQA, SwiGLU, and DAC integration.
- **Efficient sequence length.** Parallel heads keep sequence length = frame count (750 for 10 s), unlike delay-pattern's n_q× expansion.
- **Production-style training.** EMA with restored weights, step-based resume (handles `_orig_mod` prefixes), periodic checkpointing + eval + sample generation, CSV logging.
- **Modern GPU path.** GQA + `F.scaled_dot_product_attention` (Flash) + bf16 + `torch.compile`.
- **Sampling correctness.** KV-cache generation produces bit-identical results to re-feeding (verified at T=0).
- **Benchmarks for diagnosis.** GPU-occupancy and overhead-vs-compute profiling scripts.

### Limitations

- **Unconditional.** No text, genre, tempo, or structure conditioning. Outputs are random draws from the aggregate distribution.
- **Limited dataset diversity.** The model's quality depends on the instrumentals dataset available.
- **Untied lm_head.** Weights are untied from token embedding (controlled by `tie_weights` toggle).
- **No objective audio quality metric.** Quality assessed via cross-entropy loss and manual listening only — no FAD, VISQOL, or PESQ.
- **Single-GPU only.** No DDP/FSDP support (by design).
- **Delay-pattern code is legacy.** `src/delay_pattern.py` exists but is not used in the training or generation path. Imported only for tools/round-trip scripts.

---

## 14. File Index

| File | Role |
|---|---|
| `src/encode.py` | Stage A: DAC load/encode/decode/save wrapper |
| `src/augment.py` | Waveform augmentation (pitch shift, time stretch, EQ) |
| `src/delay_pattern.py` | Legacy delay-pattern functions (not in training/generation path) |
| `src/model.py` | Stage B: Transformer LM (RMSNorm, RoPE, GQA attention, SwiGLU FFN, parallel codebook heads) |
| `src/dataset.py` | AudioCodeDataset: precompute cache + in-memory raw codes + collate |
| `src/train.py` | Training loop: AdamW, cosine LR, EMA, compile, resume, checkpointing |
| `src/generate.py` | Autoregressive sampling + DAC decode to waveform |
| `src/gui/app.py` | Gradio UI layout + callbacks |
| `src/gui/inference.py` | Checkpoint loading, model cache, generation dispatch |
| `src/gui/audio_io.py` | tensor↔numpy + save_wav helpers |
| `architecture.md` | This document |
