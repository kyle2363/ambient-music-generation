# Mini Audio Generation Model — Architecture Overview

> Technical deep-dive for assessing generation performance. Covers Stage A
> (frozen tokenizer) and Stage B (Transformer LM). Architecture only; no
> training‑state or quality prognosis.
>
> Companion to `architecture.md` (Phase 0 design doc — Stage A only).

---

## 1. Executive Summary

This is a faithful miniature reproduction of **Meta's MusicGen‑small** built for
a single consumer GPU (target: RTX 5080 16 GB, Blackwell). It is a two‑stage
**unconditional** music generation pipeline:

| Stage | Component | Trainable? | What it does |
|---|---|---|---|
| **A** | EnCodec 24 kHz mono codec | Frozen | Compresses PCM → discrete integer codes via Residual Vector Quantization (RVQ) |
| **B** | GPT‑style Transformer decoder | Trained | Autoregressively predicts the next code token from the flat interleaved codebook stream |
| — | EnCodec decoder | Frozen | Turns predicted codes back into a waveform |

**~50M parameters**, trained with bf16 precision + `torch.compile` on one GPU.
Generation is unconditional — no text, genre, or structural conditioning.

The pipeline mimics every major MusicGen design decision: delay‑pattern
flattening, shared vocabulary across codebooks, RoPE, pre‑LayerNorm, and KV‑cache
autoregressive sampling.

---

## 2. Pipeline & Data‑flow Diagram

```
                                                                 STAGE A (frozen)
┌──────────┐    load_audio()     ┌─────────────┐    encode()      ┌─────────────────────┐
│  .wav    │ ──────────────────► │ waveform     │ ──────────────► │ codes               │
│  .mp3    │   24 kHz mono       │ [1, T] f32   │   EnCodec enc   │ [1, n_q, T_frames]  │
│  .flac   │                     │ T = 240k     │   n_q=4, BW=3.0 │ dtype=long          │
└──────────┘                     └─────────────┘                  └──────────┬──────────┘
                                                                             │
                           ┌─────────────────────────────────────────────────┘
                           ▼
              ┌─────────────────────────┐
              │ apply_delay_pattern()   │   shift codebook k right by k
              │ [n_q, T] → [n_q, T+n_q-1]
              └────────────┬────────────┘
                           ▼
              ┌─────────────────────────┐
              │ flatten_delayed()       │   column‑major interleave
              │ [n_q, T'] → [T' * n_q]  │   (Strategy A — MusicGen style)
              └────────────┬────────────┘
                           ▼
              ┌─────────────────────────┐
              │ prepend BOS token       │   token id = 1024 (= CODEBOOK_SIZE)
              │ [1 + T' * n_q]          │
              └────────────┬────────────┘
                           │
                           ▼                  STAGE B (trained)
              ┌─────────────────────────┐
              │ Transformer LM          │
              │ AudioLM (8 layers)      │   autoregressive next‑token prediction
              │ d_model=512, heads=8    │   vocabulary size = 1025
              └────────────┬────────────┘
                           ▼
              ┌─────────────────────────┐
              │ unflatten_delayed()     │   inverse flatten
              │ → [n_q, T']             │
              └────────────┬────────────┘
                           ▼
              ┌─────────────────────────┐
              │ revert_delay_pattern()  │   un‑shift codes
              │ → [n_q, T_frames]       │
              └────────────┬────────────┘
                           ▼
              ┌─────────────────────────┐
              │ decode_audio()          │   EnCodec decoder
              │ → waveform [1, T]       │
              └─────────────────────────┘
```

### Tensor shapes at each step (10‑second clip, n_q=4)

| Step | Shape | dtype | Notes |
|---|---|---|---|
| Raw waveform | `[1, 240000]` | float32 | 10 s × 24 kHz |
| EnCodec codes | `[1, 4, 750]` | long | `T_frames = ceil(10 * 75) = 750` |
| After delay | `[4, 753]` | long | `T' = T_frames + n_q - 1 = 750 + 3` |
| Flattened | `[3012]` | long | `T' * n_q = 753 * 4` |
| + BOS token | `[3013]` | long | Prepend id 1024 |
| LM logits | `[1, 3013, 1025]` | bf16/float32 | Per‑position vocabulary scores |
| Decoded waveform | `[1, 240000]` | float32 | Round‑trip output |

---

## 3. Stage A — EnCodec Tokenizer (Frozen)

**Implementation:** `src/encode.py`

### 3.1 Codec Configuration

| Setting | Value |
|---|---|
| Model | `EncodecModel.encodec_model_24khz()` |
| Sample rate | 24 000 Hz |
| Channels | Mono (mean‑mix left/right) |
| Frame stride | 320 samples |
| **Frame rate** | **75 Hz** (24 000 ÷ 320) |
| Codebook entries | 1 024 per codebook (vocab id ∈ [0, 1023]) |
| Bandwidth (QA mode) | 6.0 kbps → n_q = 8 codebooks |
| **Bandwidth (LM mode)** | **3.0 kbps → n_q = 4 codebooks** |

### 3.2 Residual Vector Quantization (RVQ)

For each encoder frame, RVQ iteratively quantizes the residual:

```
code[0] = argmin_c ||z - C0[c]||          ← coarse (bulk of energy)
code[1] = argmin_c ||(z - C0[c0]) - C1[c]|| ← refine residual
... repeat for each codebook k = 0 .. n_q-1
```

- Codebook 0 carries the most perceptual energy (rough shape).
- Higher codebooks refine finer detail (timbre, transients).
- At n_q=4, the top four codebooks are used; the other four (noisiest and
  hardest for the LM to predict) are dropped. This matches MusicGen‑small.

### 3.3 Compression Ratio

| Metric | Value |
|---|---|
| Raw PCM (16‑bit mono 24 kHz) | 384 kbps |
| LM bandwidth (n_q=4) | 3.0 kbps |
| **Compression ratio** | **~128× vs waveform** |
| Token reduction | 240 000 samples → 3 012 codes → **~80× fewer steps** for the LM |

### 3.4 API Surface

| Function | Signature | Purpose |
|---|---|---|
| `load_audio` | `(path, sr=24000, mono=True) → (Tensor[1,T], int)` | Load any format, resample, normalize |
| `encode_audio` | `(wav, sr, device, bw=6.0) → Tensor[1, n_q, T_frames]` | EnCodec encode via `_get_model()` |
| `decode_audio` | `(codes, sr=24000, device) → Tensor[1, T]` | EnCodec decode with `scale=None` |
| `save_audio` | `(wav, path, sr=24000)` | Write float32 PCM to `.wav` via `soundfile` |
| `_get_model` | `(device) → nn.Module` | Lazy‑load + cache one EnCodecModel per device |

### 3.5 License Caveat

EnCodec **code is MIT**, but **pretrained weights are CC‑BY‑NC 4.0** —
research and learning use only. Commercial generation requires a different
tokenizer or a license from Meta.

---

## 4. Stage B — Transformer Language Model

**Implementation:** `src/model.py`

### 4.1 ModelConfig (full hyperparameters)

```python
@dataclass
class ModelConfig:
    vocab_size:   int = 1025    # 1024 codes + 1 BOS/PAD token
    n_codebooks:  int = 4       # matches EnCodec LM bandwidth (3 kbps)
    d_model:      int = 512
    n_heads:      int = 8       # head_dim = 64
    d_ff:         int = 2048    # 4× d_model
    dropout:      float = 0.1
    max_seq_len:  int = 4096    # allows ~13.5 s at n_q=4
    rope_theta:   float = 10000.0
```

### 4.2 Parameter Count

| Component | Shape | Params (approx) |
|---|---|---|
| Token embedding | `[1025, 512]` | 524 800 |
| QKV projection (×8 layers) | `[512, 1536]` × 8 | 6 291 456 |
| Output projection (×8) | `[512, 512]` × 8 | 2 097 152 |
| Feed-forward FC1 (×8) | `[512, 2048]` × 8 | 8 388 608 |
| Feed-forward FC2 (×8) | `[2048, 512]` × 8 | 8 388 608 |
| LayerNorm (×17 = 16 block LN + 1 final) | `[512]` × 2 × 17 | 17 408 |
| lm_head | `[512, 1025]` (untied, no bias) | 524 800 |
| Dropout | — | 0 |
| **Total** | | **~50.2M** |

### 4.3 Component Breakdown

#### Token Embedding
- `nn.Embedding(vocab_size=1025, d_model=512)`.
- Token ids: 0–1023 = EnCodec codes; **1024 = BOS and PAD** (shared special token).

#### Rotary Positional Embedding (RoPE)
- `RotaryEmbedding(dim=head_dim=64, theta=10000.0, max_seq_len=4096)`.
- Precomputes `cos_cached`, `sin_cached` buffers of shape `[4096, 32]`.
- Applied to **query and key only** in `CausalSelfAttention`, GPT‑NeoX‑style
  interleaved half‑rotation:
  ```
  out[..., 0::2] = x1*cos - x2*sin
  out[..., 1::2] = x1*sin + x2*cos
  ```
- RoPE enables clip‑length changes without retraining positional embeddings.

#### CausalSelfAttention
- **Fused QKV** projection: `nn.Linear(d_model, 3 * d_model, bias=False)`.
- Reshapes `[B, T, 3*d]` → `[B, n_heads, T, 3*head_dim]`, splits into q, k, v.
- Applies RoPE to q and k.
- Attention via **`F.scaled_dot_product_attention`** (Flash Attention path):
  - Full forward: `is_causal=True`.
  - KV‑cache path: concatenates past `(k, v)` with current, `is_causal=False`.
- Separate `attn_drop` and `resid_drop` `nn.Dropout` layers.
- Effective dropout_p = `self.attn_drop.p` if training, else `0.0`.

#### FeedForward
- 2‑layer MLP: `Linear(d_model, d_ff) → GELU → Dropout → Linear(d_ff, d_model) → Dropout`.
- `d_ff = 2048` (4× expansion).

#### TransformerBlock
- **Pre‑LayerNorm** residual: `x = x + attn(ln1(x))` → `x = x + ff(ln2(x))`.
- Pre‑LN chosen for training stability with small models trained from scratch.

#### lm_head
- `nn.Linear(d_model, vocab_size, bias=False)`.
- **Weights not tied** to the token embedding (a comment in code suggests
  trying tied weights as a future experiment).

### 4.4 Forward Pass (AudioLM.forward)

```python
def forward(tokens, past_kvs=None):
    # tokens: [B, T] long
    # past_kvs: optional list of per‑block (k, v) tuples for KV‑cache

    if past_kvs is None:
        # Full forward
        cos, sin = rope(T)                 # slice to seq_len
        x = drop(token_emb(tokens))
        for block in blocks:               # 8 × TransformerBlock, collect KV
            x = block(x, cos, sin)
        logits = lm_head(ln_f(x))          # [B, T, vocab_size]
        return logits

    else:
        # KV‑cache path: process only new tokens
        past_len = past_kvs[0][0].size(2)  # existing KV length
        cos, sin = rope(past_len : past_len + T_new)
        x = drop(token_emb(tokens))
        present_kvs = []
        for i, block in enumerate(blocks):
            x, kv = block(x, cos, sin, past_kvs[i])
            present_kvs.append(kv)
        logits = lm_head(ln_f(x))
        return logits, present_kvs
```

### 4.5 Loss Function

```python
def lm_loss(logits, targets, ignore_index=-100):
    # CE with label_smoothing=0.1 baked in
    return F.cross_entropy(
        logits.transpose(1, 2),   # [B, V, T] for CE
        targets,                   # [B, T]
        ignore_index=ignore_index,
        label_smoothing=0.1
    )
```

The caller is responsible for shifting `logits[:, :-1, :]` vs
`targets[:, 1:]` — this is **not done inside `lm_loss`**.

---

## 5. Delay Pattern & Token Layout

**Implementation:** `src/delay_pattern.py`

### 5.1 Why a delay pattern?

EnCodec produces `n_q` codes per timestep. A naive flatten would interleave
them trivially, but Meta found that a staggered (delayed) arrangement better
captures codebook hierarchies and improves prediction quality. MusicGen uses it.

### 5.2 Strategy A — Column‑Major Interleave (the chosen approach)

Imagine 3 codebooks (n_q=3) over 5 frames:

```
Timestep:  0    1    2    3    4
─────────────────────────────────
CB 0:    c00  c01  c02  c03  c04      (no shift)
CB 1:    --   c10  c11  c12  c13      (shift right by 1)
CB 2:    --   --   c20  c21  c22      (shift right by 2)
```

**Flatten column‑by‑column** (read down each column, left to right):

```
c00  c10  c20  c01  c11  c21  c02  c12  c22  c03  c13  c23  c04  c14  c24
```

The model predicts all n_q codes per timestep. Vocabulary is shared across
codebooks (all use id range [0, 1023]), and the model implicitly learns
codebook identity from **position modulo n_q**.

### 5.3 Functions

| Function | Input | Output | Purpose |
|---|---|---|---|
| `apply_delay_pattern(codes, pad_value=0)` | `[n_q, T]` | `[n_q, T + n_q - 1]` | Pad‑shift each codebook right by its index |
| `revert_delay_pattern(delayed, T)` | `[n_q, T + n_q - 1]` | `[n_q, T]` | Inverse: slice out the valid region per codebook |
| `flatten_delayed(delayed)` | `[n_q, T']` | `[T' * n_q]` | Transpose then reshape → column‑major flat stream |
| `unflatten_delayed(flat, n_q)` | `[T' * n_q]` | `[n_q, T']` | Exact inverse of flatten |

### 5.4 Concrete Sequence Lengths (n_q=4)

| Clip length | Frames | Delayed T' | Flat tokens | +BOS | Notes |
|---|---|---|---|---|---|
| 5 s | 375 | 378 | 1 512 | 1 513 | |
| **10 s** | **750** | **753** | **3 012** | **3 013** | **Target sequence** |
| 13 s | 975 | 978 | 3 912 | 3 913 | Near max_seq_len=4096 |
| 30 s | 2 250 | 2 253 | 9 012 | 9 013 | Needs chunked attention; exceeds default config |

---

## 6. Data Pipeline

**Implementation:** `src/dataset.py`

### 6.1 Source Audio

| Property | Value |
|---|---|
| Directory | `instrumentals/` |
| Genres | chill (69), dub (31), house (75), trap/dnb/other (35) |
| **Total tracks** | **210** |
| Formats | `.mp3` (primary), `.wav`, `.flac`, `.ogg` |

### 6.2 Precompute Cache (`precompute_cache()`)

For each track:

1. Load and resample to 24 kHz mono.
2. Generate `CLIPS_PER_SONG = 8` evenly‑spaced 10‑second offsets via `torch.linspace`.
3. For each offset: slice `CLIP_SECONDS = 10.0` s (240 000 samples); skip if < 5 s.
4. Encode with **LM_BANDWIDTH = 3.0 kbps → n_q = 4**: `encode_audio(clip, sr, bandwidth=3.0)`.
5. Squeeze batch dim → `[n_q, T_frames]` int64; save as `{md5_hash[:16]}_c{idx:02d}.pt`.

| Result | Value |
|---|---|
| Cache directory | `data/encoded_cache/` |
| **Cached files** | **1 680** (= 210 × 8) |
| Per‑file shape | `[4, ~753]` int64 |
| Per‑file size | ~24 KB |

Edge cases:
- Tracks **5–10 s**: padded with zeros to one clip.
- Tracks **< 5 s**: skipped entirely.

### 6.3 AudioCodeDataset (in‑memory)

At construction time, the dataset:

1. Reads all `.pt` files from `CACHE_DIR`.
2. Splits: last `val_size` files → validation; remainder → training.
3. **Applies delay‑pattern + flatten once** to every code tensor in memory:
   ```python
   delayed = apply_delay_pattern(codes, pad_value=0)
   flat = flatten_delayed(delayed)
   flat_with_bos = torch.cat([torch.tensor([CODEBOOK_SIZE]), flat])
   ```
4. Stores only `self.flats` (list of `Tensor[flat_len]`), discards raw codes.

| Property | Value |
|---|---|
| Train/val split | Last `val_size=12` cached clips held out |
| In‑memory per‑clip | `[3013]` int64 tensor (~24 KB) |
| Total memory footprint | ~40 MB (1 680 × 24 KB) |

### 6.4 Collate Function

```python
def collate_fn(batch, pad_token=1024):
    # Pads to max length in batch with CODEBOOK_SIZE (1024)
    # Returns (tokens [B, T_max], mask [B, T_max] bool)
```

- `mask[i, j] = True` at real token positions, `False` at padding positions.
- Training loss ignores padded positions via `ignore_index=pad_token`.

---

## 7. Training Loop

**Implementation:** `src/train.py`

### 7.1 TrainConfig

```python
@dataclass
class TrainConfig:
    batch_size:    int   = 16       # ⚠️ CLI default: 8
    grad_accum:    int   = 2        # ⚠️ CLI default: 4
    lr:            float = 3e-4
    weight_decay:  float = 0.1
    warmup_steps:  int   = 2000
    max_steps:     int   = 50000
    eval_every:    int   = 1000
    save_every:    int   = 5000
    out_dir:       str   = "checkpoints"
    bf16:          bool  = True
    label_smooth:  float = 0.1
    seed:          int   = 42
    val_size:      int   = 12
    ema_decay:     float = 0.999
    use_ema:       bool  = True
    eval_generate: bool  = True
    eval_seconds:  float = 3.0
    log_csv:       str   = "checkpoints/training_log.csv"
    resume:        str   = None
```

> ⚠️ **Noted discrepancy:** `TrainConfig` defaults `batch_size=16, grad_accum=2`
> (effective 32), but the `_cli()` argparse sets `--batch_size 8, --grad_accum 4`
> (effective 32). Bench scripts use batch 8 + accum 2 (effective 16). The
> architecture is invariant to this setting; the user chooses at launch.

### 7.2 Optimizer & Schedule

| Setting | Value |
|---|---|
| Optimizer | **AdamW**, betas = `(0.9, 0.95)` |
| Weight decay | 0.1 |
| Peak learning rate | 3e‑4 |
| Warmup | Linear 0 → lr over 2 000 steps |
| Decay schedule | **Cosine** from lr → `lr * 0.1` over remaining steps |
| Floor | `lr * 0.1` after `max_steps` (does not go to zero) |
| Gradient clipping | `max_norm = 1.0` (applied before optimizer step) |

### 7.3 Training Step (`train_step`)

```python
def train_step(model, tokens, mask, pad_token, label_smooth):
    logits = model(tokens)[:, :-1, :]           # shift left for next‑token
    targets = tokens[:, 1:]
    targets = targets.masked_fill(~mask[:, 1:], pad_token)  # ignore padding
    loss = F.cross_entropy(
        logits.transpose(1, 2), targets,
        ignore_index=pad_token,
        label_smoothing=label_smooth
    )
    return loss
```

### 7.4 Main Loop (`train`)

```
1. Seed RNG (42).
2. Build AudioLM(ModelConfig()) → send to GPU.
3. [Resume] Load checkpoint, handle _orig_mod prefix from compiled models,
   restore EMA weights, restore optimizer LR.
4. torch.compile(raw_model, mode="default") on CUDA.
   (Explicit "default" instead of "reduce-overhead" avoids CUDA‑graph
   shape‑sensitive captures that break on variable sequences or BOS‑prepend.)
5. Dataset → train/val split → DataLoader (num_workers=0, drop_last=True for train).
6. AdamW(..., betas=(0.9, 0.95), weight_decay=0.1)
7. EMA model: clone of raw_model, updated via ema_p *= 0.999; ema_p += model_p * (1 - 0.999)

8. For each optimizer step:
   a. Loop over grad_accum micro‑batches:
      - torch.compiler.cudagraph_mark_step_begin()     (future‑proofing)
      - with torch.autocast("cuda", dtype=bfloat16):
          loss = train_step(...)
      - (loss / grad_accum).backward()
      - running_loss += loss.detach()  ← on‑device, only .item() once per step
   b. clip_grad_norm_(max_norm=1.0)
   c. Update LR via get_lr(step)
   d. optimizer.step(); optimizer.zero_grad(set_to_none=True)
   e. EMA update: raw → EMA

9. Every eval_every steps:
   - Compute val loss with EMA model (no label smoothing on val).
   - If eval_generate: call generate_audio(eval_model, seconds=3.0) →
     save to checkpoints/samples/step{step}.wav.
   - If val_loss < best_val_loss: save lm_best.pt (model + EMA + config).

10. Every save_every steps:
    - Save lm_step{step}.pt (model + EMA + config).

11. Log step, train_loss, lr, val_loss to CSV every 100 steps.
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

Resume handles `_orig_mod.` prefix stripping and restores both raw and EMA
state. Trainer default `weights_only=False` with `add_safe_globals` for
`TrainConfig`.

---

## 8. Sampling / Generation

**Implementation:** `src/generate.py`

### 8.1 Sampling Modes

| Mode | How | When |
|---|---|---|
| **KV‑cache** (default, `use_cache=True`) | Feed one token per step, cache past K/V. O(n²) attention but O(n) feed‑forward. | Fast for long generations. |
| **Re‑feed** (`use_cache=False`) | Re‑feed the full growing sequence each step. O(n²) everything. | Testing / debugging only. |

Cache and non‑cache produce **exact identical outputs** at temperature=0
(verified by `tests/test_generate.py` and `tests/test_overfit.py`).

### 8.2 Decoding Parameters

```python
sample(model, n_tokens, n_q=4,
       temperature=1.0,   # 0.0 = greedy argmax
       top_k=0,           # 0 = disabled
       top_p=0.9,         # nucleus sampling
       device=auto,
       use_cache=True) → Tensor[n_tokens]
```

Workflow per step:
1. `logits = model(tokens, past_kvs)[:, -1, :]` (last position only with cache).
2. `apply_temperature(logits, T)`: divide by T; if T==0, skip stochastic steps.
3. `apply_top_k(logits, k)`: keep largest k logits, set rest to -inf.
4. `apply_top_p(logits, p)`: softmax → sort → cumulative threshold, always keep best token.
5. If temperature==0: `argmax`. Otherwise: `F.softmax → torch.multinomial`.

### 8.3 End‑to‑End Generation Pipeline

```python
def generate_audio(model, seconds=10.0, n_q=4,
                   temperature=1.0, top_k=0, top_p=0.9,
                   device=auto, use_cache=True) → Tensor[1, T]:

    n_frames  = int(seconds * 75)              # 10 s → 750
    n_tokens  = (n_frames + n_q - 1) * n_q     # 3012 tokens to sample

    flat      = sample(model, n_tokens, ...)    # autoregressive sampling
    delayed   = unflatten_delayed(flat, n_q)    # [n_q, 753]
    codes     = revert_delay_pattern(delayed, n_frames)  # [n_q, 750]
    wav       = decode_audio(codes.unsqueeze(0))          # [1, 240000]

    return wav
```

### 8.4 Context Limits

At `max_seq_len = 4096` and `n_q = 4`:
- Maximum frames: `floor(4096 / 4) - (n_q - 1) = 1024 - 3 = 1021`
- Maximum duration: `1021 ÷ 75 ≈ 13.6 seconds`

The GUI enforces this bound and raises `ValueError` on overlong requests.

---

## 9. GUI Surface

**Implementation:** `src/gui/` (Gradio 6.x)

A small optional web UI for interactive generation. Run via `python -m src.gui`.

### 9.1 Layout

| Panel | Controls |
|---|---|
| Checkpoint selector | Dropdown (refreshable from `checkpoints/` dir) + custom path textbox |
| Sampling settings | Seconds (1–30), Temperature (0–2), Top‑p (0–1), Top‑k (0–1024), Seed |
| Device | Radio: auto / cuda / cpu |
| Output | `gr.Audio` player + Save path + Save button |

### 9.2 Inference Engine (`src/gui/inference.py`)

- **Checkpoint loading:** unpickle bootstrap (`add_safe_globals` for
  `TrainConfig`), builds `AudioLM(ModelConfig())` (always default config,
  ignores `ckpt["config"]` — safe since all checkpoints share the same
  config).
- **EMA toggle:** loads `ckpt["ema_model"]` when `use_ema=True` and key
  present; else loads raw `model`. Strips `_orig_mod.` prefix.
- **Model cache:** Non‑EMA models are cached by file path to avoid
  repeated disk reads.
- **Bounds check:** `n_tokens > model.config.max_seq_len` raises
  `ValueError("Requested X tokens exceeds model context of 4096...")`.

### 9.3 Architecture Note: Config Stored vs Used

`load_checkpoint` **always** constructs `AudioLM(ModelConfig())` — the default
50M‑param model — regardless of what `ckpt["config"]` says. This is fine as
long as all checkpoints are trained with the same `ModelConfig()`. If the
model architecture evolves (e.g., more layers, different head count), the
GUI's load path would need updating to read hyperparameters from the stored
config.

---

## 10. Benchmarks & Performance Characteristics

**Implementation:** `bench/`

### 10.1 `bench_batch_sweep.py` — GPU Occupancy

- **Purpose:** Determine whether the 60‑SM RTX 5080 (Laptop GPU) is starved at
  training batch sizes.
- **Method:** Times a full fwd‑loss‑bwd pass at `T = 3 012` (10‑s target
  sequence) across `B ∈ [8, 10, 12, 14]`, CUDA‑event‑timed, with TF32 enabled.
- **Output:** Table of `ms/step`, `tok/s`, `ms/tok`, `speedup vs B=8`, `VRAM (MB)`.
- **Expectation:** Larger batches → super‑linear throughput due to higher SM
  occupancy, up to the VRAM ceiling.

### 10.2 `bench_gpu_vs_overhead.py` — Bottleneck Diagnosis

- **Purpose:** Distinguish GPU‑compute‑bound vs CPU‑overhead‑bound training.
- **Method:** At `B=8, T=3 012`:
  1. Pure fwd+bwd, CUDA event‑timed (GPU only).
  2. Same workload, Python wall‑clock timed.
  3. Full train step: fwd+bwd + `clip_grad_norm_(1.0)` + `optim.step()` + `zero_grad()`.
- **Decision rules:**
  - `Wall / GPU < 1.15` → GPU‑COMPUTE BOUND
  - `1.15 ≤ Wall / GPU < 1.5` → MILDLY OVERHEAD BOUND
  - `Wall / GPU ≥ 1.5` → OVERHEAD BOUND
- **Implication for generation:** A small 50M‑param model on a fast GPU is
  often overhead‑bound; increasing batch size or reducing dispatch overhead
  (`torch.compile`, fewer but larger micro‑batches) improves throughput.

### 10.3 `bench/overfit.py` — Single‑Clip Sanity

- **Purpose:** Verify the LM can memorize a single clip and reconstruct it
  with primed generation. Not a performance benchmark per se, but validates
  that the architecture is capable of convergence on trivial data.
- **Method:** Train to near‑zero loss on one cached clip; test primed greedy
  generation (prefix → predict suffix) with KV‑cache equivalence check.
- Assertions: `final_loss < 0.1`, `pct_correct > 90%`, `cache == no_cache`.

---

## 11. Test Coverage Matrix

Tests verify correctness of architecture, not generation quality.

| Test file | What it validates |
|---|---|
| `tests/test_roundtrip.py` | EnCodec encode/decode/save round‑trip on synthetic tones; codes ∈ [0, 1023]; recon length ratio ∈ [0.93, 1.07] |
| `tests/test_delay_pattern.py` | `apply ∘ revert = identity`; `flatten ∘ unflatten = identity`; flat length = `n_q * T` |
| `tests/test_dataset.py` | Multi‑clip generation per song; short‑song padding; too‑short‑song skip; cache file count |
| `tests/test_model.py` | Param count ∈ [25M, 100M]; forward shape `[B, T, 1025]`; **causality** (prefix logits match full forward over shared range with max diff < 1e‑4); loss is finite scalar |
| `tests/test_train.py` | Smoke train (5 steps, 64‑dim tiny model) produces checkpoint + CSV; resume‑from‑checkpoint correctness |
| `tests/test_generate.py` | `sample(T=0)` cache vs no‑cache identical; returned shape `(n_tokens,)` long |
| `tests/test_overfit.py` | Overfit loss decreases ≥10× from initial; primed greedy match > 70%; KV‑cache equivalence; generation shape; history size |
| `tests/test_gui.py` | Checkpoint load/save round‑trip; missing‑key error; generation smoke; too‑long raises `ValueError`; `save_wav` round‑trip; checkpoint glob |

---

## 12. Full Hyperparameter Reference

### 12.1 Stage A — EnCodec (Frozen)

| Parameter | Value | Source |
|---|---|---|
| Model | `EncodecModel.encodec_model_24khz()` | `src/encode.py:_get_model` |
| Sample rate | 24 000 Hz | `src/encode.py:SAMPLE_RATE` |
| Channels | Mono | `src/encode.py:MONO` |
| Frame stride | 320 samples | EnCodec fixed |
| Frame rate | 75 Hz | `24 000 ÷ 320` |
| Codebook entries | 1 024 | EnCodec fixed |
| n_q (QA / round‑trip) | 8 (6.0 kbps) | `src/encode.py:TARGET_BANDWIDTH` |
| **n_q (LM)** | **4 (3.0 kbps)** | `src/encode.py:LM_N_CODEBOOKS` |
| Vocab id range | 0 – 1 023 | EnCodec fixed |
| BOS / PAD token id | **1 024** | `src/encode.py:CODEBOOK_SIZE` |

### 12.2 Stage B — Transformer LM

| Parameter | Value | Source |
|---|---|---|
| vocab_size | 1 025 | `src/model.py:ModelConfig` |
| n_codebooks (constraint) | 4 | `src/model.py:ModelConfig` |
| d_model | 512 | `src/model.py:ModelConfig` |
| n_heads | 8 | `src/model.py:ModelConfig` |
| head_dim | 64 | `d_model ÷ n_heads` |
| n_layers | 8 | Hardcoded `[TransformerBlock(...) for _ in range(8)]` |
| d_ff | 2 048 | `src/model.py:ModelConfig` |
| dropout | 0.1 | `src/model.py:ModelConfig` |
| max_seq_len | 4 096 | `src/model.py:ModelConfig` |
| rope_theta | 10 000.0 | `src/model.py:ModelConfig` |
| Activation | GELU | `src/model.py:FeedForward` |
| Normalization | Pre‑LayerNorm | `src/model.py:TransformerBlock` |
| QKV projection | Fused, bias=False | `src/model.py:CausalSelfAttention` |
| Attention | `F.scaled_dot_product_attention` (Flash) | `src/model.py:CausalSelfAttention.forward` |
| RoPE application | q and k only, GPT‑NeoX interleave | `src/model.py:RotaryEmbedding.apply_rope` |
| lm_head weight tie | **No** (untied) | `src/model.py:AudioLM.__init__` |
| Label smoothing | 0.1 (in loss) | `src/model.py:lm_loss` |
| **~Parameter count** | **~50.2M** | `AudioLM.num_params()` |

### 12.3 Training

| Parameter | Value | Source |
|---|---|---|
| Optimizer | AdamW | `src/train.py:train` |
| Betas | (0.9, 0.95) | `src/train.py:train` |
| Weight decay | 0.1 | `src/train.py:TrainConfig` |
| Peak learning rate | 3e‑4 | `src/train.py:TrainConfig` |
| LR warmup | 2 000 steps (linear 0→lr) | `src/train.py:TrainConfig` / `get_lr` |
| LR decay | Cosine → 0.1× floor | `src/train.py:get_lr` |
| Max steps | 50 000 | `src/train.py:TrainConfig` |
| Batch size (TrainConfig default) | 16 | `src/train.py:TrainConfig` |
| Batch size (CLI default) | 8 | `src/train.py:_cli` |
| Grad accum (TrainConfig default) | 2 | `src/train.py:TrainConfig` |
| Grad accum (CLI default) | 4 | `src/train.py:_cli` |
| Gradient clip max_norm | 1.0 | `src/train.py:train` |
| Precision | bf16 autocast | `src/train.py:TrainConfig` |
| torch.compile mode | `"default"` (inductor) | `src/train.py:train` |
| EMA decay | 0.999 | `src/train.py:TrainConfig` |
| Seed | 42 | `src/train.py:TrainConfig` |
| Val hold‑out | 12 cached clips | `src/train.py:TrainConfig` |
| Eval interval | 1 000 steps | `src/train.py:TrainConfig` |
| Save interval | 5 000 steps | `src/train.py:TrainConfig` |
| Eval sample seconds | 3.0 s | `src/train.py:TrainConfig` |
| DataLoader workers | 0 (Windows‑safe) | `src/train.py:train` |

### 12.4 Sampling

| Parameter | Default | Source |
|---|---|---|
| temperature | 1.0 (0.0 = greedy) | `src/generate.py:sample` |
| top_k | 0 (disabled) | `src/generate.py:sample` |
| top_p | 0.9 (nucleus) | `src/generate.py:sample` |
| n_q | 4 | `src/generate.py:generate_audio` |
| use_cache | True (KV‑cache) | `src/generate.py:sample` |

### 12.5 Dataset

| Parameter | Value | Source |
|---|---|---|
| CLIP_SECONDS | 10.0 | `src/dataset.py` |
| CLIP_SAMPLES | 240 000 | `src/dataset.py` |
| CLIPS_PER_SONG | 8 | `src/dataset.py` |
| LM_BANDWIDTH | 3.0 kbps | `src/dataset.py` |
| Source tracks | 210 | `instrumentals/` |
| Cached clips | 1 680 | `data/encoded_cache/` |

---

## 13. Architectural Design Notes

### Strengths

- **Faithful MusicGen‑small mirror.** The delay‑pattern interleave, shared
  codebook vocabulary, RoPE, pre‑LN, and EnCodec integration all match the
  published design. A working, inspectable miniature of a SOTA architecture.
- **Efficient I/O.** Full dataset lives in memory (~40 MB) with delay‑pattern
  and BOS applied once at construction. No on‑the‑fly encoding or flattening
  during training.
- **Production‑style training ergonomics.** EMA with saved+restorable weights,
  step‑based resume (handles `_orig_mod` compiled prefixes), periodic
  checkpointing + val evaluation + sample generation, CSV logging.
- **Modern GPU path.** Fused QKV + `F.scaled_dot_product_attention` (Flash
  path) + bf16 autocast + `torch.compile(mode="default")` + TF32 matmul
  in benchmarks.
- **Sampling correctness.** KV‑cache generation produces bit‑identical results
  to re‑feeding the full sequence (verified at T=0 in test suite). No silent
  cache drift.
- **Benchmarks for diagnosis.** Explicit GPU‑occupancy and overhead‑vs‑compute
  profiling scripts enable systematic throughput tuning.

### Limitations & Considerations for Generation

- **Unconditional.** No text, genre, tempo, or structure conditioning. The
  model learns an aggregate distribution over 210 instrumentals. Outputs are
  random draws from that distribution — controllable only via temperature,
  top‑k, top‑p.
- **n_q = 4 (3 kbps).** The four highest‑fidelity codebooks (which encode
  fine transients, harmonics, and subtle timbre) are dropped. Expect
  noticeable compression artifacts (metallic/watery texture) in generated
  audio. This is the same tradeoff made by MusicGen‑small.
- **Limited dataset diversity.** 210 NCS/TheFatRat‑style electronic
  instrumentals across 4 genre buckets. The model may struggle with styles,
  instruments, or harmonic vocabulary outside this narrow cluster.
- **Context window ceiling.** `max_seq_len=4096` caps generation at ~13.6
  seconds. No chunked/sliding window attention is implemented. For longer
  pieces, this would need architectural changes.
- **Untied lm_head.** Weights are untied from the token embedding. Tying
  (common in smaller models) is noted as a future experiment but not yet
  evaluated.
- **GUI config brittleness.** `load_checkpoint` always builds
  `AudioLM(ModelConfig())` regardless of what `ckpt["config"]` contains.
  Fine while all checkpoints share the same architecture; would silently
  misbehave if the model config evolves.
- **Bare `except:` in `load_audio`.** The fallback from `torchaudio` to
  `librosa` catches all exceptions (including `KeyboardInterrupt`) and only
  prints a warning. Unlikely to affect generation quality but deviates from
  strict error‑handling best practice.
- **No objective audio quality metric.** Generation quality is assessed only
  via cross‑entropy loss and manual listening of periodic samples written to
  `checkpoints/samples/`. There is no FAD (Fréchet Audio Distance), VISQOL,
  PESQ, or any automated perceptual metric integrated. Quantitative
  generation‑quality assessment requires external tooling.
- **Single‑GPU only.** No distributed training support (DDP, FSDP). This is
  by design for a single‑consumer‑GPU learning project.

---

## 14. File Index

| File | Lines | Role |
|---|---|---|
| `src/encode.py` | ~200 | Stage A: EnCodec load/encode/decode/save wrapper |
| `src/delay_pattern.py` | 201 | Delay pattern apply/revert/flatten/unflatten |
| `src/model.py` | 468 | Stage B: Transformer LM (RotaryEmbedding, CausalSelfAttention, FeedForward, TransformerBlock, AudioLM) |
| `src/dataset.py` | 270 | AudioCodeDataset: precompute cache + in‑memory flat tensors + collate |
| `src/train.py` | 471 | Training loop: AdamW, cosine LR, EMA, compile, resume, checkpointing |
| `src/generate.py` | 272 | Autoregressive sampling + EnCodec decode to waveform |
| `src/gui/app.py` | 198 | Gradio UI layout + callbacks |
| `src/gui/inference.py` | 82 | Checkpoint loading, model cache, generation dispatch |
| `src/gui/audio_io.py` | 18 | tensor↔numpy + save_wav helpers |
| `architecture.md` | 166 | Phase 0 design doc (Stage A focus) |
| `ARCHITECTURE_OVERVIEW.md` | — | This document |
