# Mini Audio Generation Model — Architecture

> Phase 0 research document. Read this before touching `src/encode.py`.
> This is a learning project: target is *recognizable* musical audio, not
> production quality. Everything is sized to fit on a single consumer GPU.

---

## 1. The big picture

Audio generation models like MusicGen do **not** generate waveforms directly.
A waveform at 24 kHz for 10 seconds is 240,000 numbers — far too long to
autoregress over. Instead, the pipeline is split into two stages:

```
            STAGE A (frozen)                STAGE B (trained)
  audio ──────────────────► discrete ─────────────────────► audio
        neural audio codec        tokens      Transformer LM         codec
        (EnCodec / DAC)        (integers)    (next-token预测)        decoder
```

1. **Stage A — Tokenizer (frozen).** A neural codec compresses raw PCM into a
   short sequence of *discrete integer codes* via Residual Vector Quantization
   (RVQ). This is the "audio alphabet" the LM will learn.
2. **Stage B — Language model (what we train).** A Transformer decoder treats
   the codebooks as a vocabulary and learns to predict the next token, exactly
   like a text GPT. Sampling from it produces new code sequences.
3. **Decode.** Frozen codec decoder turns predicted codes back into audio.

This file documents Stage A. Stage B belongs to later phases.

---

## 2. Systems we studied

### 2.1 Meta MusicGen / AudioCraft
- Repo: https://github.com/facebookresearch/audiocraft
- A **Transformer decoder LM** that predicts EnCodec codes autoregressively.
- Text conditioning via a frozen T5 text encoder (we will SKIP this — our LM
  is unconditional to keep the project small).
- Key trick: the **delay pattern**. EnCodec produces `n_q` codebooks per
  frame. Instead of predicting them all at one position, MusicGen shifts
  codebook `k` by `k` steps so the model emits one code per step. This turns
  `[n_q, T]` into a flat sequence of length `T + n_q - 1`.
- Models range 300M (small) → 1.5B (large). Our target: ~40–80M params.

### 2.2 Descript Audio Codec (DAC) — our chosen tokenizer
- Repo: https://github.com/descriptinc/descript-audio-codec
- Conv encoder → **RVQ** → conv decoder, trained with multi-scale STFT
  adversarial + reconstruction loss. Higher fidelity than EnCodec for music.
- 24 kHz mono variant: stride 320 → frame rate **75 Hz** (same as EnCodec 24k).
- Codebook size: **1024** entries per codebook (vocab id ∈ [0, 1023]).
- We use **`n_q = 4`** (first 4 codebooks), which gives ~3.5 kbps.
- License: **MIT** (code and weights) — no CC-NC restriction.

### 2.3 EnCodec (predecessor — not used for training)
- Repo: https://github.com/facebookresearch/encodec
- The original Meta codec used by MusicGen. Switch to DAC for better fidelity
  and permissive licensing (MIT for weights). Frame rate also 75 Hz.
- Doc retained for comparison: musicgen papers reference EnCodec parameters.

### 2.4 AudioCraft / MusicGen (reference)
- MusicGen's delay‑pattern flatten (Strategy A — column‑major interleave) and
  shared codebook vocabulary are preserved. Text conditioning skipped.

---

## 3. Audio tokenization — the mechanics

### 3.1 Frame rate
DAC 24 kHz (and EnCodec 24 kHz) strides the waveform by **320 samples** per
frame:
```
frame_rate = sample_rate / stride = 24000 / 320 = 75 Hz
```
So **1 second of audio = 75 frames**. A 10-second clip → **750 frames**.

### 3.2 RVQ (Residual Vector Quantization)
For each frame the encoder outputs a continuous vector. RVQ quantizes it with
`n_q` consecutive codebooks, each subtracting the residual of the previous:
```
code[0] = argmin_c ||z - C0[c]||         # coarse code (captures most energy)
code[1] = argmin_c ||(z - C0[code0]) - C1[c]||   # refines residual
... and so on for n_q codebooks
```
- Codebook 0 carries the bulk of the signal; higher codebooks refine detail.
- Output shape from `model.encode(wav)` is `[B, n_q, T_frames]` of int codes.

### 3.3 Compression ratio
At ~3.5 kbps with 24 kHz mono (16-bit PCM ≈ 384 kbps raw):
```
compression ≈ 384 / 3.5 ≈ 110x   (vs. waveform)
```
In *token* terms: 240,000 samples → 4 × 750 = 3,000 codes for the LM.

### 3.4 Typical context lengths (LM perspective)
| Clip length | Frames @75Hz | Tokens with n_q=4 (parallel heads) |
|---|---|---|
| 5 s  | 375  | 375 |
| 10 s | 750  | 750 |  ← our target (parallel heads predict all codebooks at once)
| 12 s | 900  | 900 |

A 54M‑param model fits comfortably in 16 GB VRAM with batch 8 + bf16.

### 3.5 Parallel codebook heads (our approach)
Instead of the delay pattern, we use **parallel codebook prediction**: the model
predicts all `n_q` codebooks at each frame simultaneously via separate LM heads.
This keeps the sequence length equal to the frame count (750 for 10 s) and avoids
the T×n_q expansion of the delay pattern. See `model.py` `AudioLM`.

---

## 4. Our concrete configuration

| Setting | Value | Why |
|---|---|---|
| Codec | DAC 24 kHz mono | Better fidelity, MIT license |
| Sample rate | 24000 Hz | Fixed; loader resamples anything |
| Channels | mono (mean mix) | Halves data, codec is mono |
| `n_q` (LM) | 4 | First 4 DAC codebooks; ~3.5 kbps |
| Frame rate | 75 Hz | fixed by codec stride (hop 320) |
| Codebook vocab | 1024 | fixed by codec |
| Transformer LM | 8 layers, d_model=768, 12 heads (GQA 4 kv) | ~54M params |
| Attention | GQA (n_kv_heads=4) | KV‑cache savings with moderate sharing |
| FFN | SwiGLU, hidden=1365 | Modern efficient activation |
| Norm | RMSNorm (pre‑residual) | Stable training |
| lm_head | Untied | Not shared with token embedding |
| RoPE theta | 10000.0 | Standard base frequency |
| max_seq_len | 8192 | Allows 10 s (750 frames) + generous margin |
| Target clip | 10 s | 750 frames |
| GPU | RTX 5080 16 GB | bf16, batch 8 + accum |

---

## 5. Model training strategies

- **Short clips.** Train on 5–10 s fragments. Music is locally stationary —
  a 10 s window is enough to learn rhythm/timbre.
- **RoPE, no learned positional embedding.** Lets us change clip length
  later without retraining embeddings.
- **bf16 + torch.compile.** ~2x throughput on Ada/Blackwell GPUs.
- **AdamW lr 3e-4, cosine, ~50k steps, grad-accum 4–8.** Single GPU friendly.
- **Dropout 0.2, label smoothing 0.1.** Regularize a moderate model on a
  medium-sized dataset (673 songs, ~16k clips with augment) to avoid memorization.
- **EMA (decay 0.999).** Smoothed weights for generation at eval time.
- **No text conditioning.** Unconditional generation is the fastest path to
  "recognizable musical audio" and skips T5 entirely.

---

## 6. Current status

- [x] **Codec:** DAC 24 kHz (5 384 cached clips + augment ×2 ≈ 16k, n_q=4, 10 s each).
- [x] **Transformer LM:** AudioLM, 8 layers, d_model=768, 12 heads, GQA 4 kv-heads,
      SwiGLU, RMSNorm, untied lm_head, RoPE, max_seq_len=8192, dropout 0.2 → ~54M params.
- [x] **Parallel heads:** All n_q codebooks predicted simultaneously per frame.
- [x] **Training pipeline:** AdamW, cosine LR, EMA, bf16 + torch.compile.
- [x] **Overfit sanity:** 100% greedy match after ~80 steps; KV‑cache identical.
- [ ] Full generation quality needs ~50k training steps on the full dataset.