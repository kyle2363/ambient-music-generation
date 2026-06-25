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

### 2.2 EnCodec (our chosen tokenizer)
- Repo: https://github.com/facebookresearch/encodec
- Conv encoder → LSTM → **RVQ** → LSTM → conv decoder, trained with a
  multi-scale STFT adversarial loss + reconstruction loss.
- Two released checkpoints:
  - `encodec_model_24khz()` — mono, 24 kHz, frame rate **75 Hz** (stride 320).
  - `encodec_model_48khz()` — stereo, 48 kHz. We do **NOT** use this one.
- Codebook size: **1024** entries per codebook (vocab id ∈ [0, 1023]).
- Bandwidths (24 kHz model): 1.5 / 3 / 6 / 12 / 24 kbps → `n_q` = 2 / 4 / 8 / 16 / 32.
- We use **`n_q = 8` (= 6 kbps)** for Phase 1 round-trip QA, and **`n_q = 4`**
  for the later LM (matches MusicGen-small, halves the sequence cost).
- License: code MIT, **weights CC-BY-NC 4.0** — research/learning use only.

### 2.3 Descript Audio Codec (DAC) — not used, for comparison
- Repo: https://github.com/descriptinc/descript-audio-codec
- Higher fidelity for music; ~90x compression at 8 kbps; 44.1 kHz; 9 codebooks.
- Heavier dependency chain (`audiotools`). We skip it to keep install simple,
  but `encode.py` is written so the backend can be swapped later.

### 2.4 AudioCraft (the library)
- Umbrella for MusicGen + EnCodec + AudioGen + MAGNeT. We borrow EnCodec's
  standalone pip package, not the full audiocraft install, to avoid
  pulling xformers / Demucs / T5 we don't need.

---

## 3. Audio tokenization — the mechanics

### 3.1 Frame rate
EnCodec 24 kHz strides the waveform by **320 samples** per frame:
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
At 6 kbps with 24 kHz mono (16-bit PCM ≈ 384 kbps raw):
```
compression ≈ 384 / 6 ≈ 64x   (vs. waveform)
```
In *token* terms: 240,000 samples → 8 × 750 = 6,000 codes ≈ 40x fewer items
for the LM to attend over. With `n_q = 4` (LM mode) that's 3,000 codes.

### 3.4 Typical context lengths (LM perspective)
| Clip length | Frames @75Hz | Tokens with n_q=4 (delay-flat) |
|---|---|---|
| 5 s  | 375  | 378  |
| 10 s | 750  | 753  |  ← our Phase 1+ target
| 30 s | 2250 | 2253 |  (heavy; needs chunked attn later)

A sequence of 753 tokens with d_model=512, 8 layers fits comfortably in 16 GB
VRAM at batch 8 + gradient accumulation + bf16.

### 3.5 Delay pattern (preview — used in later phases, not Phase 1)
Imagine 3 codebooks over 4 frames:
```
codebook 0:  c00 c01 c02 c03
codebook 1:       c10 c11 c12 c13   (shifted right by 1)
codebook 2:            c20 c21 c22 c23   (shifted right by 2)
```
Flatten column-by-column → a single stream the LM predicts one token at a time.
Phase 1 does NOT need this — we only do encode/decode round-trips here. It is
documented so you understand *why* `n_q` matters for the LM's sequence length.

---

## 4. Our concrete configuration

| Setting | Value | Why |
|---|---|---|
| Codec | EnCodec 24 kHz mono | Simple API, matches MusicGen |
| Sample rate | 24000 Hz | Fixed; loader resamples anything |
| Channels | mono (mean mix) | Halves data, codec is mono |
| `n_q` (round-trip QA) | 8 | 6 kbps, good fidelity |
| `n_q` (future LM) | 4 | MusicGen-small parity |
| Bandwidth | 6.0 kbps | `model.set_target_bandwidth(6.0)` |
| Frame rate | 75 Hz | fixed by codec stride |
| Codebook vocab | 1024 | fixed by codec |
| Target clip | 10 s | 750 frames |
| GPU | RTX 5080 16 GB | bf16, batch 8 + accum |

---

## 5. Small-model training strategies (for later phases)

- **Reduce codebooks** from 8 → 4. Highest-fidelity codebooks are noisiest to
  predict; dropping them speeds training and barely hurts recognizability.
- **Short clips.** Train on 5–10 s fragments, not full songs. Music is
  locally stationary — a 10 s window is enough to learn rhythm/timbre.
- **RoPE, no learned positional embedding.** Lets us change clip length
  later without retraining embeddings.
- **bf16 + torch.compile.** ~2x throughput on Ada/Blackwell GPUs.
- **AdamW lr 3e-4, cosine, ~50k steps, grad-accum 4–8.** Single GPU friendly.
- **Dropout 0.1, label smoothing 0.1.** Regularize a small model on a small
  dataset to avoid memorizing a handful of songs.
- **No text conditioning.** Unconditional generation is the fastest path to
  "recognizable musical audio" and skips T5 entirely.

---

## 6. Phase 1 deliverable checklist

- [x] venv + deps installed (torch cu126, encodec, librosa, soundfile)
- [ ] `src/encode.py` — `load_audio`, `encode_audio`, `decode_audio`, `save_audio`
- [ ] `tests/test_roundtrip.py` — encode→decode sanity, length + finiteness
- [ ] Manually round-trip one of your own clips; listen to the output.

When the round-trip *sounds* like the input (slight quality loss is fine),
Stage A is done and we move on to the LM in a later phase.