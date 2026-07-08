"""
gen_test.py — Generate and analyze samples from the trained model.

Generates:
  - 5 unconditional 15s samples with default params (temp=1.0, top_k=0, top_p=0.9, rep=1.0)
  - 5 unconditional 15s samples with warm params (temp=1.2, top_k=100, top_p=0.9, rep=1.15)
  - 5 prompt-extension 15s samples (5s real + 10s gen) — both param sets
  - Full spectral analysis of all samples + original training clips
"""

from __future__ import annotations

import os, sys, random, json
from pathlib import Path

import torch
import numpy as np

# ---- Fix checkpoint unpickling (TrainConfig lives in __main__) ----
from src.train import TrainConfig as _TrainConfig
torch.serialization.add_safe_globals([_TrainConfig,
                                      (_TrainConfig, "__main__.TrainConfig")])
setattr(sys.modules.get("__main__", sys.modules["builtins"]), "TrainConfig", _TrainConfig)

from src.model import AudioLM, ModelConfig
from src.generate import generate_audio, _sample_one_frame
from src.encode import (
    encode_audio, decode_audio, save_audio, load_audio,
    CODEBOOK_SIZE, LM_N_CODEBOOKS, FRAME_RATE, SAMPLE_RATE,
)

# ============================================================================
#  Config
# ============================================================================
CHECKPOINT = "checkpoints/lm_step8000.pt"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
OUT_DIR = "test_output"
N_SAMPLES = 5
PROMPT_SECONDS = 5
GEN_SECONDS = 10
TOTAL_SECONDS = 15

DEFAULT_PARAMS = dict(temperature=1.0, top_k=0, top_p=0.9, rep_penalty=1.0)
WARM_PARAMS    = dict(temperature=1.2, top_k=100, top_p=0.9, rep_penalty=1.15)

os.makedirs(OUT_DIR, exist_ok=True)
for sub in ["unconditional_default", "unconditional_warm",
            "prompt_default", "prompt_warm", "training_clips"]:
    os.makedirs(f"{OUT_DIR}/{sub}", exist_ok=True)


# ============================================================================
#  Helpers
# ============================================================================
def find_audio_files(root: str) -> list[Path]:
    files = []
    for ext in ("*.mp3", "*.wav", "*.flac", "*.ogg", "*.aac", "*.opus", "*.m4a"):
        files.extend(Path(root).rglob(ext))
    return files


def load_model(path: str) -> AudioLM:
    ckpt = torch.load(path, map_location=DEVICE, weights_only=False)
    model = AudioLM(ModelConfig()).to(DEVICE)

    use_ema = "ema_model" in ckpt
    if use_ema:
        sd = ckpt["ema_model"]
        if any(k.startswith("_orig_mod.") for k in sd):
            sd = {k.replace("_orig_mod.", "", 1): v for k, v in sd.items()}
        missing, unexpected = model.load_state_dict(sd, strict=False)
        src = "EMA"
    else:
        sd = ckpt["model"]
        if any(k.startswith("_orig_mod.") for k in sd):
            sd = {k.replace("_orig_mod.", "", 1): v for k, v in sd.items()}
        missing, unexpected = model.load_state_dict(sd, strict=False)
        src = "raw"
    if missing:
        print(f"  Warning: missing keys: {missing}")
    if unexpected:
        print(f"  Warning: unexpected keys: {unexpected}")
    model.eval()
    train_cfg = ckpt.get("config", None)
    val_loss = getattr(train_cfg, 'val_loss', None) if hasattr(train_cfg, 'val_loss') else ckpt.get('val_loss', '?')
    print(f"  Model loaded from {src} weights (step={ckpt.get('step','?')}, val_loss={val_loss})")
    return model


@torch.no_grad()
def gen_with_prompt(
    model: AudioLM,
    prompt_codes: torch.Tensor,
    params: dict,
    n_new_frames: int,
) -> torch.Tensor:
    """Feed prompt codes through the model, then generate *n_new_frames* more.

    Args:
        prompt_codes: [1, T_prompt, n_q]  — ground-truth codes from an audio clip.
    Returns:
        all_codes: [1, T_prompt + n_new, n_q]  — prompt + generated codes.
    """
    prompt_codes = prompt_codes.to(DEVICE)
    T_prompt = prompt_codes.size(1)

    # Build KV cache by feeding prompt frames one at a time.
    h, past_kvs = model.body_forward(prompt_codes[:, 0:1], past_kvs=[])
    for i in range(1, T_prompt):
        h, past_kvs = model.body_forward(prompt_codes[:, i:i + 1], past_kvs=past_kvs)

    generated: list[torch.Tensor] = []

    # ---- First new frame ----
    frame = _sample_one_frame(
        h, model, LM_N_CODEBOOKS,
        temperature=params["temperature"], top_k=params["top_k"],
        top_p=params["top_p"], device=DEVICE,
        past_codes=prompt_codes,
        rep_penalty=params["rep_penalty"],
    )
    generated.append(frame.unsqueeze(1))          # [1, 1, n_q]

    # ---- Subsequent frames ----
    for _ in range(n_new_frames - 1):
        next_input = generated[-1]                 # [1, 1, n_q]
        h, past_kvs = model.body_forward(next_input, past_kvs=past_kvs)
        all_past = torch.cat([prompt_codes, *generated], dim=1)
        frame = _sample_one_frame(
            h, model, LM_N_CODEBOOKS,
            temperature=params["temperature"], top_k=params["top_k"],
            top_p=params["top_p"], device=DEVICE,
            past_codes=all_past,
            rep_penalty=params["rep_penalty"],
        )
        generated.append(frame.unsqueeze(1))

    return torch.cat([prompt_codes, *generated], dim=1)


# ============================================================================
#  Analysis
# ============================================================================
def analyze(wav: torch.Tensor, sr: int = SAMPLE_RATE) -> dict:
    a = wav.cpu().numpy()
    if a.ndim == 2:
        a = a[0]

    dur = len(a) / sr
    rms = float(a.std())
    peak = float(np.abs(a).max())
    crest = peak / rms if rms > 1e-10 else 0.0

    fft = np.abs(np.fft.rfft(a))
    freqs = np.fft.rfftfreq(len(a), 1.0 / sr)
    # Avoid DC offset at bin 0
    fft_no_dc = fft[10:]
    peakiness = float(fft.max() / (fft_no_dc.mean() + 1e-10))

    top5_idx = np.argsort(fft)[-5:][::-1]
    top5_freq = freqs[top5_idx].tolist()
    top5_energy = float(np.sum(fft[top5_idx] ** 2) / np.sum(fft ** 2) * 100)

    spectral_centroid = float(np.sum(freqs * fft) / (np.sum(fft) + 1e-10))

    # Frequency spread (std of spectral distribution)
    norm_fft = fft / (fft.sum() + 1e-10)
    freq_spread = float(np.sqrt(np.sum(norm_fft * (freqs - spectral_centroid) ** 2)))

    return {
        "duration": round(dur, 2),
        "rms": rms,
        "peak": peak,
        "crest_factor": round(crest, 1),
        "peakiness": round(peakiness, 1),
        "dom_freq_hz": round(float(top5_freq[0]), 1),
        "top5_energy_pct": round(top5_energy, 1),
        "spectral_centroid_hz": round(spectral_centroid, 1),
        "freq_spread_hz": round(freq_spread, 1),
    }


# ============================================================================
#  Main
# ============================================================================
def main():
    # ---- Find training audio ----
    all_files = find_audio_files("train_data")
    print(f"Found {len(all_files)} audio files in train_data/")
    random.seed(123)
    selected = random.sample(all_files, min(N_SAMPLES, len(all_files)))
    for s in selected:
        print(f"  selected: {s}")

    # ---- Load model ----
    print(f"\nLoading checkpoint: {CHECKPOINT}")
    model = load_model(CHECKPOINT)

    all_metrics: list[dict] = []

    # ---- 1. Unconditional — default params ----
    print(f"\n[1/5] Generating {N_SAMPLES} unconditional samples (default params)")
    for i in range(N_SAMPLES):
        wav = generate_audio(
            model, seconds=TOTAL_SECONDS, n_q=LM_N_CODEBOOKS,
            temperature=DEFAULT_PARAMS["temperature"],
            top_k=DEFAULT_PARAMS["top_k"],
            top_p=DEFAULT_PARAMS["top_p"],
            device=DEVICE, use_cache=True,
            rep_penalty=DEFAULT_PARAMS["rep_penalty"],
        )
        save_audio(wav, f"{OUT_DIR}/unconditional_default/sample_{i}.wav")
        m = analyze(wav)
        m["label"] = f"uncond_def_{i}"
        all_metrics.append(m)
        print(f"  [{i}] dom={m['dom_freq_hz']}Hz  peak={m['peakiness']}x  top5={m['top5_energy_pct']}%")

    # ---- 2. Unconditional — warm params ----
    print(f"\n[2/5] Generating {N_SAMPLES} unconditional samples (warm params)")
    for i in range(N_SAMPLES):
        wav = generate_audio(
            model, seconds=TOTAL_SECONDS, n_q=LM_N_CODEBOOKS,
            temperature=WARM_PARAMS["temperature"],
            top_k=WARM_PARAMS["top_k"],
            top_p=WARM_PARAMS["top_p"],
            device=DEVICE, use_cache=True,
            rep_penalty=WARM_PARAMS["rep_penalty"],
        )
        save_audio(wav, f"{OUT_DIR}/unconditional_warm/sample_{i}.wav")
        m = analyze(wav)
        m["label"] = f"uncond_warm_{i}"
        all_metrics.append(m)
        print(f"  [{i}] dom={m['dom_freq_hz']}Hz  peak={m['peakiness']}x  top5={m['top5_energy_pct']}%")

    # ---- 3. Training clips — encode & analyze ----
    print(f"\n[3/5] Processing {len(selected)} training clips (first {PROMPT_SECONDS}s)")
    clip_codes: list[torch.Tensor] = []
    for i, path in enumerate(selected):
        wav, sr = load_audio(str(path), sample_rate=SAMPLE_RATE)

        # Pad or trim to PROMPT_SECONDS
        target_len = PROMPT_SECONDS * SAMPLE_RATE
        if wav.shape[-1] < target_len:
            pad = target_len - wav.shape[-1]
            wav = torch.nn.functional.pad(wav, (0, pad))
        else:
            wav = wav[..., :target_len]

        # Save original
        save_audio(wav, f"{OUT_DIR}/training_clips/clip_{i}.wav")
        m = analyze(wav)
        m["label"] = f"train_clip_{i}"
        all_metrics.append(m)
        print(f"  [{i}] '{path.name}' RMS={m['rms']:.4f}  dom={m['dom_freq_hz']}Hz")

        # Encode to DAC codes [1, 6, T_frames]
        codes = encode_audio(wav, SAMPLE_RATE, device=DEVICE)
        codes = codes.permute(0, 2, 1).contiguous()  # [1, T, 6]
        clip_codes.append(codes)

    # ---- 4. Prompt-extension — default params ----
    n_new = int(GEN_SECONDS * FRAME_RATE)
    print(f"\n[4/5] Generating {len(clip_codes)} prompt-extension samples (default params, {GEN_SECONDS}s gen)")
    for i, codes in enumerate(clip_codes):
        all_codes = gen_with_prompt(model, codes, DEFAULT_PARAMS, n_new)
        all_codes_t = all_codes.permute(0, 2, 1).contiguous()  # [1, 6, T]
        wav = decode_audio(all_codes_t, SAMPLE_RATE, DEVICE)
        save_audio(wav, f"{OUT_DIR}/prompt_default/sample_{i}.wav")

        # Full + section-wise analysis
        m_full = analyze(wav)
        m_full["label"] = f"prompt_def_{i}_full"
        all_metrics.append(m_full)

        prompt_end = PROMPT_SECONDS * SAMPLE_RATE
        m_prompt = analyze(wav[..., :prompt_end])
        m_prompt["label"] = f"prompt_def_{i}_prompt_sec"
        all_metrics.append(m_prompt)

        m_gen = analyze(wav[..., prompt_end:])
        m_gen["label"] = f"prompt_def_{i}_gen_sec"
        all_metrics.append(m_gen)

        print(f"  [{i}] full: dom={m_full['dom_freq_hz']}Hz  peak={m_full['peakiness']}x  "
              f"prompt: dom={m_prompt['dom_freq_hz']}Hz  gen: dom={m_gen['dom_freq_hz']}Hz")

    # ---- 5. Prompt-extension — warm params ----
    print(f"\n[5/5] Generating {len(clip_codes)} prompt-extension samples (warm params, {GEN_SECONDS}s gen)")
    for i, codes in enumerate(clip_codes):
        all_codes = gen_with_prompt(model, codes, WARM_PARAMS, n_new)
        all_codes_t = all_codes.permute(0, 2, 1).contiguous()
        wav = decode_audio(all_codes_t, SAMPLE_RATE, DEVICE)
        save_audio(wav, f"{OUT_DIR}/prompt_warm/sample_{i}.wav")

        m_full = analyze(wav)
        m_full["label"] = f"prompt_warm_{i}_full"
        all_metrics.append(m_full)

        prompt_end = PROMPT_SECONDS * SAMPLE_RATE
        m_prompt = analyze(wav[..., :prompt_end])
        m_prompt["label"] = f"prompt_warm_{i}_prompt_sec"
        all_metrics.append(m_prompt)

        m_gen = analyze(wav[..., prompt_end:])
        m_gen["label"] = f"prompt_warm_{i}_gen_sec"
        all_metrics.append(m_gen)

        print(f"  [{i}] full: dom={m_full['dom_freq_hz']}Hz  peak={m_full['peakiness']}x  "
              f"prompt: dom={m_prompt['dom_freq_hz']}Hz  gen: dom={m_gen['dom_freq_hz']}Hz")

    # ---- Summary ----
    print("\n" + "=" * 130)
    header = f"{'Label':35s} {'Dur':5s} {'RMS':>7s} {'Crest':>6s} {'Peak':>6s} {'DomHz':>7s} {'Top5%':>6s} {'SpCtr':>7s} {'Sprd':>7s}"
    print(header)
    print("-" * 130)
    for m in all_metrics:
        print(f"{m['label']:35s} {m['duration']:4.1f}s {m['rms']:7.4f} {m['crest_factor']:5.0f}x "
              f"{m['peakiness']:5.0f}x {m['dom_freq_hz']:6.0f} {m['top5_energy_pct']:5.1f}% "
              f"{m['spectral_centroid_hz']:6.0f} {m['freq_spread_hz']:6.0f}")

    # Save as JSON
    with open(f"{OUT_DIR}/metrics.json", "w") as f:
        json.dump(all_metrics, f, indent=2)
    print(f"\nMetrics saved to {OUT_DIR}/metrics.json")


if __name__ == "__main__":
    main()
