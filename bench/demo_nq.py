"""Generate audio demos comparing n_q=1..6 from a source clip."""
import argparse
import math
import sys
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("source", help="Path to a source audio file")
src = parser.parse_args().source

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from src.encode import load_audio, decode_audio, save_audio, _get_model, SAMPLE_RATE

device = "cuda" if torch.cuda.is_available() else "cpu"

print(f"Loading: {src}")
wav, sr = load_audio(src, sample_rate=SAMPLE_RATE)
clip_len = 20 * SAMPLE_RATE
if wav.shape[-1] > clip_len:
    wav = wav[..., :clip_len]

# Put on device but DON'T preprocess — let DAC's internal encode handle it
wav_gpu = wav.unsqueeze(0).to(device)  # [1, T]

model = _get_model(device)
duration = wav_gpu.shape[-1] / SAMPLE_RATE
print(f"Using {duration:.1f}s clip ({wav_gpu.shape}), device={device}")

recons = {}
for n_q in [1, 2, 3, 4, 5, 6]:
    with torch.no_grad():
        _, codes, _, _, _ = model.encode(wav_gpu, n_quantizers=n_q)
    recon = decode_audio(codes, sample_rate=SAMPLE_RATE, device=device)
    min_len = min(wav_gpu.shape[-1], recon.shape[-1])
    ref = wav_gpu.reshape(-1)[:min_len].cpu()
    out = recon.reshape(-1)[:min_len]

    # Align by cross-correlation to find best offset (DAC may add a few samples delay)
    # Try small offset range
    best_snr = -999
    best_off = 0
    for off in range(-8, 9):
        if off < 0:
            r, o = ref[-off:], out[:off]
        else:
            r, o = ref[:-off] if off > 0 else ref, out[off:] if off > 0 else out
        min_l = min(len(r), len(o))
        if min_l < 1000:
            continue
        r, o = r[:min_l], o[:min_l]
        n = r - o
        s = 10 * math.log10((r.pow(2).mean() / n.pow(2).mean()).item())
        if s > best_snr:
            best_snr = s
            best_off = off

    recons[n_q] = (out, best_snr)
    path = f"bench/nq_{n_q}.wav"
    save_audio(out.unsqueeze(0), path, SAMPLE_RATE)
    print(f"  n_q={n_q}: SNR={best_snr:.1f} dB (offset={best_off}) -> {path}")

# Compare consecutive codebooks
print("\nCodebook deltas (residual energy captured by each additional codebook):")
for higher in [2, 3, 4, 5, 6]:
    lower = higher - 1
    delta = recons[higher][0] - recons[lower][0]
    drms = delta.pow(2).mean().sqrt().item()
    print(f"  delta(n_q={higher} - n_q={lower}): rms={drms:.6f}")

print("\nDone! bench/nq_1.wav through bench/nq_6.wav")
