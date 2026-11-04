"""Compare n_q=4 vs n_q=6 on random middle segments of multiple songs."""
import sys, math, random
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent.parent))

from pathlib import Path
import torch
from src.encode import load_audio, decode_audio, save_audio, _get_model, SAMPLE_RATE

device = "cuda" if torch.cuda.is_available() else "cpu"
model = _get_model(device)

# Find all audio files
audio_dir = Path("instrumentals")
exts = ("*.mp3", "*.wav", "*.flac", "*.ogg")
files = []
for ext in exts:
    files.extend(audio_dir.rglob(ext))
random.shuffle(files)
print(f"Found {len(files)} audio files")

# Pick 20 random songs
selected = files[:20]

clip_sec = 15
clip_samp = clip_sec * SAMPLE_RATE

results = []
for i, f in enumerate(selected):
    try:
        wav, sr = load_audio(str(f), sample_rate=SAMPLE_RATE)
    except Exception as e:
        print(f"  [{i+1}/20] SKIP {f.name}: {e}")
        continue

    total_samp = wav.shape[-1]
    if total_samp < clip_samp * 2:
        print(f"  [{i+1}/20] SKIP {f.name}: too short ({total_samp/SAMPLE_RATE:.1f}s)")
        continue

    # Random segment from the middle third of the song
    margin = total_samp // 3
    start = random.randint(margin, total_samp - margin - clip_samp)
    seg = wav[..., start:start + clip_samp]

    wav_gpu = seg.unsqueeze(0).to(device)

    # Encode/decode with n_q=4
    with torch.no_grad():
        _, codes4, _, _, _ = model.encode(wav_gpu, n_quantizers=4)
    recon4 = decode_audio(codes4, sample_rate=SAMPLE_RATE, device=device)

    # Encode/decode with n_q=6
    with torch.no_grad():
        _, codes6, _, _, _ = model.encode(wav_gpu, n_quantizers=6)
    recon6 = decode_audio(codes6, sample_rate=SAMPLE_RATE, device=device)

    min_len = min(wav_gpu.shape[-1], recon4.shape[-1], recon6.shape[-1])
    ref = wav_gpu.reshape(-1)[:min_len].cpu()
    r4 = recon4.reshape(-1)[:min_len]
    r6 = recon6.reshape(-1)[:min_len]

    def best_snr(ref, out):
        best = -999
        for off in range(-8, 9):
            if off < 0:
                r, o = ref[-off:], out[:off]
            else:
                r, o = ref[:-off] if off > 0 else ref, out[off:] if off > 0 else out
            ml = min(len(r), len(o))
            if ml < 1000: continue
            r, o = r[:ml], o[:ml]
            n = r - o
            s = 10 * math.log10((r.pow(2).mean() / n.pow(2).mean()).item())
            if s > best: best = s
        return best

    snr4 = best_snr(ref, r4)
    snr6 = best_snr(ref, r6)

    safe_name = "".join(c if c.isalnum() or c in ' _-' else '_' for c in f.stem)[:40]
    save_audio(r4.unsqueeze(0), f"bench/nq4_{i+1:02d}_{safe_name}.wav", SAMPLE_RATE)
    save_audio(r6.unsqueeze(0), f"bench/nq6_{i+1:02d}_{safe_name}.wav", SAMPLE_RATE)

    results.append((f.name, snr4, snr6, snr6 - snr4))
    print(f"  [{i+1}/20] {f.name}: n_q=4 {snr4:.1f} dB  n_q=6 {snr6:.1f} dB  delta={snr6-snr4:+.1f} dB")

print()
print("="*70)
print("SUMMARY (sorted by improvement):")
results.sort(key=lambda x: x[3], reverse=True)
print(f"{'Song':<50s} {'n_q=4':>6s} {'n_q=6':>6s} {'+':>5s}")
print("-"*70)
for name, s4, s6, d in results:
    print(f"{name:<50s} {s4:>5.1f} dB {s6:>5.1f} dB {d:>+5.1f} dB")
print("="*70)
avg4 = sum(r[1] for r in results) / len(results)
avg6 = sum(r[2] for r in results) / len(results)
print(f"\nAverage across {len(results)} songs: n_q=4 = {avg4:.1f} dB, n_q=6 = {avg6:.1f} dB, delta = {avg6-avg4:+.1f} dB")
print("Output files: bench/nq4_*.wav and bench/nq6_*.wav")
