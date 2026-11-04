"""Diagnose DiT-generated audio vs real latents.

Compares:
  - Real latent statistics (mu from real audio via the correct AE)
  - DiT-generated latent statistics (sample_diffusion)
  - Audio-level FFT of generated wav (wind=broadband, music=tonal peaks)

Usage:  python bench/diag_dit.py
"""
import sys, os, glob, random
from pathlib import Path
import torch, torchaudio
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.train import TrainConfig
torch.serialization.add_safe_globals([TrainConfig])
setattr(sys.modules["__main__"], "TrainConfig", TrainConfig)

from src.encode import load_audio, encode_audio, decode_audio, save_audio, LM_N_CODEBOOKS, FRAME_RATE
from src.latent_ae import LatentAE, LatentAEConfig
from src.dit import DiT, DiTConfig
from src.generate import sample_diffusion, decode_from_z

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DIT_CKPT = os.environ.get("DIT_CKPT", "checkpoints_dit/lm_best.pt")
AE_CKPT = os.environ.get("AE_CKPT", "checkpoints_ae_v2/lm_best.pt")
SECS = 6.0
N_STEPS = 30


def load_ae(ckpt_path):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ck.get("model", ck)
    if any(k.startswith("_orig_mod.") for k in sd):
        sd = {k.replace("_orig_mod.", "", 1): v for k, v in sd.items()}
    import re
    idxs = set()
    for k in sd:
        m = re.match(r'enc_blocks\.(\d+)\.', k)
        if m: idxs.add(int(m.group(1)))
    n_blocks = max(idxs) + 1 if idxs else 2
    lp = sd["latent_proj.weight"]
    cfg = LatentAEConfig(d_model=lp.size(1), latent_dim=lp.size(0)//2,
                         downsample=2, n_blocks=n_blocks)
    ae = LatentAE(cfg); ae.load_state_dict(sd); ae.eval().to(DEVICE)
    print(f"AE: {ckpt_path}  d_model={cfg.d_model} latent_dim={cfg.latent_dim} "
          f"n_blocks={n_blocks} params={ae.num_params()/1e6:.1f}M")
    return ae


def load_dit(ckpt_path, ae):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if any(k.startswith("_orig_mod.") for k in ck["dit"]):
        ck["dit"] = {k.replace("_orig_mod.", "", 1): v for k, v in ck["dit"].items()}
    latent_dim = ae.config.latent_dim
    cfg = DiTConfig(latent_dim=latent_dim)
    dit = DiT(cfg)
    # use EMA if present
    if "ema_model" in ck:
        dit.load_state_dict(ck["ema_model"]); print(f"DiT: using EMA weights")
    else:
        dit.load_state_dict(ck["dit"]); print(f"DiT: using raw weights")
    dit.eval().to(DEVICE)
    latent_scale = ck.get("latent_scale", 1.0)
    print(f"DiT: {ckpt_path}  step={ck.get('step')} val_loss={ck.get('val_loss')} "
          f"latent_scale={latent_scale:.4f}")
    return dit, latent_scale


def latent_stats(z, name):
    z = z.detach().cpu()
    return dict(name=name,
                mean=z.mean().item(), std=z.std().item(),
                min=z.min().item(), max=z.max().item(),
                abs_mean=z.abs().mean().item())


def find_audio():
    cand = []
    for ext in ("*.flac", "*.wav", "*.mp3", "*.ogg", "*.aac"):
        cand += glob.glob(f"instrumentals/**/{ext}", recursive=True)
    cand = [c for c in cand if os.path.isfile(c)]
    random.seed(0)
    return random.sample(cand, k=min(3, len(cand))) if cand else []


def fft_band_energy(wav, sr=24000, n_fft=4096):
    X = torch.stft(wav, n_fft, hop_length=n_fft//2, return_complex=True)
    # X: [freq_bins, frames]
    mag = X.abs().float()
    mag = mag.mean(dim=-1)  # [freq_bins]
    n_bins = mag.size(0)  # = n_fft//2 + 1
    nyq = sr / 2
    bands = [(0, 250, "sub"), (250, 2000, "low"),
             (2000, 8000, "mid"), (8000, 12000, "high")]
    out = {}
    for lo, hi, name in bands:
        lo_b = int(lo / nyq * (n_bins - 1))
        hi_b = int(hi / nyq * (n_bins - 1))
        out[name] = mag[lo_b:max(lo_b+1, hi_b)].mean().item()
    total = mag.sum().item()
    geo = torch.exp(torch.log(mag + 1e-8).mean())
    ari = mag.mean()
    flatness = (geo / (ari + 1e-8)).item()
    out["flatness"] = flatness
    out["total"] = total
    # normalized band fractions
    out["sub_f"] = out["sub"] / (ari.item() + 1e-8)
    out["low_f"] = out["low"] / (ari.item() + 1e-8)
    out["mid_f"] = out["mid"] / (ari.item() + 1e-8)
    out["high_f"] = out["high"] / (ari.item() + 1e-8)
    return out


def temporal_corr(z):
    # Per-latent-dim lag-1 autocorrelation, averaged over dims.
    # z: [B, T, D]
    z = z.detach().cpu().float()
    if z.dim() == 3: z = z[0]  # [T, D]
    x = z - z.mean(dim=0, keepdim=True)
    var = x.pow(2).mean(dim=0) + 1e-8
    a1 = (x[1:] * x[:-1]).mean(dim=0) / var
    # also lag-5 and lag-20
    def lagc(n):
        return ((x[n:] * x[:-n]).mean(dim=0) / var).mean().item()
    return dict(lag1=a1.mean().item(), lag5=lagc(5), lag20=lagc(20))


def main():
    ae = load_ae(AE_CKPT)
    dit, latent_scale = load_dit(DIT_CKPT, ae)

    # 1. Real latent stats
    files = find_audio()
    real_mus = []
    if files:
        for f in files[:3]:
            wav, sr = load_audio(f, sample_rate=24000)
            n = int(SECS*sr); wav = wav[..., :n].to(DEVICE)
            codes = encode_audio(wav, 24000, device=DEVICE)
            toks = codes.squeeze(0).t().contiguous().unsqueeze(0).to(DEVICE)
            with torch.no_grad():
                mu, _, _ = ae.encode(toks)
            real_mus.append(mu)
            s = latent_stats(mu, f"real:{Path(f).name[:24]}")
            print(f"  {s['name']:32s} mean={s['mean']:+.4f} std={s['std']:.4f} "
                  f"abs_mean={s['abs_mean']:.4f} min={s['min']:+.3f} max={s['max']:+.3f}")
        real_cat = torch.cat(real_mus, dim=1)[0]
        print(f"  {'REAL (combined)':32s} mean={real_cat.mean():+.4f} "
              f"std={real_cat.std():.4f} abs_mean={real_cat.abs().mean():.4f}")

    # 2. DiT-generated latent stats
    print("\nDiT-generated latent stats (3 draws) + temporal autocorrelation:")
    gen_zs = []
    for i in range(3):
        with torch.no_grad():
            z_norm = sample_diffusion(dit, ae, latent_scale, seconds=SECS,
                                      n_steps=N_STEPS, device=DEVICE)
        gen_zs.append(z_norm)
        s = latent_stats(z_norm, f"gen{i}")
        tc = temporal_corr(z_norm)
        print(f"  {s['name']:32s} mean={s['mean']:+.4f} std={s['std']:.4f} "
              f"abs_mean={s['abs_mean']:.4f}  lag1={tc['lag1']:.3f} "
              f"lag5={tc['lag5']:.3f} lag20={tc['lag20']:.3f}")
    if real_mus:
        tc = temporal_corr(real_mus[0])
        print(f"  {'REAL (lag autocorr)':32s}                       "
              f"lag1={tc['lag1']:.3f} lag5={tc['lag5']:.3f} "
              f"lag20={tc['lag20']:.3f}")

    # 3. Audio FFT of generated wav
    print("\nAudio FFT spectral flatness (1=broadband/wind, 0=tonal) + band ratios:")
    for i, z in enumerate(gen_zs[:1]):
        with torch.no_grad():
            wav = decode_from_z(z, ae, seconds=SECS, device=DEVICE).cpu().squeeze(0)
        b = fft_band_energy(wav)
        print(f"  gen{i}:   flatness={b['flatness']:.3f}  "
              f"sub={b['sub_f']:.2f} low={b['low_f']:.2f} "
              f"mid={b['mid_f']:.2f} high={b['high_f']:.2f}")
        save_audio(wav, f"bench/diag_dit_gen{i}.wav", 24000)

    # 4. Compare to a real-audio FFT baseline
    if files:
        wav, sr = load_audio(files[0], sample_rate=24000)
        n = int(SECS*sr); wav = wav[..., :n].squeeze(0).cpu()
        b = fft_band_energy(wav)
        print(f"  REAL:    flatness={b['flatness']:.3f}  "
              f"sub={b['sub_f']:.2f} low={b['low_f']:.2f} "
              f"mid={b['mid_f']:.2f} high={b['high_f']:.2f}")

    # 5. Sanity: decode a REAL latent through AE and check spectral flatness
    if real_mus:
        print("\n  isolate AE-only: decode REAL mu -> wav FFT "
              "(flatness here = AE wooshing, not DiT):")
        for i, mu in enumerate(real_mus[:1]):
            with torch.no_grad():
                logits = ae.decode(mu, T_target=mu.size(1))
                codes = logits.argmax(-1)[0].t().contiguous().unsqueeze(0)
                wav_ae = decode_audio(codes, 24000, device=DEVICE).cpu().squeeze(0)
            b = fft_band_energy(wav_ae)
            print(f"  AE-recon: flatness={b['flatness']:.3f}  "
                  f"sub={b['sub_f']:.2f} low={b['low_f']:.2f} "
                  f"mid={b['mid_f']:.2f} high={b['high_f']:.2f}")
            save_audio(wav_ae, f"bench/diag_ae_recon{i}.wav", 24000)


if __name__ == "__main__":
    main()