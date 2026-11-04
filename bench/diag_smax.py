"""Sweep sigma_max for DiT sampling to confirm/deny σ-mismatch bug.

Generates audio at several sigma_max values, measures spectral flatness
(1=wind, 0=tonal) and temporal autocorrelation of the resulting latent.
"""
import sys, os
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.train import TrainConfig
torch.serialization.add_safe_globals([TrainConfig])
setattr(sys.modules["__main__"], "TrainConfig", TrainConfig)

from src.encode import save_audio
from src.latent_ae import LatentAE, LatentAEConfig
from src.dit import DiT, DiTConfig
from src.scheduler import karras_sigmas, dpmpp_2m_karras
from src.generate import decode_from_z

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DIT_CKPT = "checkpoints_dit/lm_best.pt"
AE_CKPT = "checkpoints_ae_v2/lm_best.pt"
SECS = 6.0
N_STEPS = 30


def load_ae(p):
    ck = torch.load(p, map_location="cpu", weights_only=False)
    sd = ck.get("model", ck)
    if any(k.startswith("_orig_mod.") for k in sd):
        sd = {k.replace("_orig_mod.", "", 1): v for k, v in sd.items()}
    import re
    idxs = {int(m.group(1)) for k in sd for m in [re.match(r"enc_blocks\.(\d+)\.", k)] if m}
    n_blocks = max(idxs) + 1 if idxs else 2
    lp = sd["latent_proj.weight"]
    cfg = LatentAEConfig(d_model=lp.size(1), latent_dim=lp.size(0)//2,
                         downsample=2, n_blocks=n_blocks)
    ae = LatentAE(cfg); ae.load_state_dict(sd); ae.eval().to(DEVICE)
    return ae


def load_dit(p, ae):
    ck = torch.load(p, map_location="cpu", weights_only=False)
    if any(k.startswith("_orig_mod.") for k in ck["dit"]):
        ck["dit"] = {k.replace("_orig_mod.", "", 1): v for k, v in ck["dit"].items()}
    dit = DiT(DiTConfig(latent_dim=ae.config.latent_dim))
    if "ema_model" in ck:
        dit.load_state_dict(ck["ema_model"])
    else:
        dit.load_state_dict(ck["dit"])
    dit.eval().to(DEVICE)
    return dit, ck.get("latent_scale", 1.0)


def fft_flatness(wav, sr=24000, n_fft=4096):
    X = torch.stft(wav, n_fft, hop_length=n_fft//2, return_complex=True)
    mag = X.abs().float().mean(dim=-1)  # [freq_bins]
    geo = torch.exp(torch.log(mag + 1e-8).mean())
    ari = mag.mean()
    return (geo / (ari + 1e-8)).item()


def temporal_corr(z):
    z = z.detach().cpu().float()[0] if z.dim() == 3 else z.detach().cpu().float()
    x = z - z.mean(dim=0, keepdim=True)
    var = x.pow(2).mean(dim=0) + 1e-8
    return (((x[1:] * x[:-1]).mean(dim=0)) / var).mean().item()


def gen(dit, ae, latent_scale, sigma_max, sigma_min=0.002, n_steps=N_STEPS):
    T_frames = int(SECS * 75)
    T_latent = (T_frames + ae.config.downsample - 1) // ae.config.downsample
    shape = (1, T_latent, ae.config.latent_dim)
    sigmas = karras_sigmas(n_steps, sigma_min=sigma_min, sigma_max=sigma_max,
                           device=DEVICE)
    with torch.no_grad():
        z_norm = dpmpp_2m_karras(dit, shape, sigmas)
        z = z_norm * latent_scale
        wav = decode_from_z(z, ae, seconds=SECS, device=DEVICE).cpu().squeeze(0)
    return z, wav


def main():
    ae = load_ae(AE_CKPT)
    dit, latent_scale = load_dit(DIT_CKPT, ae)
    print(f"DiT+AE loaded (latent_scale={latent_scale:.4f}). "
          f"Sweep sigma_max, same seed per row.\n")
    print(f"{'sigma_max':>9s} | {'z.std':>6s} {'z.lag1':>7s} | "
          f"{'flatness':>8s} (1=wind 0=tonal)")
    print("-" * 50)
    outdir = Path("bench/diag_smax"); outdir.mkdir(exist_ok=True)
    # baseline: REAL audio flatness for reference
    import glob, random
    from src.encode import load_audio
    cand = []
    for ext in ("*.flac", "*.wav", "*.mp3", "*.aac"):
        cand += glob.glob(f"instrumentals/**/{ext}", recursive=True)
    cand = [c for c in cand if os.path.isfile(c)]
    random.seed(0); realf = random.choice(cand) if cand else None
    if realf:
        rw, _ = load_audio(realf, sample_rate=24000)
        n = int(SECS*24000); rw = rw[..., :n].squeeze(0)
        real_flat = fft_flatness(rw)
        print(f"{'REAL':>9s} | {'  --  ':>6s} {'  --  ':>7s} | "
              f"{real_flat:8.3f}   (baseline)")
        print("-" * 50)
    for smax in [10.0, 5.0, 2.0, 1.5, 1.0, 0.7]:
        torch.manual_seed(1234)  # same seed per row for fair comparison
        z, wav = gen(dit, ae, latent_scale, sigma_max=smax)
        flat = fft_flatness(wav)
        print(f"{smax:9.2f} | {z.std().item():6.3f} {temporal_corr(z):7.3f} | "
              f"{flat:8.3f}")
        save_audio(wav, str(outdir / f"smax_{smax}.wav"), 24000)


if __name__ == "__main__":
    main()