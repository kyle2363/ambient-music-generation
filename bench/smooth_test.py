"""Test temporal smoothing of generated latents to reduce wind.
"""
import sys, os, glob, random
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.train import TrainConfig
torch.serialization.add_safe_globals([TrainConfig])
setattr(sys.modules["__main__"], "TrainConfig", TrainConfig)

from src.encode import load_audio, save_audio
from src.latent_ae import LatentAE, LatentAEConfig
from src.dit import DiT, DiTConfig
from src.scheduler import karras_sigmas, dpmpp_2m_karras
from src.generate import decode_from_z

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DIT_CKPT = "checkpoints_dit/lm_best.pt"
AE_CKPT = "checkpoints_ae_v2/lm_best.pt"
SECS = 4.0
SEED = 42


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
    mag = X.abs().float().mean(dim=-1)
    geo = torch.exp(torch.log(mag + 1e-8).mean())
    ari = mag.mean()
    return (geo / (ari + 1e-8)).item()


def gaussian_smooth(z, sigma=1.0):
    """Apply Gaussian temporal smoothing to latent [1, T, D]."""
    T = z.size(1)
    radius = int(3 * sigma)
    if radius < 1:
        return z
    t = torch.arange(-radius, radius+1, device=z.device, dtype=torch.float32)
    w = torch.exp(-0.5 * (t / sigma)**2)
    w = w / w.sum()
    # pad
    z_pad = torch.cat([z[:,:1].expand(-1, radius, -1),
                       z,
                       z[:,-1:].expand(-1, radius, -1)], dim=1)
    # convolve
    z_smooth = torch.zeros_like(z)
    for i in range(T):
        z_smooth[:, i] = (z_pad[:, i:i+2*radius+1] * w.view(1, -1, 1)).sum(dim=1)
    return z_smooth


def main():
    ae = load_ae(AE_CKPT)
    dit, latent_scale = load_dit(DIT_CKPT, ae)

    T_frames = int(SECS * 75)
    T_latent = (T_frames + ae.config.downsample - 1) // ae.config.downsample
    shape = (1, T_latent, ae.config.latent_dim)

    torch.manual_seed(SEED)
    sigmas = karras_sigmas(30, sigma_min=0.002, sigma_max=2.0, device=DEVICE)
    with torch.no_grad():
        z_norm = dpmpp_2m_karras(dit, shape, sigmas)
        z = z_norm * latent_scale

    outdir = Path("bench/smooth_test"); outdir.mkdir(exist_ok=True)
    print(f"{'smooth_sigma':>13s} | {'flatness':>8s} | {'z.lag1':>7s} | {'z.std':>6s}")
    print("-" * 45)

    # unsmoothed baseline
    wav = decode_from_z(z, ae, seconds=SECS, device=DEVICE).cpu().squeeze(0)
    flat = fft_flatness(wav)
    zc = z[0]; zc_centered = zc - zc.mean(0, keepdim=True)
    z_lag1 = (zc_centered[1:] * zc_centered[:-1]).mean() / (zc_centered.pow(2).mean() + 1e-8)
    print(f"{'none':>13s} | {flat:>8.3f} | {z_lag1:>7.3f} | {z.std():>6.3f}")
    save_audio(wav, str(outdir / "smooth_none.wav"), 24000)

    for smooth_sigma in [0.5, 1.0, 1.5, 2.0, 3.0]:
        zs = gaussian_smooth(z, sigma=smooth_sigma)
        wav = decode_from_z(zs, ae, seconds=SECS, device=DEVICE).cpu().squeeze(0)
        flat = fft_flatness(wav)
        zc_centered = zs[0] - zs[0].mean(0, keepdim=True)
        z_lag1 = (zc_centered[1:] * zc_centered[:-1]).mean() / (zc_centered.pow(2).mean() + 1e-8)
        print(f"{smooth_sigma:>13.1f} | {flat:>8.3f} | {z_lag1:>7.3f} | {zs.std():>6.3f}")
        save_audio(wav, str(outdir / f"smooth_{smooth_sigma}.wav"), 24000)


if __name__ == "__main__":
    main()