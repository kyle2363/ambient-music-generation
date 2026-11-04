"""Test early stopping: does avoiding the untrained low-sigma regime reduce wind?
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


def main():
    ae = load_ae(AE_CKPT)
    dit, latent_scale = load_dit(DIT_CKPT, ae)

    T_frames = int(SECS * 75)
    T_latent = (T_frames + ae.config.downsample - 1) // ae.config.downsample
    shape = (1, T_latent, ae.config.latent_dim)

    outdir = Path("bench/early_stop"); outdir.mkdir(exist_ok=True)

    sigma_max = 2.0
    n_steps = 30

    print("sigma_max=2.0, vary sigma_min to compare early stopping")
    print()
    print(f"{'sigma_min':>10s} | {'flatness':>8s} | {'z.std':>6s} | {'z.lag1':>7s}")
    print("-" * 45)

    for sigma_min in [0.447, 0.2, 0.1, 0.05, 0.002]:
        torch.manual_seed(SEED)
        sigmas = karras_sigmas(n_steps, sigma_min=sigma_min, sigma_max=sigma_max, device=DEVICE)
        with torch.no_grad():
            z_norm = dpmpp_2m_karras(dit, shape, sigmas)
            z = z_norm * latent_scale
            wav = decode_from_z(z, ae, seconds=SECS, device=DEVICE).cpu().squeeze(0)

        flat = fft_flatness(wav)
        z_centered = z[0] - z[0].mean(0, keepdim=True)
        z_var = (z_centered).pow(2).mean()
        z_lag1 = (z_centered[1:] * z_centered[:-1]).mean()
        lag1 = z_lag1 / (z_var + 1e-8)
        print(f"{sigma_min:10.3f} | {flat:8.3f} | {z.std().item():>6.3f} | {lag1.mean().item():>7.3f}")

        save_audio(wav, str(outdir / f"smin_{sigma_min}.wav"), 24000)

    # Also get a real-audio baseline
    cand = []
    for ext in ("*.flac", "*.wav", "*.mp3"):
        cand += glob.glob(f"instrumentals/**/{ext}", recursive=True)
    cand = [c for c in cand if os.path.isfile(c)]
    if cand:
        rw, _ = load_audio(random.choice(cand), sample_rate=24000)
        n = int(SECS * 24000); rw = rw[..., :n].squeeze(0)
        print(f"\nREAL audio flatness: {fft_flatness(rw):.3f}")


if __name__ == "__main__":
    main()