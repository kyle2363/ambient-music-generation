"""
Overfit the diffusion model on a single clip to test the new pipeline.

Trains a small DiT on one 10-second clip, then generates audio.
"""
import sys, math, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
import torch.nn.functional as F
import numpy as np

from src.latent_ae import LatentAE, LatentAEConfig
from src.dit import DiT, DiTConfig
from src.scheduler import (
    edm_precondition, karras_sigmas, lognormal_sigma,
    diffusion_loss, dpmpp_2m_karras,
)
from src.encode import CODEBOOK_SIZE, SAMPLE_RATE, decode_audio, save_audio


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {DEVICE}")

# ---------------------------------------------------------------------------
#  1. Load one clip from the cache
# ---------------------------------------------------------------------------
with open("data/encoded_cache/cache.index.json") as f:
    idx = json.load(f)

first_clip = idx["files"][0]  # first non-metadata entry
offset = first_clip["offset"]
T_frames = first_clip["T"]
n_cb = idx["n_q"]
print(f"Loading clip: offset={offset}, T={T_frames}, n_q={n_cb}")

mmap = np.memmap("data/encoded_cache/cache.bin", dtype=np.int16, mode="r")
entries = mmap[offset : offset + T_frames * n_cb].copy()
tokens = torch.from_numpy(entries.reshape(T_frames, n_cb).astype(np.int64))
tokens = tokens.unsqueeze(0)  # [1, T, n_q]
print(f"Tokens shape: {tokens.shape}, range: {tokens.min()}-{tokens.max()}")

# ---------------------------------------------------------------------------
#  2. Load frozen AE
# ---------------------------------------------------------------------------
import sys as _sys
from src.train import TrainConfig as _TrainConfig
torch.serialization.add_safe_globals([_TrainConfig])
setattr(_sys.modules.get("__main__", _sys.modules["builtins"]), "TrainConfig", _TrainConfig)

ae_ckpt_path = "dif_try_one/checkpoints_ae_goodOne/ae_best.pt"
ae_ckpt = torch.load(ae_ckpt_path, map_location=DEVICE, weights_only=False)
ae_sd = ae_ckpt.get("model", ae_ckpt)
if any(k.startswith("_orig_mod.") for k in ae_sd):
    ae_sd = {k.replace("_orig_mod.", "", 1): v for k, v in ae_sd.items()}

# Infer AE config from state dict
latent_proj_w = ae_sd["latent_proj.weight"]
latent_unproj_w = ae_sd["latent_unproj.weight"]
ae_d_model = latent_proj_w.size(1)
ae_latent_dim = latent_unproj_w.size(1)
ae_cfg = LatentAEConfig(d_model=ae_d_model, latent_dim=ae_latent_dim,
                         downsample=2, n_codebooks=n_cb)
ae = LatentAE(ae_cfg).to(DEVICE)
ae.load_state_dict(ae_sd)
ae.eval()
for p in ae.parameters():
    p.requires_grad = False
print(f"AE loaded: d_model={ae_d_model}, latent_dim={ae_latent_dim}")

# ---------------------------------------------------------------------------
#  3. Calibrate latent scale from this single clip
# ---------------------------------------------------------------------------
with torch.no_grad():
    mu, _, _ = ae.encode(tokens.to(DEVICE))
    latent_scale = mu.flatten().std().item()
print(f"Latent scale (calibrated from mu): {latent_scale:.4f}")

# ---------------------------------------------------------------------------
#  4. Create a small DiT (4 layers, 384-d, for fast overfit)
# ---------------------------------------------------------------------------
SMALL_DIT = DiTConfig(
    latent_dim=ae_latent_dim,
    d_model=384,
    n_heads=6,
    n_kv_heads=2,
    n_layers=4,
    d_ff=1536,
    dropout=0,
    max_seq_len=4096,
)
dit = DiT(SMALL_DIT).to(DEVICE)
print(f"DiT params: {sum(p.numel() for p in dit.parameters())/1e6:.2f}M")

optimizer = torch.optim.AdamW(dit.parameters(), lr=5e-4, weight_decay=0,
                              betas=(0.9, 0.95))

# ---------------------------------------------------------------------------
#  5. Overfit training
# ---------------------------------------------------------------------------
N_STEPS = 5000
WARMUP = 500
B = 8  # repeat clip with different noise per step

tokens_batch = tokens.expand(B, -1, -1).to(DEVICE)

# Use the same Karras schedule as the sampler (31 levels, 10.0 -> 0.002)
train_sigmas = karras_sigmas(30, sigma_min=0.002, sigma_max=10.0, device=DEVICE)[:-1]
N_LEV = len(train_sigmas)

dit.train()
for step in range(N_STEPS):
    # Warmup LR (linear then constant)
    if step < WARMUP:
        lr = 5e-4 * (step / WARMUP)
    else:
        lr = 5e-4
    for pg in optimizer.param_groups:
        pg["lr"] = lr

    # Encode to latent (use μ)
    with torch.no_grad():
        mu, _, _ = ae.encode(tokens_batch)
        z = mu / latent_scale

    sigma = train_sigmas[step % N_LEV].expand(B)

    # Standard diffusion loss with unweighted MSE (Min-SNR disabled via gamma=1e10)
    loss = diffusion_loss(dit, z, sigma, min_snr_gamma=1e10)

    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(dit.parameters(), max_norm=1.0)
    optimizer.step()

    if step % 250 == 0 or step == N_STEPS - 1:
        curr_s = train_sigmas[step % N_LEV].item()
        print(f"step {step:5d}/{N_STEPS}  loss={loss.item():.4f}  sig={curr_s:.4f}  lr={optimizer.param_groups[0]['lr']:.2e}")

# ---------------------------------------------------------------------------
#  6. Generate audio from the overfitted model
# ---------------------------------------------------------------------------
dit.eval()
with torch.no_grad():
    sigmas = karras_sigmas(30, sigma_min=0.002, sigma_max=10.0, device=DEVICE)
    T_latent = (T_frames + ae_cfg.downsample - 1) // ae_cfg.downsample
    shape = (1, T_latent, ae_latent_dim)

    z_norm = dpmpp_2m_karras(dit, shape, sigmas)
    z = z_norm * latent_scale

    # Decode to DAC codes
    logits = ae.decode(z, T_target=T_frames)
    codes = logits.argmax(dim=-1)                    # [1, T, n_q]
    codes = codes[0].t().contiguous().unsqueeze(0)   # [1, n_q, T]
    codes = codes.clamp(0, CODEBOOK_SIZE - 1)

    print(f"Generated codes shape: {codes.shape}")
    print(f"Codes range: {codes.min().item()} - {codes.max().item()}")

    # Decode to waveform via DAC
    wav = decode_audio(codes, sample_rate=SAMPLE_RATE, device=DEVICE)
    print(f"Waveform shape: {wav.shape}")

# --- Metrics ---
with torch.no_grad():
    mu_ref, _, _ = ae.encode(tokens.to(DEVICE))
    latent_mse = F.mse_loss(z, mu_ref).item()
    print(f"\n--- Metrics ---")
    print(f"Latent MSE (generated z vs mu): {latent_mse:.6f}  (RMSE={latent_mse**0.5:.4f})")
    token_t = tokens.to(DEVICE)
    codes_t = codes.transpose(1, 2)  # [1, T, n_q] to match tokens
    code_acc = (codes_t == token_t).float().mean().item()
    print(f"Code accuracy: {code_acc:.4f}")
    z_norm_ref = mu_ref / latent_scale
    print(f"Per-sigma unweighted MSE:")
    sweep_sigmas = torch.logspace(math.log10(0.002), math.log10(10.0), 12, device=DEVICE)
    for si in sweep_sigmas:
        eps = torch.randn_like(z_norm_ref)
        x_noisy = z_norm_ref + si * eps
        c_in, c_out, c_skip = edm_precondition(si.expand(1))
        pred = dit(c_in.view(-1,1,1) * x_noisy, si.expand(1))
        target = (z_norm_ref - c_skip.view(-1,1,1) * x_noisy) / c_out.view(-1,1,1)
        mse = F.mse_loss(pred, target).item()
        print(f"  sig={si:.4f}:  MSE={mse:.6f}")

# Also decode the original for comparison
with torch.no_grad():
    logits_orig = ae.decode(mu_ref, T_target=T_frames)
    codes_orig = logits_orig.argmax(dim=-1)
    codes_orig = codes_orig[0].t().contiguous().unsqueeze(0)
    codes_orig = codes_orig.clamp(0, CODEBOOK_SIZE - 1)
    wav_orig = decode_audio(codes_orig, sample_rate=SAMPLE_RATE, device=DEVICE)

out_dir = Path("results")
out_dir.mkdir(exist_ok=True)

save_audio(wav, str(out_dir / "overfit_diffusion.wav"), sample_rate=SAMPLE_RATE)
save_audio(wav_orig, str(out_dir / "overfit_ae_recon.wav"), sample_rate=SAMPLE_RATE)
print(f"\nSaved: results/overfit_diffusion.wav (generated)")
print(f"Saved: results/overfit_ae_recon.wav (AE reconstruction of original clip)")
print(f"Done!")
