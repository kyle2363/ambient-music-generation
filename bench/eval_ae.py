"""Evaluate LatentAE round-trip quality on real audio (read-only on checkpoint).

Compares three signals:
  A) Original audio
  B) DAC-only round-trip (encode -> decode), the codec ceiling
  C) DAC+AE round-trip (encode -> AE.encode -> AE.decode -> decode)

Reports per-codebook token accuracy (B vs C codes) and audio-level metrics
(RMS, SI-SDR-ish, spectral centroid proxy) between A/B/C.

Usage:  python bench/eval_ae.py
"""
import sys, os, math, glob, random
from pathlib import Path
import torch, torchaudio
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.encode import load_audio, encode_audio, decode_audio, save_audio, LM_N_CODEBOOKS, FRAME_RATE
from src.latent_ae import LatentAE, LatentAEConfig
from src.train import TrainConfig  # noqa: used for unpickling

# Checkpoint pickles TrainConfig as __main__.TrainConfig; inject it.
torch.serialization.add_safe_globals([TrainConfig])
setattr(sys.modules["__main__"], "TrainConfig", TrainConfig)

CKPT = os.environ.get("AE_CKPT", "checkpoints_ae_v2/lm_best.pt")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SECS = 6.0


def find_audio():
    cand = []
    for ext in ("*.flac", "*.wav", "*.mp3", "*.ogg", "*.aac"):
        cand += glob.glob(f"instrumentals/**/{ext}", recursive=True)
    cand = [c for c in cand if os.path.isfile(c)]
    if not cand:
        return None
    random.seed(0)
    return random.sample(cand, k=min(3, len(cand)))


def load_ae(ckpt_path):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ckpt["model"]
    # Infer config from weights
    latent_proj_w = sd["latent_proj.weight"]
    ae_d_model = latent_proj_w.size(1)
    ae_latent_dim = latent_proj_w.size(0) // 2
    # n_blocks: max index in enc_blocks + 1
    enc_idx = [int(k.split(".")[1]) for k in sd if k.startswith("enc_blocks.")]
    n_blocks = max(enc_idx) + 1 if enc_idx else 2
    # downsample: detect strides — assume 2 by default (LatentAEConfig default)
    cfg = LatentAEConfig(d_model=ae_d_model, latent_dim=ae_latent_dim,
                         downsample=2, n_blocks=n_blocks)
    ae = LatentAE(cfg)
    ae.load_state_dict(sd)
    ae.eval().to(DEVICE)
    print(f"AE loaded: d_model={ae_d_model} latent_dim={ae_latent_dim} "
          f"n_blocks={n_blocks} downsample={cfg.downsample} "
          f"params={ae.num_params()/1e6:.1f}M")
    return ae


def rms(x):
    return x.pow(2).mean().sqrt().item()


def si_sdr(ref, est, eps=1e-8):
    # scale-invariant SDR
    ref = ref - ref.mean()
    est = est - est.mean()
    alpha = (est * ref).sum() / (ref.pow(2).sum() + eps)
    target = alpha * ref
    noise = est - target
    return (10 * torch.log10((target.pow(2).sum() + eps)
                             / (noise.pow(2).sum() + eps))).item()


def centroid_proxy(x, sr=24000, n_fft=2048):
    # simple spectral centroid via torch STFT
    X = torch.stft(x, n_fft, return_complex=True, window=torch.hann_window(n_fft, device=x.device))
    mag = X.abs()
    freqs = torch.linspace(0, sr/2, mag.size(-2))
    sc = (freqs.unsqueeze(-1) * mag).sum(-2) / (mag.sum(-2) + 1e-8)
    return sc.mean().item()


def eval_one(path, ae):
    wav, sr = load_audio(path, sample_rate=24000)
    n = int(SECS * sr)
    if wav.shape[-1] < n:
        return None
    wav = wav[..., :n].to(DEVICE)            # [1, T]
    A = wav.squeeze(0)                        # [T]

    # --- DAC codes ---
    codes = encode_audio(wav, 24000, device=DEVICE)   # [1, n_q, T_frames]
    B = decode_audio(codes, 24000, device=DEVICE).squeeze(0)  # DAC-only round-trip
    # match lengths
    L = min(A.shape[-1], B.shape[-1])
    A_l, B_l = A[:L], B[:L]

    # --- AE round-trip ---
    toks = codes.squeeze(0).t().contiguous().unsqueeze(0).to(DEVICE)  # [1, T_frames, n_q]
    with torch.no_grad():
        mu, logvar, z = ae.encode(toks)
        logits = ae.decode(z, T_target=toks.size(1))        # [1, T, n_q, vocab]
    codes_ae = logits.argmax(-1)                            # [1, T, n_q]
    codes_ae_b = codes_ae[0].t().contiguous().unsqueeze(0)  # [1, n_q, T]
    # per-codebook token accuracy vs DAC codes
    accs = []
    for k in range(LM_N_CODEBOOKS):
        correct = (codes_ae_b[0, k] == codes[0, k].to(DEVICE)).float().mean().item()
        accs.append(correct)
    C = decode_audio(codes_ae_b, 24000, device=DEVICE).squeeze(0)
    L = min(A_l.shape[-1], C.shape[-1])
    A_l, B_l, C_l = A_l[:L].cpu(), B_l[:L].cpu(), C[:L].cpu()

    return {
        "path": Path(path).name[:40],
        "rms_A": rms(A_l), "rms_B": rms(B_l), "rms_C": rms(C_l),
        "sdr_AB": si_sdr(A_l, B_l), "sdr_AC": si_sdr(A_l, C_l), "sdr_BC": si_sdr(B_l, C_l),
        "sc_A": centroid_proxy(A_l), "sc_B": centroid_proxy(B_l), "sc_C": centroid_proxy(C_l),
        "accs": accs,
        "mean_acc": float(np.mean(accs)),
        "A": A_l, "B": B_l, "C": C_l,
    }


def main():
    ae = load_ae(CKPT)
    files = find_audio()
    if not files:
        print("no audio found"); return
    print(f"evaluating {len(files)} clips, {SECS}s each, device={DEVICE}\n")
    print(f"{'clip':40s} | {'sdr_AB':>7s} {'sdr_AC':>7s} {'sdr_BC':>7s} | "
          f"{'acc0':>5s} {'acc1':>5s} {'acc2':>5s} {'acc3':>5s} {'acc4':>5s} {'acc5':>5s} | "
          f"{'mean':>5s}")
    print("-"*120)
    results = []
    for f in files:
        r = eval_one(f, ae)
        if r is None:
            print(f"{Path(f).name[:40]:40s} | too short"); continue
        accs = r["accs"]
        print(f"{r['path']:40s} | {r['sdr_AB']:7.2f} {r['sdr_AC']:7.2f} {r['sdr_BC']:7.2f} | "
              f"{accs[0]:5.2f} {accs[1]:5.2f} {accs[2]:5.2f} {accs[3]:5.2f} {accs[4]:5.2f} {accs[5]:5.2f} | "
              f"{r['mean_acc']:5.2f}")
        results.append(r)
    if results:
        # Save A/B/C wavs from the first clip for listening
        r0 = results[0]
        outdir = Path("bench/eval_ae_out"); outdir.mkdir(exist_ok=True)
        for tag, sig in [("A_orig", r0["A"]), ("B_dac", r0["B"]), ("C_dac_ae", r0["C"])]:
            save_audio(sig, str(outdir / f"{tag}.wav"), 24000)
        print(f"saved A/B/C wavs to {outdir}/")
        print("-"*120)
        del r0["A"]; del r0["B"]; del r0["C"]
        n = len(results)
        print(f"{'MEAN':40s} | "
              f"{sum(r['sdr_AB'] for r in results)/n:7.2f} "
              f"{sum(r['sdr_AC'] for r in results)/n:7.2f} "
              f"{sum(r['sdr_BC'] for r in results)/n:7.2f} | "
              f"{'':30s} | {sum(r['mean_acc'] for r in results)/n:5.2f}")
        print(f"\nA=original  B=DAC-only  C=DAC+AE")
        print(f"B vs A is the codec ceiling; C vs A adds AE damage.")
        print(f"  AE-only damage (sdr_BC) ≈ {sum(r['sdr_BC'] for r in results)/n:.2f} dB")
        print(f"  Total C-vs-A loss vs DAC-vs-A loss: "
              f"{sum(r['sdr_AB'] for r in results)/n:.2f} -> "
              f"{sum(r['sdr_AC'] for r in results)/n:.2f} dB "
              f"(AE costs {sum(r['sdr_AB'] for r in results)/n - sum(r['sdr_AC'] for r in results)/n:.2f} dB)")


if __name__ == "__main__":
    main()