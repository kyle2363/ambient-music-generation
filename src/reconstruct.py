"""
reconstruct.py — Compare DAC round-trip vs AE reconstruction side-by-side.

Usage:
    python -m src.reconstruct --checkpoint checkpoints_ae/lm_best.pt --in instrumentals/some_track.mp3 --out results/
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

from .encode import (
    SAMPLE_RATE, LM_N_CODEBOOKS, CODEBOOK_SIZE,
    load_audio, encode_audio, decode_audio, save_audio,
)
from .latent_ae import LatentAE, LatentAEConfig
from .train import TrainConfig


def reconstruct(
    checkpoint: str,
    audio_path: str,
    out: str = ".",
    device: str = "cuda",
    use_ema: bool = True,
    seed: int = 42,
) -> None:
    torch.manual_seed(seed)

    # --- Unpickle safety (same as gui/inference.py) ---
    torch.serialization.add_safe_globals([(TrainConfig, "__main__.TrainConfig"), TrainConfig])
    setattr(sys.modules.get("__main__", sys.modules["builtins"]), "TrainConfig", TrainConfig)

    # --- Load checkpoint ---
    ckpt = torch.load(checkpoint, map_location=device)
    train_cfg: TrainConfig = ckpt["config"]
    state = ckpt.get("ema_model" if use_ema else "model", ckpt["model"])

    # --- Build AE ---
    ae_cfg = LatentAEConfig(
        latent_dim=train_cfg.ae_latent_dim,
        d_model=getattr(train_cfg, 'ae_d_model', 1280),
        kl_beta=train_cfg.ae_kl_beta,
        downsample=getattr(train_cfg, 'ae_downsample', 2),
        n_blocks=getattr(train_cfg, "ae_n_blocks", 2),
    )
    model = LatentAE(ae_cfg).to(device)
    model.eval()

    # Strip _orig_mod. prefix from compiled checkpoints
    state = {k.replace("_orig_mod.", ""): v for k, v in state.items()}
    model.load_state_dict(state)
    print(f"Loaded AE checkpoint (step {ckpt.get('step', '?')}, val_loss {ckpt.get('val_loss', 0.0):.4f})")

    # --- Load audio & encode ---
    wav, sr = load_audio(audio_path, sample_rate=SAMPLE_RATE)
    # Truncate to first 2 minutes (120 s)
    max_samples = 120 * sr
    if wav.shape[-1] > max_samples:
        wav = wav[..., :max_samples]
    codes = encode_audio(wav, sr, device=device)          # [1, n_q, T_frames]
    print(f"Audio: {codes.shape[-1]} frames = {codes.shape[-1] / 75:.1f}s")

    # --- DAC reference decode ---
    ref_wav = decode_audio(codes, sample_rate=SAMPLE_RATE, device=device)

    # --- AE forward ---
    codes_btq = codes.permute(0, 2, 1).contiguous()       # [1, T_frames, n_q]
    codes_btq = codes_btq.to(device)
    with torch.no_grad():
        logits, _, _ = model(codes_btq)                   # [1, T, n_q, vocab]
    recon_codes_btq = logits.argmax(dim=-1)               # [1, T, n_q]
    recon_codes = recon_codes_btq.permute(0, 2, 1).contiguous().cpu()  # [1, n_q, T]

    # --- AE decode ---
    ae_wav = decode_audio(recon_codes, sample_rate=SAMPLE_RATE, device=device)

    # --- Save ---
    stem = Path(audio_path).stem
    out_path = Path(out)
    out_path.mkdir(parents=True, exist_ok=True)

    ref_path = out_path / f"{stem}_dac_only.wav"
    ae_path = out_path / f"{stem}_ae_recon.wav"
    save_audio(ref_wav, str(ref_path), sample_rate=SAMPLE_RATE)
    save_audio(ae_wav, str(ae_path), sample_rate=SAMPLE_RATE)

    print(f"Saved:\n  DAC: {ref_path}\n  AE:  {ae_path}")


def _cli() -> None:
    import argparse
    parser = argparse.ArgumentParser(description="AE vs DAC round-trip comparison")
    parser.add_argument("--checkpoint", required=True, help="AE checkpoint .pt path")
    parser.add_argument("--in", dest="audio_path", required=True, help="Input audio file")
    parser.add_argument("--out", default=".", help="Output directory for WAVs")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--no-ema", action="store_false", dest="use_ema",
                        help="Use raw model instead of EMA")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    reconstruct(**vars(args))


if __name__ == "__main__":
    _cli()
