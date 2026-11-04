"""Pick a few random instrumentals, encode/decode with AE, truncated to 2 min."""
from __future__ import annotations

import sys, random
from pathlib import Path

import torch

from src.encode import SAMPLE_RATE, LM_N_CODEBOOKS, CODEBOOK_SIZE, load_audio, encode_audio, decode_audio, save_audio
from src.latent_ae import LatentAE, LatentAEConfig
from src.train import TrainConfig as _TrainConfig

torch.serialization.add_safe_globals([_TrainConfig])
setattr(sys.modules.get("__main__", sys.modules["builtins"]), "TrainConfig", _TrainConfig)
TrainConfig = _TrainConfig

DEVICE = "cuda"
MAX_FRAMES = 9000          # 2 minutes @ 75 Hz
CHECKPOINT = "checkpoints_ae/lm_best.pt"
OUT = "ae_recons"
OUT_DIR = Path(OUT)
OUT_DIR.mkdir(exist_ok=True)

# --- Load AE ---
ckpt = torch.load(CHECKPOINT, map_location=DEVICE, weights_only=False)
train_cfg: TrainConfig = ckpt["config"]
state = ckpt.get("ema_model", ckpt["model"])
state = {k.replace("_orig_mod.", ""): v for k, v in state.items()}

ae_cfg = LatentAEConfig(latent_dim=train_cfg.ae_latent_dim, downsample=train_cfg.ae_downsample)
model = LatentAE(ae_cfg).to(DEVICE)
model.eval()
model.load_state_dict(state)
print(f"AE loaded (step {ckpt.get('step','?')}) | {sum(p.numel() for p in model.parameters()):,} params")

# --- Find audio files ---
audio_exts = {"*.aac", "*.mp3", "*.flac", "*.wav", "*.ogg"}
all_files = []
for ext in audio_exts:
    all_files.extend(Path("instrumentals").rglob(ext))
random.seed(42)
selected = random.sample(all_files, min(5, len(all_files)))
print(f"\nSelected {len(selected)} files:")

for audio_path in selected:
    stem = audio_path.stem
    out_stem = OUT_DIR / stem

    wav, sr = load_audio(str(audio_path), sample_rate=SAMPLE_RATE)
    if wav.size(-1) > MAX_FRAMES * 320:
        wav = wav[..., :MAX_FRAMES * 320]
    print(f"\n--- {stem} ({wav.size(-1)/SAMPLE_RATE:.1f}s) ---")

    codes = encode_audio(wav, sr, device=DEVICE)          # [1, n_q, T]
    n_frames = codes.shape[-1]
    print(f"  DAC codes: {n_frames} frames")

    codes_btq = codes.permute(0, 2, 1).contiguous().to(DEVICE)

    with torch.no_grad():
        logits, mu, logvar = model(codes_btq)
    recon = logits.argmax(dim=-1).permute(0, 2, 1).contiguous().cpu()

    ref_wav = decode_audio(codes, sample_rate=SAMPLE_RATE, device=DEVICE)
    ae_wav = decode_audio(recon, sample_rate=SAMPLE_RATE, device=DEVICE)

    ref_path = out_stem.with_name(f"{stem}_dac_ref.wav")
    ae_path = out_stem.with_name(f"{stem}_ae_recon.wav")
    save_audio(ref_wav, str(ref_path), sample_rate=SAMPLE_RATE)
    save_audio(ae_wav, str(ae_path), sample_rate=SAMPLE_RATE)
    print(f"  Saved: {ref_path.name}, {ae_path.name}")
