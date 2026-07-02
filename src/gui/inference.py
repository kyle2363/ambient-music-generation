from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

from ..model import AudioLM, ModelConfig, CoarseToFineAudioLM
from ..encode import FRAME_RATE
from ..generate import generate_audio
from ..train import TrainConfig


# Checkpoints from train.py pickle TrainConfig as __main__.TrainConfig.
# Allow it through PyTorch's weights_only unpickler.
torch.serialization.add_safe_globals([(TrainConfig, "__main__.TrainConfig"), TrainConfig])
# Also inject into __main__ so find_class can resolve it.
setattr(sys.modules.get("__main__", sys.modules["builtins"]), "TrainConfig", TrainConfig)

ModelT = AudioLM | CoarseToFineAudioLM
_model_cache: dict[str, ModelT] = {}

CHECKPOINT_DIR = Path(__file__).resolve().parent.parent.parent / "checkpoints"


def get_available_checkpoints() -> list[str]:
    if not CHECKPOINT_DIR.exists():
        return []
    files = sorted(CHECKPOINT_DIR.glob("*.pt"), key=lambda f: f.stat().st_mtime, reverse=True)
    return [str(f) for f in files]


def load_checkpoint(path: str | Path, device: str = "cpu", use_ema: bool = False) -> ModelT:
    path = str(Path(path).resolve())
    if path in _model_cache and not use_ema:
        model = _model_cache[path].to(device)
        return model

    ckpt = torch.load(path, map_location=device)
    if "coarse" in ckpt:
        train_cfg = ckpt.get("config", None)
        n_coarse = train_cfg.coarse_codebooks if train_cfg else 2
        n_fine = train_cfg.fine_codebooks if train_cfg else 4
        coarse_cfg = ModelConfig(n_codebooks=n_coarse)
        fine_cfg = ModelConfig(
            n_codebooks=n_fine,
            d_model=coarse_cfg.d_model,
            n_heads=coarse_cfg.n_heads,
            n_kv_heads=coarse_cfg.n_kv_heads,
            n_layers=coarse_cfg.n_layers // 2,
            d_ff=coarse_cfg.d_ff,
            dropout=coarse_cfg.dropout,
            max_seq_len=coarse_cfg.max_seq_len,
            vocab_size=coarse_cfg.vocab_size,
            rope_theta=coarse_cfg.rope_theta,
            tie_weights=coarse_cfg.tie_weights,
        )
        model = CoarseToFineAudioLM(coarse_config=coarse_cfg, fine_config=fine_cfg).to(device)
        if use_ema and "ema_model" in ckpt:
            sd = ckpt["ema_model"]
            if any(k.startswith("_orig_mod.") for k in sd):
                sd = {k.replace("_orig_mod.", "", 1): v for k, v in sd.items()}
            model.load_state_dict(sd)
        else:
            model.coarse.load_state_dict(ckpt["coarse"])
            model.fine.load_state_dict(ckpt["fine"])
    else:
        model = AudioLM(ModelConfig()).to(device)
        state_dict = ckpt["ema_model"] if (use_ema and "ema_model" in ckpt) else ckpt["model"]
        if any(k.startswith("_orig_mod.") for k in state_dict):
            state_dict = {k.replace("_orig_mod.", "", 1): v for k, v in state_dict.items()}
        model.load_state_dict(state_dict)
    model.eval()
    if not use_ema:
        _model_cache[path] = model
    return model


def run_generate(
    model: ModelT,
    seconds: float = 10.0,
    temperature: float = 1.0,
    top_k: int = 0,
    top_p: float = 0.9,
    seed: int | None = None,
    device: str = "cpu",
    rep_penalty: float = 1.0,
) -> np.ndarray:
    n_q = model.config.n_codebooks
    n_frames = int(seconds * FRAME_RATE)
    if n_frames > model.config.max_seq_len:
        max_s = model.config.max_seq_len / FRAME_RATE
        raise ValueError(
            f"Requested {seconds:.1f}s exceeds model context "
            f"({model.config.max_seq_len} frames, ~{max_s:.1f}s max)."
        )

    if seed is not None:
        torch.manual_seed(seed)

    wav = generate_audio(
        model,
        seconds=seconds,
        n_q=n_q,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        device=device,
        rep_penalty=rep_penalty,
    )
    wav = wav.squeeze(0).cpu().numpy().astype(np.float32)
    return wav
