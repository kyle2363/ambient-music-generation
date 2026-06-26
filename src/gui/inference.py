from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

from ..model import AudioLM, ModelConfig
from ..generate import generate_audio
from ..train import TrainConfig


# Checkpoints from train.py pickle TrainConfig as __main__.TrainConfig.
# Allow it through PyTorch's weights_only unpickler.
torch.serialization.add_safe_globals([(TrainConfig, "__main__.TrainConfig"), TrainConfig])
# Also inject into __main__ so find_class can resolve it.
setattr(sys.modules.get("__main__", sys.modules["builtins"]), "TrainConfig", TrainConfig)

_model_cache: dict[str, AudioLM] = {}

CHECKPOINT_DIR = Path(__file__).resolve().parent.parent.parent / "checkpoints"


def get_available_checkpoints() -> list[str]:
    if not CHECKPOINT_DIR.exists():
        return []
    files = sorted(CHECKPOINT_DIR.glob("*.pt"), key=lambda f: f.stat().st_mtime, reverse=True)
    return [str(f) for f in files]


def load_checkpoint(path: str | Path, device: str = "cpu", use_ema: bool = False) -> AudioLM:
    path = str(Path(path).resolve())
    if path in _model_cache and not use_ema:
        model = _model_cache[path].to(device)
        return model

    ckpt = torch.load(path, map_location=device)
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
    model: AudioLM,
    seconds: float = 10.0,
    temperature: float = 1.0,
    top_k: int = 0,
    top_p: float = 0.9,
    seed: int | None = None,
    device: str = "cpu",
) -> np.ndarray:
    n_q = model.config.n_codebooks
    n_frames = int(seconds * 75)
    n_tokens = (n_frames + n_q - 1) * n_q
    if n_tokens > model.config.max_seq_len:
        max_s = (model.config.max_seq_len) / (75 * n_q)
        raise ValueError(
            f"Requested {seconds:.1f}s exceeds model context "
            f"({model.config.max_seq_len} tokens, ~{max_s:.1f}s max)."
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
    )
    wav = wav.squeeze(0).cpu().numpy().astype(np.float32)
    return wav
