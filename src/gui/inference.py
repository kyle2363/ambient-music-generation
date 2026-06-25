from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from ..model import AudioLM, ModelConfig
from ..generate import generate_audio

torch.serialization.add_safe_globals([ModelConfig])


_model_cache: dict[str, AudioLM] = {}

CHECKPOINT_DIR = Path(__file__).resolve().parent.parent.parent / "checkpoints"


def get_available_checkpoints() -> list[str]:
    if not CHECKPOINT_DIR.exists():
        return []
    files = sorted(CHECKPOINT_DIR.glob("*.pt"), key=lambda f: f.stat().st_mtime, reverse=True)
    return [str(f) for f in files]


def load_checkpoint(path: str | Path, device: str = "cpu") -> AudioLM:
    path = str(Path(path).resolve())
    if path in _model_cache:
        model = _model_cache[path].to(device)
        return model

    ckpt = torch.load(path, map_location=device)
    if "config" not in ckpt:
        raise ValueError(
            "Checkpoint missing 'config' key. This is not a valid AudioLM checkpoint."
        )
    config = ckpt["config"]
    if isinstance(config, dict):
        config = ModelConfig(**config)
    model = AudioLM(config).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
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
