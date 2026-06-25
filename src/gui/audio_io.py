from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf


def tensor_to_numpy(wav: "torch.Tensor") -> np.ndarray:
    wav = wav.squeeze().cpu().numpy().astype(np.float32)
    return wav


def save_wav(wav_np: np.ndarray, path: str | Path, sample_rate: int = 24000) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    wav_np = np.clip(wav_np, -1.0, 1.0)
    sf.write(str(path), wav_np, sample_rate)
