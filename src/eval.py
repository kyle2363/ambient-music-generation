"""
eval.py — Objective quality metrics for generated audio.

Currently:
  - Fréchet Audio Distance (FAD) via VGGish features.

Usage:
  # One-time: precompute reference stats from your training audio
  python -m src.eval --precompute-ref --audio_dir train_data

  # Evaluate a generated WAV against cached reference stats
  python -m src.eval --generated out.wav
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torchaudio

from .encode import load_audio, SAMPLE_RATE

# FAD reference cache location
FAD_REF_CACHE = Path("data/fad_ref_stats.npz")
FAD_INDEX_CACHE = Path("data/fad_file_index.json")


def _safe_name(path: Path) -> str:
    """Return ASCII-safe filename for console printing."""
    try:
        return path.name.encode("ascii", errors="replace").decode("ascii")
    except Exception:
        return path.stem.encode("ascii", errors="replace").decode("ascii")

# ---------------------------------------------------------------------------
#  VGGish helpers (lazy-loaded model for eval)
# ---------------------------------------------------------------------------
_VGGISH_MODEL: torch.nn.Module | None = None


def _get_vggish(device: str = "cpu") -> torch.nn.Module:
    global _VGGISH_MODEL
    if _VGGISH_MODEL is None:
        from torchvggish import vggish as _build_vggish
        _VGGISH_MODEL = _build_vggish(postprocess=False)
        _VGGISH_MODEL.eval()
    _VGGISH_MODEL = _VGGISH_MODEL.to(device)
    return _VGGISH_MODEL


def _compute_embeddings(
    wav: torch.Tensor,
    sample_rate: int,
    device: str = "cpu",
) -> np.ndarray:
    """Run VGGish on a waveform tensor ``[1, T]`` or ``[T]``.

    Returns ``[N, 128]`` numpy array — one 128-d embedding per 0.96 s window.
    """
    model = _get_vggish(device)
    if wav.ndim == 2:
        wav = wav[0]
    audio_np = wav.cpu().numpy().astype(np.float32)

    from torchvggish import waveform_to_examples as _w2e
    specs = _w2e(audio_np, sample_rate, return_tensor=True)
    specs = specs.to(device)
    with torch.no_grad():
        emb = model(specs)
    return emb.cpu().numpy().astype(np.float64)


def _compute_embeddings_file(path: str | Path, device: str = "cpu",
                              max_seconds: float = 30.0) -> np.ndarray:
    """Load an audio file and compute VGGish embeddings.

    Trims to *max_seconds* to avoid OOM on very long files.
    """
    wav, sr = load_audio(str(path), sample_rate=SAMPLE_RATE, mono=True)
    max_samples = int(max_seconds * sr)
    if wav.shape[-1] > max_samples:
        wav = wav[..., :max_samples]
        wav = wav.contiguous()
    return _compute_embeddings(wav, sr, device=device)


# ---------------------------------------------------------------------------
#  Fréchet distance
# ---------------------------------------------------------------------------
def _frechet_distance(
    mu1: np.ndarray, cov1: np.ndarray,
    mu2: np.ndarray, cov2: np.ndarray,
) -> float:
    """Fréchet distance between two multivariate Gaussians."""
    import warnings as _w
    from scipy.linalg import sqrtm as _sqrtm
    diff = mu1 - mu2
    cov_prod = cov1 @ cov2
    with _w.catch_warnings():
        _w.simplefilter("ignore")
        sqrt_cov = _sqrtm(cov_prod)
    if np.iscomplexobj(sqrt_cov):
        sqrt_cov = sqrt_cov.real
    return float(
        np.dot(diff, diff)
        + np.trace(cov1)
        + np.trace(cov2)
        - 2 * np.trace(sqrt_cov)
    )


# ---------------------------------------------------------------------------
#  Precompute reference statistics  (one-time)
# ---------------------------------------------------------------------------
def _find_audio_files(
    root: str | Path,
    extensions=(".mp3", ".wav", ".flac", ".ogg", ".aac", ".opus", ".m4a"),
) -> list[Path]:
    files: list[Path] = []
    root_p = Path(root)
    for ext in extensions:
        files.extend(root_p.rglob(f"*{ext}"))
    return sorted(files)


def _get_duration_seconds(path: Path) -> float | None:
    """Try to get audio duration without loading the full waveform.

    Returns None if duration can't be determined.
    """
    try:
        info = torchaudio.info(str(path))
        return info.num_frames / info.sample_rate
    except Exception:
        pass
    try:
        import librosa
        return float(librosa.get_duration(path=str(path)))
    except Exception:
        return None


def _compute_file_embeddings(
    path: Path,
    model: torch.nn.Module,
    device: str,
    max_seconds: float = 30.0,
) -> np.ndarray | None:
    """Load one audio file, compute VGGish embeddings, return ``[N, 128]`` or None."""
    try:
        wav, sr = load_audio(str(path), sample_rate=SAMPLE_RATE, mono=True)
    except Exception:
        return None
    max_samples = int(max_seconds * sr)
    if wav.shape[-1] > max_samples:
        wav = wav[..., :max_samples]
    audio_np = wav.squeeze(0).cpu().numpy().astype(np.float32)

    from torchvggish import waveform_to_examples as _w2e
    specs = _w2e(audio_np, sr, return_tensor=True)
    if specs.shape[0] == 0:
        return None

    specs = specs.to(device)
    with torch.no_grad():
        embs = model(specs)
    result = embs.cpu().numpy().astype(np.float64)

    del wav, audio_np, specs, embs
    torch.cuda.empty_cache()
    return result


def _save_file_index(
    audio_dir: Path,
    files: list[Path],
    max_duration: float,
    index_path: Path = FAD_INDEX_CACHE,
) -> None:
    """Save the filtered file list as a JSON index so filtering isn't re-done."""
    import json as _json
    rel_paths = [str(f.relative_to(audio_dir)) for f in files]
    data = {
        "audio_dir": str(audio_dir.resolve()),
        "max_duration": max_duration,
        "count": len(files),
        "files": rel_paths,
    }
    index_path.parent.mkdir(parents=True, exist_ok=True)
    with open(index_path, "w") as fh:
        _json.dump(data, fh, indent=2)


def _load_file_index(
    audio_dir: Path,
    max_duration: float,
    index_path: Path = FAD_INDEX_CACHE,
) -> list[Path] | None:
    """Load cached file index if it exists and matches current settings."""
    import json as _json
    if not index_path.exists():
        return None
    try:
        with open(index_path) as fh:
            data = _json.load(fh)
    except Exception:
        return None
    if data.get("audio_dir") != str(audio_dir.resolve()):
        return None
    if data.get("max_duration") != max_duration:
        return None
    return [audio_dir / p for p in data["files"]]


def precompute_ref_stats(
    audio_dir: str | Path,
    cache_path: str | Path = FAD_REF_CACHE,
    device: str = "cuda",
    max_files: int | None = None,
    max_duration: float = 600.0,
    rebuild_index: bool = False,
) -> Path:
    """Scan *audio_dir*, compute VGGish embeddings for every file,
    compute mean + covariance of the embedding population, and save to
    *cache_path* as ``.npz``.

    Skips files longer than *max_duration* seconds (default 10 min).

    The filtered file list is cached to ``data/fad_file_index.json`` so
    that duration checking is only done once. Pass ``rebuild_index=True``
    to force re-scanning.
    """
    import time as _time
    from tqdm import tqdm as _tqdm

    audio_dir_p = Path(audio_dir)
    valid = _load_file_index(audio_dir_p, max_duration) if not rebuild_index else None

    if valid is None:
        files = _find_audio_files(audio_dir)
        if max_files is not None:
            files = files[:max_files]
        if not files:
            msg = f"no audio files found under {audio_dir}"
            raise RuntimeError(msg)

        print("Checking durations ...")
        valid = []
        dur_skipped = 0
        for f in _tqdm(files, desc="Filtering", unit="file", ncols=80):
            dur = _get_duration_seconds(f)
            if dur is not None and dur > max_duration:
                dur_skipped += 1
            else:
                valid.append(f)
        print(f"{dur_skipped}/{len(files)} skipped by duration (> {max_duration}s)")
        _save_file_index(audio_dir_p, valid, max_duration)
    else:
        print(f"Loaded file index ({len(valid)} files)")

    if not valid:
        raise RuntimeError("no files within duration limit")

    if max_files is not None and len(valid) > max_files:
        valid = valid[:max_files]

    # Sequential audio loading + VGGish with per-file GPU cleanup
    model = _get_vggish(device)
    all_embs: list[np.ndarray] = []
    load_errors = 0
    start_t = _time.time()

    pbar = _tqdm(valid, desc="Processing", unit="file", ncols=80)
    for i, path in enumerate(pbar):
        emb = _compute_file_embeddings(path, model, device)
        if emb is None:
            load_errors += 1
            pbar.set_postfix(ok=len(all_embs), err=load_errors)
            continue
        all_embs.append(emb)
        pbar.set_postfix(ok=len(all_embs), err=load_errors)

        # Periodic full cleanup to avoid fragmentation
        if (i + 1) % 200 == 0:
            import gc as _gc
            _gc.collect()
            torch.cuda.empty_cache()

    pbar.close()
    elapsed = _time.time() - start_t

    if not all_embs:
        raise RuntimeError("no usable audio files found")

    embeddings = np.concatenate(all_embs, axis=0)
    print(f"Processed {len(all_embs)} files in {elapsed:.0f}s "
          f"({load_errors} load errors)")
    print(f"Total VGGish embeddings: {embeddings.shape[0]}  dim={embeddings.shape[1]}")

    mean = np.mean(embeddings, axis=0)
    cov = np.cov(embeddings, rowvar=False)

    cache_path = Path(cache_path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache_path, mean=mean, cov=cov)

    del model
    torch.cuda.empty_cache()

    print(f"FAD reference stats saved to {cache_path}")
    return cache_path


# ---------------------------------------------------------------------------
#  Load cached stats
# ---------------------------------------------------------------------------
def load_ref_stats(cache_path: str | Path = FAD_REF_CACHE) -> dict[str, np.ndarray]:
    data = np.load(cache_path)
    return {"mean": data["mean"], "cov": data["cov"]}


# ---------------------------------------------------------------------------
#  Compute FAD for one generated waveform
# ---------------------------------------------------------------------------
def compute_fad(
    wav: torch.Tensor,
    sample_rate: int,
    ref_stats: dict[str, np.ndarray] | str | Path | None = None,
    device: str = "cuda",
) -> float:
    """Compute FAD between *wav* and the reference distribution.

    Args:
        wav: waveform tensor ``[1, T]`` or ``[T]``.
        sample_rate: sample rate of *wav*.
        ref_stats: either a dict with keys ``"mean"``, ``"cov"``, a path
            to an ``.npz`` file, or ``None`` to use the default cache path.
    Returns:
        FAD score (lower = closer to reference distribution).
    """
    if ref_stats is None:
        ref_stats = load_ref_stats()
    elif isinstance(ref_stats, (str, Path)):
        ref_stats = load_ref_stats(ref_stats)

    emb = _compute_embeddings(wav, sample_rate, device=device)
    if emb.shape[0] == 0:
        raise RuntimeError("generated audio too short for VGGish (need >= 0.96 s)")

    gen_mean = np.mean(emb, axis=0)
    gen_cov = np.cov(emb, rowvar=False)

    return _frechet_distance(
        ref_stats["mean"], ref_stats["cov"],
        gen_mean, gen_cov,
    )


def compute_fad_from_file(
    path: str | Path,
    ref_stats: dict[str, np.ndarray] | str | Path | None = None,
    device: str = "cuda",
) -> float:
    """Convenience: load a WAV and compute FAD."""
    wav, sr = load_audio(str(path), sample_rate=SAMPLE_RATE)
    return compute_fad(wav, sr, ref_stats=ref_stats, device=device)


# ---------------------------------------------------------------------------
#  CLI
# ---------------------------------------------------------------------------
def _cli() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="FAD evaluation")
    parser.add_argument("--precompute-ref", action="store_true",
                        help="Precompute reference stats from audio_dir")
    parser.add_argument("--audio_dir", type=str, default="train_data",
                        help="Directory with reference audio (default: train_data)")
    parser.add_argument("--cache", type=str, default=str(FAD_REF_CACHE),
                        help="Where to save / load reference stats")
    parser.add_argument("--generated", type=str, default=None,
                        help="Generated WAV file to evaluate")
    parser.add_argument("--device", type=str,
                        default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    if args.precompute_ref:
        precompute_ref_stats(args.audio_dir, cache_path=args.cache, device=args.device)
        return

    if args.generated:
        fad = compute_fad_from_file(args.generated, ref_stats=args.cache, device=args.device)
        print(f"FAD: {fad:.4f}")
        return

    parser.print_help()


if __name__ == "__main__":
    _cli()
