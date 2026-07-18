from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

from ..model import AudioLM, ModelConfig, CoarseToFineAudioLM, infer_model_config_from_sd
from ..dit import DiT, DiTConfig
from ..latent_ae import LatentAE, LatentAEConfig
from ..encode import FRAME_RATE
from ..generate import generate_audio, sample_diffusion, decode_from_z
from ..train import TrainConfig


# Checkpoints from train.py pickle TrainConfig as __main__.TrainConfig.
# Allow it through PyTorch's weights_only unpickler.
torch.serialization.add_safe_globals([(TrainConfig, "__main__.TrainConfig"), TrainConfig])
# Also inject into __main__ so find_class can resolve it.
setattr(sys.modules.get("__main__", sys.modules["builtins"]), "TrainConfig", TrainConfig)

ModelT = AudioLM | CoarseToFineAudioLM | DiT
_model_cache: dict[str, ModelT] = {}
_ae_cache: dict[str, LatentAE] = {}

CHECKPOINT_DIR = Path(__file__).resolve().parent.parent.parent / "checkpoints"
ARTIST_MAP_PATH = CHECKPOINT_DIR.parent / "data" / "encoded_cache" / "artist_map.json"


def get_artist_list() -> list[str]:
    """Return sorted list of artist names from artist_map.json, or empty list."""
    p = ARTIST_MAP_PATH
    if not p.exists():
        p = Path("data/encoded_cache/artist_map.json")
    if not p.exists():
        return []
    try:
        with open(p) as fh:
            stem_to_artists = json.load(fh)
        names = {"__unknown__"}
        for v in stem_to_artists.values():
            artists = v if isinstance(v, list) else [v]
            names.update(artists)
        return sorted(names)
    except Exception:
        return []


def resolve_artist_name(name: str | None) -> int | None:
    """Convert artist name to artist ID (same scheme as AudioCodeDataset), or None."""
    if name is None or name == "__unknown__":
        return None
    p = ARTIST_MAP_PATH
    if not p.exists():
        p = Path("data/encoded_cache/artist_map.json")
    if not p.exists():
        return None
    try:
        with open(p) as fh:
            stem_to_artists = json.load(fh)
        names = {"__unknown__"}
        for v in stem_to_artists.values():
            artists = v if isinstance(v, list) else [v]
            names.update(artists)
        sorted_names = sorted(names)
        name_to_id = {n: i for i, n in enumerate(sorted_names)}
        artist_id = name_to_id.get(name)
        if artist_id is None:
            lc = {k.lower(): v for k, v in name_to_id.items()}
            artist_id = lc.get(name.lower())
        if artist_id is not None and artist_id > 0:
            return artist_id
        return None
    except Exception:
        return None


def get_available_checkpoints(directory: str | Path | None = None) -> list[str]:
    d = Path(directory) if directory else CHECKPOINT_DIR
    if not d.exists():
        return []
    files = sorted(d.glob("*.pt"), key=lambda f: f.stat().st_mtime, reverse=True)
    return [str(f) for f in files]


def get_available_ae_checkpoints(directory: str | Path | None = None) -> list[str]:
    d = Path(directory) if directory else CHECKPOINT_DIR
    if not d.exists():
        return []
    files = sorted(d.glob("ae*.pt"), key=lambda f: f.stat().st_mtime, reverse=True)
    return [str(f) for f in files]


def detect_checkpoint_type(path: str | Path) -> str:
    """Peek at checkpoint keys to determine model type without loading weights.

    Returns one of: 'dit', 'two_stage', 'single'.
    """
    try:
        ckpt = torch.load(str(path), map_location="cpu", weights_only=False)
        if "dit" in ckpt:
            return "dit"
        if "coarse" in ckpt:
            return "two_stage"
        return "single"
    except Exception:
        return "single"


def _strip_orig_mod(sd: dict) -> dict:
    if any(k.startswith("_orig_mod.") for k in sd):
        return {k.replace("_orig_mod.", "", 1): v for k, v in sd.items()}
    return sd


def _find_ae_checkpoint(dit_path: str | Path) -> str | None:
    """Try to find an AE checkpoint sibling to the DiT checkpoint."""
    dit_path = Path(dit_path)
    candidates = [
        dit_path.parent / "ae_best.pt",
        dit_path.parent / "ae_last.pt",
    ]
    for c in candidates:
        if c.exists():
            return str(c)
    return None


def load_ae_checkpoint(path: str | Path, device: str = "cpu",
                       ae_config: dict | None = None) -> LatentAE:
    """Load a LatentAE from a standalone AE checkpoint."""
    path = str(Path(path).resolve())
    if path in _ae_cache:
        return _ae_cache[path].to(device)

    ckpt = torch.load(path, map_location=device, weights_only=False)
    sd = ckpt.get("model", ckpt)
    sd = _strip_orig_mod(sd)

    # Try to build config from the AE checkpoint's own TrainConfig first,
    # then fall back to the ae_config dict from the DiT checkpoint,
    # then infer from weight shapes.
    train_cfg = ckpt.get("config")
    cfg_kwargs: dict = {}
    if train_cfg and hasattr(train_cfg, "ae_d_model"):
        cfg_kwargs = dict(
            d_model=train_cfg.ae_d_model,
            latent_dim=train_cfg.ae_latent_dim,
            downsample=train_cfg.ae_downsample,
            n_blocks=getattr(train_cfg, "ae_n_blocks", 2),
        )
    elif ae_config:
        cfg_kwargs = dict(
            d_model=ae_config.get("d_model", 1024),
            latent_dim=ae_config.get("latent_dim", 768),
            downsample=ae_config.get("downsample", 2),
            n_blocks=ae_config.get("n_blocks", 2),
        )
    # Override config from actual weight shapes when possible
    if "token_emb.weight" in sd:
        cfg_kwargs["d_model"] = sd["token_emb.weight"].shape[1]
        cfg_kwargs["vocab_size"] = sd["token_emb.weight"].shape[0]
    if "latent_unproj.weight" in sd:
        cfg_kwargs["latent_dim"] = sd["latent_unproj.weight"].shape[1]

    cfg = LatentAEConfig(**cfg_kwargs)
    ae = LatentAE(cfg).to(device)
    ae.load_state_dict(sd)
    ae.eval()
    _ae_cache[path] = ae
    return ae


def _model_config_from_trainconfig(train_cfg) -> dict:
    """Extract ModelConfig kwargs from a TrainConfig checkpoint entry."""
    if train_cfg is None:
        return {}
    for attr in ("d_model", "n_heads", "n_kv_heads"):
        if not hasattr(train_cfg, attr):
            return {}
    kwargs = dict(
        d_model=train_cfg.d_model,
        n_heads=train_cfg.n_heads,
        n_kv_heads=train_cfg.n_kv_heads,
        n_layers=getattr(train_cfg, "n_layers", 10),
        d_ff=getattr(train_cfg, "d_ff", 6144),
    )
    return kwargs


def load_checkpoint(path: str | Path, device: str = "cpu",
                    use_ema: bool = False,
                    ae_path: str | None = None) -> tuple[ModelT, LatentAE | None]:
    """Load a model checkpoint.

    Returns (model, ae) where ae is None for non-diffusion checkpoints.
    """
    path = str(Path(path).resolve())
    cache_key = f"{path}|ema={use_ema}"
    if cache_key in _model_cache:
        model = _model_cache[cache_key].to(device)
        # Return cached AE if this is a diffusion checkpoint
        ae = _ae_cache.get(path + "|ae")
        if ae is not None:
            ae = ae.to(device)
        return model, ae

    ckpt = torch.load(path, map_location=device, weights_only=False)

    if "dit" in ckpt:
        # --- Diffusion checkpoint ---
        ae_cfg_dict = ckpt.get("ae_config", {})
        # Infer latent_dim from actual weights when possible,
        # because ae_config.latent_dim is the AE's dim, not necessarily the DiT's.
        dit_sd = _strip_orig_mod(ckpt.get("dit", {}))
        if "input_proj.weight" in dit_sd:
            latent_dim = dit_sd["input_proj.weight"].shape[1]
        else:
            latent_dim = ae_cfg_dict.get("latent_dim", 768)
        dit_cfg = DiTConfig(latent_dim=latent_dim)
        model = DiT(dit_cfg).to(device)

        sd = _strip_orig_mod(ckpt["dit"])
        if use_ema and "ema_model" in ckpt:
            sd = _strip_orig_mod(ckpt["ema_model"])
        model.load_state_dict(sd)
        model.eval()

        # Load AE from separate checkpoint
        ae: LatentAE | None = None
        resolved_ae_path = ae_path or _find_ae_checkpoint(path)
        if resolved_ae_path:
            try:
                ae = load_ae_checkpoint(resolved_ae_path, device, ae_cfg_dict)
                _ae_cache[path + "|ae"] = ae
            except Exception as e:
                print(f"Warning: could not load AE checkpoint {resolved_ae_path}: {e}")

        _model_cache[cache_key] = model
        return model, ae

    elif "coarse" in ckpt:
        # --- Two-stage AR checkpoint ---
        train_cfg = ckpt.get("config", None)
        n_coarse = train_cfg.coarse_codebooks if train_cfg else 2
        n_fine = train_cfg.fine_codebooks if train_cfg else 4
        coarse_sd = ckpt.get("coarse", {})
        coarse_kwargs = _model_config_from_trainconfig(train_cfg) if train_cfg else {}
        if not coarse_kwargs:
            coarse_kwargs = infer_model_config_from_sd(coarse_sd) if coarse_sd else {}
        coarse_kwargs.pop("n_codebooks", None)
        coarse_kwargs.pop("num_artists", None)
        coarse_cfg = ModelConfig(n_codebooks=n_coarse, **coarse_kwargs)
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
            sd = _strip_orig_mod(ckpt["ema_model"])
            model.load_state_dict(sd)
        else:
            model.coarse.load_state_dict(ckpt["coarse"])
            model.fine.load_state_dict(ckpt["fine"])
    else:
        # --- Single-stage AR checkpoint ---
        state_dict = ckpt["ema_model"] if (use_ema and "ema_model" in ckpt) else ckpt["model"]
        state_dict = _strip_orig_mod(state_dict)
        train_cfg = ckpt.get("config")
        if train_cfg and hasattr(train_cfg, "d_model"):
            cfg_kwargs = _model_config_from_trainconfig(train_cfg)
            if "delay_emb.weight" in state_dict:
                cfg_kwargs["n_codebooks"] = state_dict["delay_emb.weight"].shape[0]
            if "artist_emb.weight" in state_dict:
                cfg_kwargs["num_artists"] = state_dict["artist_emb.weight"].shape[0]
            if "melody_head.weight" in state_dict:
                cfg_kwargs["use_melody_head"] = True
        else:
            cfg_kwargs = infer_model_config_from_sd(state_dict)
        model = AudioLM(ModelConfig(**cfg_kwargs)).to(device)
        model.load_state_dict(state_dict, strict=False)

    model.eval()
    if not use_ema:
        _model_cache[cache_key] = model
    return model, None


def run_generate(
    model: AudioLM | CoarseToFineAudioLM,
    seconds: float = 10.0,
    temperature: float = 1.0,
    top_k: int = 0,
    top_p: float = 0.9,
    seed: int | None = None,
    device: str = "cpu",
    rep_penalty: float = 1.0,
    n_decode_codebooks: int | None = None,
    artist_id: int | None = None,
    guidance_scale: float = 1.0,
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
        n_decode_codebooks=n_decode_codebooks,
        artist_id=artist_id,
        guidance_scale=guidance_scale,
    )
    wav = wav.squeeze(0).cpu().numpy().astype(np.float32)
    return wav


def run_diffusion_generate(
    dit: DiT,
    ae: LatentAE,
    latent_scale: float,
    seconds: float = 10.0,
    n_steps: int = 30,
    seed: int | None = None,
    device: str = "cpu",
) -> np.ndarray:
    if seed is not None:
        torch.manual_seed(seed)

    z = sample_diffusion(dit, ae, latent_scale, seconds=seconds,
                         n_steps=n_steps, device=device)
    wav = decode_from_z(z, ae, seconds=seconds, device=device)
    wav = wav.squeeze(0).cpu().numpy().astype(np.float32)
    return wav
