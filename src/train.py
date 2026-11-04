"""
train.py — Phase 2: Training loop for the audio LM.

============================================================================
  HOW TO USE THIS FILE
============================================================================
This is a SKELETON. Every function body is a `raise NotImplementedError`
followed by a detailed IMPLEMENTATION GUIDE in a triple-quoted block.
Read the guide, delete the `raise` line, and write your own code where the
guide says "YOUR CODE HERE".

Goal: train AudioLM on the precomputed EnCodec code cache. Single GPU,
bf16, AdamW, cosine schedule, gradient accumulation.

Training recipe (from architecture.md):
    - Optimizer: AdamW, lr 3e-4, weight_decay 0.1
    - Schedule: cosine, ~50k steps, warmup ~2k steps
    - Batch: 8 with grad-accum 4 (effective batch 32)
    - Precision: bf16 autocast
    - Dropout 0.1, label smoothing 0.1
    - Max seq len ~2048 (fits 10s clips at n_q=4)

Run training:
    .\\.venv\\Scripts\\python.exe -m src.train --batch_size 8 --grad_accum 4 --max_steps 30000

    .\\.venv\\Scripts\\python.exe -m src.train --resume checkpoints\\lm_best.pt --max_steps 40000

    .\\.venv\\Scripts\\python.exe -m src.train --mode two_stage --max_steps 50000 --lr_floor 0.01 --codebook_weights 1.0 1.5 2.0 2.5

    .\\.venv\\Scripts\\python.exe -m src.train --resume checkpoints_6cb_twostage\\lm_best.pt --mode two_stage --coarse_codebooks 2 --fine_codebooks 4 --batch_size 8 --grad_accum 4 --max_steps 22000 --codebook_weights 1.0 1.5 2.0 2.5 3.0 3.5 --out_dir checkpoints_6cb_twostage

    Run training (6-codebook two-stage):
    .\\.venv\\Scripts\\python.exe -m src.train --mode two_stage --coarse_codebooks 2 --fine_codebooks 4 --max_steps 50000 --codebook_weights 1.0 1.5 2.0 2.5 3.0 3.5

    python -m src.train --mode ae --batch_size 8 --grad_accum 4 --max_steps 50000 --lr 3e-4 --ae_n_blocks 4 --ae_codebook_weights 1.0 1.25 1.5 1.75 2.0 2.25 --out_dir checkpoints_ae_v2 --resume checkpoints_ae_v2\\lm_best.pt

    .\\.venv\\Scripts\\python.exe -m src.train --mode diffusion --batch_size 8 --grad_accum 4 --max_steps 20000 --ae_checkpoint checkpoints_ae/lm_best.pt --out_dir checkpoints_dit

    python -m src.train --mode diffusion --batch_size 8 --grad_accum 4 --max_steps 20000 --ae_checkpoint checkpoints_ae_goodOne/lm_best.pt --out_dir checkpoints_dit --resume checkpoints_dit/lm_step4000.pt

    DIAGNOSIS: the above runs produce "wind" artifacts because the training sigma
    distribution is too narrow (lognormal loc=-1.4 scale=1.0 → median 0.24, 99th pct
    2.5) and Min-SNR gamma=5 suppresses gradients at the low-sigma (clean-data)
    regime where temporal structure lives → generated latents have ~zero temporal
    autocorrelation. To fix, retrain with wider sigma distribution and higher gamma:

    .\\.venv\\Scripts\\python.exe -m src.train --mode diffusion --batch_size 8 --grad_accum 4 --max_steps 20000 --ae_checkpoint checkpoints_ae_v2/lm_best.pt --out_dir checkpoints_dit_v2 --diff_sigma_loc -1.0 --diff_sigma_scale 1.2 --min_snr_gamma 50

    python -m src.train --mode diffusion --batch_size 8 --grad_accum 4 --max_steps 22000 --ae_checkpoint checkpoints_ae_v2/lm_best.pt --out_dir checkpoints_dit_v3 --diff_sigma_loc -1.0 --diff_sigma_scale 1.2 --min_snr_gamma 50 --diff_lr 8e-5 --resume checkpoints_dit_v3/lm_step10000.pt

    .\\.venv\\Scripts\\python.exe -m src.dataset --audio_dir train_data --cache_dir data/encoded_cache --max_clips 128 --augment 0 --device cuda 

    .\\.venv\\Scripts\\python.exe -m src.train --batch_size 8 --grad_accum 4 --max_steps 30000   --mode two_stage --coarse_codebooks 2 --fine_codebooks 2 --resume checkpoints\\lm_best.pt 

    python -m src.train --batch_size 4 --grad_accum 4 --max_steps 30000 --lr 3e-4 --out_dir checkpoints --resume checkpoints\\lm_best.pt 

Run the test:
    .\\.venv\\Scripts\\python.exe -m pytest tests/test_train.py -s
============================================================================
"""

from __future__ import annotations

import csv
import math
import time
import sys
from dataclasses import dataclass
from pathlib import Path

from tqdm import tqdm

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .model import AudioLM, ModelConfig, lm_loss, weighted_lm_loss
from .model import CoarseToFineAudioLM
from .latent_ae import LatentAE, LatentAEConfig, ae_loss
from .dit import DiT, DiTConfig
from .scheduler import (karras_sigmas, lognormal_sigma,
                         diffusion_loss, dpmpp_2m_karras)
from .dataset import (
    AudioCodeDataset,
    CACHE_DIR,
    UniformLengthBatchSampler,
    collate_fn,
)
from .delay_pattern import build_delay_input
from .encode import CODEBOOK_SIZE, SAMPLE_RATE, LM_N_CODEBOOKS, save_audio
from .generate import generate_audio

_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)
from plot_training import plot_training  # noqa: E402


# ============================================================================
#  Training configuration
# ============================================================================
@dataclass
class TrainConfig:
    batch_size: int = 16
    grad_accum: int = 2
    lr: float = 3e-4
    weight_decay: float = 0.1
    warmup_steps: int = 2000
    max_steps: int = 50000
    eval_every: int = 1000
    save_every: int = 2000
    out_dir: str = "checkpoints"
    bf16: bool = True
    label_smooth: float = 0.05
    seed: int = 42
    val_size: int = 336
    patience: int = 15
    ema_decay: float = 0.999
    use_ema: bool = True
    eval_generate: bool = True
    eval_seconds: float = 6.0
    eval_max_batches: int = 50
    log_csv: str | None = None
    resume: str | None = None
    num_workers: int = 2
    prefetch_factor: int = 2
    no_compile: bool = False
    codebook_weights: tuple = (0.8, 0.9, 1.0, 1.1)
    curriculum_enabled: bool = True       # Phase 2: dynamically schedule codebook weights
    melody_loss_weight: float = 0.3       # Phase 3: auxiliary melody-head loss weight (0=off)
    lr_floor: float = 0.01
    n_codebooks: int = 4
    mode: str = "single"
    d_model: int = 768
    n_layers: int = 10
    n_heads: int = 12
    n_kv_heads: int = 6
    d_ff: int = 6144
    coarse_codebooks: int = 2
    fine_codebooks: int = 4
    ae_latent_dim: int = 1024
    ae_kl_beta: float = 5e-4          # moderate KL for smoother latent space
    ae_kl_warmup_steps: int = 6000
    ae_downsample: int = 2
    ae_d_model: int = 1280
    ae_n_blocks: int = 2
    ae_codebook_weights: tuple = (1.0, 1.0, 1.0, 1.0)
    ae_checkpoint: str | None = None
    latent_scale: float = 0.0        # 0 = auto-calibrate at startup
    diff_lr: float = 1e-4             # separate LR for diffusion mode
    diff_sigma_min: float = 0.002
    diff_sigma_max: float = 10.0      # reduced from 80: unit-variance latents
    diff_sigma_loc: float = -1.4
    diff_sigma_scale: float = 1.0
    n_sample_steps: int = 30
    eval_sigma_max: float = 2.0   # must stay within trained σ range; see sample_diffusion
    min_snr_gamma: float = 5.0    # Min-SNR clipping threshold (higher = more low-σ gradient)
    dit_d_model: int = 1024
    dit_n_heads: int = 16
    dit_n_kv_heads: int = 8
    dit_n_layers: int = 12
    dit_d_ff: int = 4096
    subset_n: int = 0
    target_length: int | None = None
    profile: bool = False
    profile_steps: int = 50


# ============================================================================
#  Learning rate schedule (linear warmup + cosine decay)
# ============================================================================
def get_lr(step: int, config: TrainConfig, peak_lr: float | None = None) -> float:
    """Compute learning rate with linear warmup + cosine decay.

    If *peak_lr* is given it overrides ``config.lr`` (used for per-mode LR).
    """
    base = peak_lr if peak_lr is not None else config.lr
    if step < config.warmup_steps:
        return base * (step / config.warmup_steps)
    if step >= config.max_steps:
        return base * config.lr_floor
    progress = (step - config.warmup_steps) / (config.max_steps - config.warmup_steps)
    return base * 0.5 * (1.0 + math.cos(math.pi * progress))
    


# ============================================================================
#  Train one step (forward + backward, no optimizer step)
# ============================================================================
def get_curriculum_weights(step: int, max_steps: int, n_q: int = 4) -> tuple:
    """Curriculum learning schedule for codebook weights.

    Phase 1 (early): heavily favor cb0 (melody scaffold)
    Phase 2 (mid): linear transition to balanced
    Phase 3 (late): modest cb0 preference (structure over detail)
    """
    progress = step / max(max_steps, 1)
    if n_q == 2:
        if progress < 0.075:
            return (3.0, 0.3)
        elif progress < 0.3:
            t = (progress - 0.075) / 0.225
            return (3.0 - t * 1.8, 0.3 + t * 0.5)
        else:
            return (1.2, 0.8)
    elif n_q != 4:
        return (1.0,) * n_q
    if progress < 0.075:
        return (2.0, 0.5, 0.25, 0.125)
    elif progress < 0.35:
        t = (progress - 0.075) / 0.275
        w0 = 2.0 - t * 1.2
        w1 = 0.5 + t * 0.5
        w2 = 0.25 + t * 0.75
        w3 = 0.125 + t * 0.875
        return (w0, w1, w2, w3)
    else:
        return (0.8, 1.0, 1.0, 1.0)


def train_step(
    model: AudioLM,
    tokens: torch.Tensor,
    mask: torch.Tensor,
    pad_token: int,
    label_smooth: float,
    artist_ids: torch.Tensor | None = None,
    cfg_dropout_prob: float = 0.1,
    codebook_weights: tuple | None = None,
    melody_loss_weight: float = 0.0,
) -> tuple[torch.Tensor, list[torch.Tensor] | None]:
    """Delay-pattern training step with CFG + codebook weights + optional melody loss.

    tokens: [B, T, n_q] — parallel codes.
    artist_ids: [B] long tensor of artist IDs, or None.
    cfg_dropout_prob: probability of dropping to null conditioning (default 0.1).
    codebook_weights: per-codebook CE weight (applied after grouping).
    melody_loss_weight: weight for auxiliary melody-head loss on cb0 (0 = disabled).

    Returns (loss, per_cb_losses) where per_cb_losses is a list of n_q
    scalar tensors (one per codebook) or None when n_q info is unavailable.
    """
    B, T, n_q = tokens.shape

    # CFG dropout: randomly replace artist_ids with null (0)
    if artist_ids is not None and cfg_dropout_prob > 0:
        drop_mask = torch.rand(B, device=tokens.device) < cfg_dropout_prob
        artist_ids = artist_ids.clone()
        artist_ids[drop_mask] = 0

    # Build flat delay sequence [B, (T + n_q - 1) * n_q]
    codes = tokens.transpose(1, 2)
    flat = build_delay_input(codes, pad_token)

    # Get hiddens (for melody_head) and logits in one pass
    h = model.body_forward(flat[:, :-1], artist_ids=artist_ids)
    h_cond = model._add_codebook_cond(h, flat[:, :-1])
    logits = model.lm_head(h_cond)
    tgt = flat[:, 1:]
    tgt = tgt.masked_fill(tgt == pad_token, pad_token)

    # Per-element CE so we can group by codebook
    ce_all = F.cross_entropy(
        logits.reshape(-1, logits.size(-1)),
        tgt.reshape(-1),
        ignore_index=pad_token,
        label_smoothing=label_smooth,
        reduction="none",
    )
    valid_mask = (tgt != pad_token).reshape(-1)
    ce_valid = ce_all[valid_mask]

    # Group per-element losses by codebook: target position p → codebook (p+1) % n_q
    T_flat = tgt.shape[1]
    positions = torch.arange(T_flat, device=tgt.device)
    cb_idx = ((positions + 1) % n_q).unsqueeze(0).expand(B, -1).reshape(-1)[valid_mask]
    per_cb = []
    for k in range(n_q):
        mask_k = cb_idx == k
        per_cb.append(ce_valid[mask_k].mean() if mask_k.sum() > 0 else torch.tensor(0.0, device=tgt.device))

    if codebook_weights is not None:
        loss = sum(w * l for w, l in zip(codebook_weights, per_cb)) / sum(codebook_weights)
    else:
        loss = ce_valid.mean()

    # Melody auxiliary loss: melody_head predicts cb0 tokens only
    if melody_loss_weight > 0 and hasattr(model, "melody_head") and model.melody_head is not None:
        melody_logits = model.melody_head(h)
        mel_ce = F.cross_entropy(
            melody_logits.reshape(-1, melody_logits.size(-1)),
            tgt.reshape(-1),
            ignore_index=pad_token,
            label_smoothing=label_smooth,
            reduction="none",
        )
        mel_valid = mel_ce[valid_mask]
        mel_cb0_mask = cb_idx == 0
        if mel_cb0_mask.sum() > 0:
            loss = loss + melody_loss_weight * mel_valid[mel_cb0_mask].mean()

    return loss, per_cb


def train_step_ae(
    model: LatentAE,
    tokens: torch.Tensor,
    mask: torch.Tensor,
    pad_token: int,
    label_smooth: float,
    kl_beta: float = 1e-4,
    codebook_weights: tuple | list | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[torch.Tensor]]:
    """Train one autoencoder step (reconstruction, not next-frame).
    Returns (total_loss, ce_loss, kl_loss, per_cb_losses)."""
    logits, mu, logvar = model(tokens)
    targets = tokens.masked_fill(~mask.unsqueeze(-1), pad_token)
    total, ce, kl = ae_loss(
        logits, targets, mu, logvar,
        kl_beta=kl_beta,
        ignore_index=pad_token,
        label_smoothing=label_smooth,
        codebook_weights=codebook_weights,
    )
    # Per-codebook CE
    n_q = logits.size(2)
    per_cb = []
    for k in range(n_q):
        cb_ce = F.cross_entropy(
            logits[:, :, k].reshape(-1, logits.size(-1)),
            targets[:, :, k].reshape(-1),
            ignore_index=pad_token,
            label_smoothing=label_smooth,
        )
        per_cb.append(cb_ce)
    return total, ce, kl, per_cb


def train_step_diffusion(
    dit: DiT,
    ae: LatentAE,
    tokens: torch.Tensor,
    mask: torch.Tensor,
    latent_scale: float,
    sigma_loc: float = -1.4,
    sigma_scale: float = 1.0,
    min_snr_gamma: float = 5.0,
) -> torch.Tensor:
    """Diffusion training step: encode latents, add noise, predict ε (via EDM precond)."""
    with torch.no_grad():
        mu, _, _ = ae.encode(tokens)           # [B, T', d] — deterministic latent
        z = mu / latent_scale                   # normalise to ~unit var

    # Downsample mask to latent resolution
    B, T, n_q = tokens.shape
    T_latent = z.size(1)
    if mask is not None:
        crop = mask[:, :ae.config.downsample * T_latent]
        mask_latent = crop.view(B, T_latent, ae.config.downsample).any(dim=-1)
    else:
        mask_latent = None

    B = z.size(0)
    sigma = lognormal_sigma(B, loc=sigma_loc, scale=sigma_scale,
                            device=z.device)
    loss = diffusion_loss(dit, z, sigma, mask=mask_latent,
                          min_snr_gamma=min_snr_gamma)
    return loss


def calibrate_latent_scale(
    ae: LatentAE, loader, device: torch.device, n_batches: int = 50
) -> float:
    """Run frozen AE over a few batches, return scalar std of μ (deterministic latent)."""
    mu_vals = []
    ae.eval()
    with torch.no_grad():
        for i, (tokens, mask, _) in enumerate(loader):
            if i >= n_batches:
                break
            mu, _, _ = ae.encode(tokens.to(device))
            mu_vals.append(mu.flatten())
    std = torch.cat(mu_vals).std().item()
    print(f"calibrated latent_scale (via μ) = {std:.4f}")
    return std


# ============================================================================
#  Main training loop
# ============================================================================
def train(config: TrainConfig) -> None:
    """Main training entry point.

    ------------------------------------------------------------------
    IMPLEMENTATION GUIDE
    ------------------------------------------------------------------
    1. Setup:
       a. torch.manual_seed(config.seed)
       b. device = "cuda" if torch.cuda.is_available() else "cpu"
       c. model = AudioLM(ModelConfig()).to(device)
          print(f"Model params: {model.num_params()/1e6:.1f}M")
       d. dataset = AudioCodeDataset(CACHE_DIR)
          loader = DataLoader(dataset, batch_size=config.batch_size,
                              shuffle=True, collate_fn=collate_fn,
                              num_workers=0, drop_last=True)
       e. optimizer = torch.optim.AdamW(
             model.parameters(), lr=config.lr, weight_decay=config.weight_decay,
             betas=(0.9, 0.95))
       f. Path(config.out_dir).mkdir(parents=True, exist_ok=True)

    2. Training loop (step-based, not epoch-based):
       step = 0
       model.train()
       while step < config.max_steps:
         accum_loss = 0.0
         for _ in range(config.grad_accum):
           try:
             tokens, mask = next(loader_iter)
           except StopIteration:
             loader_iter = iter(loader)
             tokens, mask = next(loader_iter)
           tokens, mask = tokens.to(device), mask.to(device)

           # bf16 autocast
           with torch.autocast("cuda", dtype=torch.bfloat16, enabled=config.bf16):
             loss = train_step(model, tokens, mask,
                               pad_token=CODEBOOK_SIZE,
                               label_smooth=config.label_smooth)
           # Scale loss by 1/grad_accum so gradients accumulate correctly
           (loss / config.grad_accum).backward()
           accum_loss += loss.item()

         # Gradient clipping
         torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

         # Update LR
         lr = get_lr(step, config)
         for pg in optimizer.param_groups: pg["lr"] = lr

         # Optimizer step
         optimizer.step()
         optimizer.zero_grad(set_to_none=True)
         step += 1

         # Logging
         if step % 100 == 0:
           print(f"step {step}/{config.max_steps}  loss={accum_loss/config.grad_accum:.4f}  lr={lr:.2e}")

         # Eval + checkpoint
         if step % config.eval_every == 0:
           # Optional: compute val loss, generate a sample
           pass
         if step % config.save_every == 0:
           ckpt = Path(config.out_dir) / f"lm_step{step}.pt"
           torch.save({"model": model.state_dict(), "step": step, "config": config}, ckpt)
           print(f"saved {ckpt}")

    3. Save final checkpoint.

    Key tips:
    - Use bf16 autocast (NOT fp16) — bf16 has the same range as fp32 and
      avoids gradient scaler complexity. RTX 5080 supports bf16.
    - drop_last=True prevents partial batches that mess up gradient accum.
    - num_workers=0 is safest on Windows; the dataset is tiny and in-memory.
    - If you hit OOM, reduce batch_size first, then increase grad_accum.
    - torch.compile(model) can give ~2x speedup on Blackwell. Try it after
      the training loop runs correctly without it.
    """
    torch.manual_seed(config.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    if config.log_csv is None:
        config.log_csv = str(Path(config.out_dir) / "training_log.csv")

    # Pre-load frozen AE for diffusion mode (must happen before DiT creation)
    ae = None
    ae_d_model = 1024   # defaults, updated from checkpoint
    ae_latent_dim = 768
    ae_downsample_val = 2
    if config.mode == "diffusion":
        import sys as _sys
        torch.serialization.add_safe_globals([TrainConfig])
        setattr(_sys.modules.get("__main__", _sys.modules["builtins"]), "TrainConfig", TrainConfig)
        ae_ckpt = torch.load(config.ae_checkpoint, map_location="cpu", weights_only=False)
        sd = ae_ckpt.get("model", ae_ckpt)
        if any(k.startswith("_orig_mod.") for k in sd):
            sd = {k.replace("_orig_mod.", "", 1): v for k, v in sd.items()}
        # Infer config from checkpoint state dict shapes
        latent_proj_w = sd["latent_proj.weight"]  # [2*latent_dim, d_model]
        latent_unproj_w = sd["latent_unproj.weight"]  # [d_model, latent_dim]
        ae_d_model = latent_proj_w.size(1)
        ae_latent_dim = latent_unproj_w.size(1)
        ae_downsample_val = config.ae_downsample or 2
        ae_n_blocks_val = getattr(ae_ckpt.get("config", ae_ckpt), "ae_n_blocks", 2)
        ae_cfg = LatentAEConfig(
            d_model=ae_d_model,
            latent_dim=ae_latent_dim,
            downsample=ae_downsample_val,
            n_codebooks=LM_N_CODEBOOKS,
            n_blocks=ae_n_blocks_val,
        )
        ae = LatentAE(ae_cfg).to(device)
        ae.load_state_dict(sd)
        ae.eval()
        for p in ae.parameters():
            p.requires_grad = False
        print(f"loaded AE from {config.ae_checkpoint}")
        print(f"  AE arch: d_model={ae_d_model}, latent_dim={ae_latent_dim}, downsample={ae_downsample_val}, params={ae.num_params()/1e6:.1f}M")
        del ae_ckpt, sd

    if config.mode == "diffusion":
        # AE should be loaded first (see "Pre-load AE" block)
        dit_cfg = DiTConfig(
            latent_dim=ae_latent_dim,
            d_model=config.dit_d_model,
            n_heads=config.dit_n_heads,
            n_kv_heads=config.dit_n_kv_heads,
            n_layers=config.dit_n_layers,
            d_ff=config.dit_d_ff,
        )
        raw_model = DiT(dit_cfg).to(device)
    elif config.mode == "ae":
        ae_cfg = LatentAEConfig(latent_dim=config.ae_latent_dim, kl_beta=config.ae_kl_beta, downsample=config.ae_downsample, d_model=config.ae_d_model, n_blocks=config.ae_n_blocks)
        raw_model = LatentAE(ae_cfg).to(device)
    elif config.mode == "two_stage":
        coarse_cfg = ModelConfig(
            n_codebooks=config.coarse_codebooks,
            d_model=config.d_model,
            n_heads=config.n_heads,
            n_kv_heads=config.n_kv_heads,
            d_ff=config.d_ff,
        )
        fine_cfg = ModelConfig(
            n_codebooks=config.fine_codebooks,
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
        raw_model = CoarseToFineAudioLM(coarse_config=coarse_cfg, fine_config=fine_cfg).to(device)
    else:
        num_artists = 1
        _map_path = Path(CACHE_DIR) / "artist_map.json"
        if _map_path.exists():
            import json as _json
            with open(_map_path) as _fh:
                _am = _json.load(_fh)
            _all = set()
            for _v in _am.values():
                _artists = _v if isinstance(_v, list) else [_v]
                _all.update(_artists)
            num_artists = len(_all) + 1
        raw_model = AudioLM(ModelConfig(
            n_codebooks=config.n_codebooks, d_model=config.d_model,
            n_layers=config.n_layers, n_heads=config.n_heads,
            n_kv_heads=config.n_kv_heads, d_ff=config.d_ff,
            num_artists=num_artists,
            use_melody_head=(config.melody_loss_weight > 0),
        )).to(device)

    if config.mode == "diffusion":
        n_cb = LM_N_CODEBOOKS
    elif config.mode == "ae":
        n_cb = raw_model.n_codebooks
    elif config.mode == "two_stage":
        n_cb = raw_model.config.n_codebooks
        if len(config.codebook_weights) != n_cb:
            raise ValueError(
                f"codebook_weights has {len(config.codebook_weights)} values "
                f"but two-stage model has {n_cb} codebooks; "
                f"pass --codebook_weights with {n_cb} floats"
            )
    else:
        n_cb = raw_model.config.n_codebooks

    resume_step = 0
    best_val_loss = float("inf")
    ckpt = None
    if config.mode == "diffusion":
        n_cb = LM_N_CODEBOOKS
    elif config.mode == "ae":
        n_cb = raw_model.n_codebooks
    else:
        n_cb = raw_model.config.n_codebooks

    if len(config.codebook_weights) != n_cb:
        print(f"codebook_weights has {len(config.codebook_weights)} values but model has {n_cb} codebooks; "
              f"auto-truncating/padding to {n_cb}")
        cw = list(config.codebook_weights)
        if len(cw) > n_cb:
            cw = cw[:n_cb]
        else:
            cw += [1.0] * (n_cb - len(cw))
        config.codebook_weights = tuple(cw)
    if config.resume:
        import sys as _sys
        torch.serialization.add_safe_globals([TrainConfig])
        setattr(_sys.modules.get("__main__", _sys.modules["builtins"]), "TrainConfig", TrainConfig)
        ckpt = torch.load(config.resume, map_location="cpu", weights_only=False)
        if config.mode == "diffusion":
            sd = ckpt["dit"]
            if any(k.startswith("_orig_mod.") for k in sd):
                sd = {k.replace("_orig_mod.", "", 1): v for k, v in sd.items()}
            raw_model.load_state_dict(sd)
        elif config.mode == "two_stage":
            if "coarse" in ckpt:
                raw_model.coarse.load_state_dict(
                    {k.replace("_orig_mod.", "", 1): v for k, v in ckpt["coarse"].items()}
                )
                raw_model.fine.load_state_dict(
                    {k.replace("_orig_mod.", "", 1): v for k, v in ckpt["fine"].items()}
                )
            else:
                sd = ckpt["model"]
                if any(k.startswith("_orig_mod.") for k in sd):
                    sd = {k.replace("_orig_mod.", "", 1): v for k, v in sd.items()}
                raw_model.coarse.load_state_dict(sd)
                print("loaded single-model checkpoint into coarse stage (fine randomly init)")
        else:
            sd = ckpt["model"]
            if any(k.startswith("_orig_mod.") for k in sd):
                sd = {k.replace("_orig_mod.", "", 1): v for k, v in sd.items()}
            missing, unexpected = raw_model.load_state_dict(sd, strict=False)
            if missing:
                print(f"  init missing keys in resumed model: {missing}")
        resume_step = ckpt.get("step", 0)
        best_val_loss = ckpt.get("val_loss", float("inf"))
        print(f"resumed from {config.resume} at step {resume_step} (val_loss={best_val_loss:.4f})")

    model = raw_model
    _should_compile = device == "cuda" and not config.no_compile and not config.profile
    if _should_compile:
        model = torch.compile(raw_model, mode="default")
    print(f"Model params: {raw_model.num_params()/1e6:.1f}M")
    if device == "cuda":
        status = "disabled" if config.no_compile else "disabled (--profile)" if config.profile else "enabled"
        print(f"torch.compile {status}")

    train_ds_kwargs = dict(
        subset="train", val_size=config.val_size,
        max_items=getattr(config, "subset_n", 0),
        n_codebooks=config.n_codebooks,
    )
    if config.target_length is not None:
        train_ds_kwargs["target_lengths"] = (config.target_length,)
    train_ds = AudioCodeDataset(CACHE_DIR, **train_ds_kwargs)
    val_ds = AudioCodeDataset(CACHE_DIR, subset="val", val_size=config.val_size, n_codebooks=config.n_codebooks)
    # num_workers>0 is now safe: the dataset no longer holds any GPU/CUDA
    # state — every __getitem__ returns a CPU long tensor read lazily from
    # disk (either a per-clip .pt or a memory-mapped slice of cache.bin),
    # so each worker process can independently decompress/read batches
    # in parallel with the GPU step. persistent_workers keeps the worker
    # processes (and their open file handles / memmaps) alive across epochs
    # so we don't pay the spawn cost every iteration.
    batch_sampler = UniformLengthBatchSampler(
        train_ds, config.batch_size, seed=config.seed,
    )
    train_loader = DataLoader(
        train_ds, batch_sampler=batch_sampler,
        collate_fn=collate_fn, num_workers=0,
    )
    val_loader_kwargs = dict(
        batch_size=config.batch_size, collate_fn=collate_fn,
        num_workers=config.num_workers,
        persistent_workers=(config.num_workers > 0),
        prefetch_factor=(config.prefetch_factor if config.num_workers > 0 else None),
    )
    val_loader = DataLoader(val_ds, shuffle=False, drop_last=False, **val_loader_kwargs)

    # Calibrate latent scale for diffusion (needs train_loader)
    if config.mode == "diffusion" and config.latent_scale == 0.0:
        config.latent_scale = calibrate_latent_scale(ae, train_loader, device)
    if config.mode == "diffusion":
        print(f"  latent_scale = {config.latent_scale:.4f}")

    peak_lr = config.diff_lr if config.mode == "diffusion" else config.lr
    optimizer = torch.optim.AdamW(
             raw_model.parameters(), lr=peak_lr, weight_decay=config.weight_decay,
             betas=(0.9, 0.95))
    if config.resume and "optimizer" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer"])
        print("restored optimizer state from checkpoint")

    ema_model = None


    if config.use_ema:
        if config.mode == "diffusion":
            ema_model = DiT(DiTConfig(
                latent_dim=ae_latent_dim,
                d_model=config.dit_d_model,
                n_heads=config.dit_n_heads,
                n_kv_heads=config.dit_n_kv_heads,
                n_layers=config.dit_n_layers,
                d_ff=config.dit_d_ff,
            )).to(device)
        elif config.mode == "ae":
            ema_model = LatentAE(LatentAEConfig(latent_dim=config.ae_latent_dim, kl_beta=config.ae_kl_beta, downsample=config.ae_downsample, d_model=config.ae_d_model, n_blocks=config.ae_n_blocks)).to(device)
        elif config.mode == "two_stage":
            ema_model = CoarseToFineAudioLM(coarse_config=coarse_cfg, fine_config=fine_cfg).to(device)
        else:
            ema_model = AudioLM(ModelConfig(
                n_codebooks=config.n_codebooks, d_model=config.d_model,
                n_layers=config.n_layers, n_heads=config.n_heads,
                n_kv_heads=config.n_kv_heads, d_ff=config.d_ff,
                num_artists=num_artists,
                use_melody_head=(config.melody_loss_weight > 0),
            )).to(device)
        if config.resume and "ema_model" in ckpt:
            ema_sd = ckpt["ema_model"]
            if any(k.startswith("_orig_mod.") for k in ema_sd):
                ema_sd = {k.replace("_orig_mod.", "", 1): v for k, v in ema_sd.items()}
            missing, unexpected = ema_model.load_state_dict(ema_sd, strict=False)
            if missing:
                print(f"  init missing keys in ema model: {missing}")
        else:
            ema_model.load_state_dict(raw_model.state_dict())
        ema_model.eval()
        print("EMA enabled (mode={})".format(config.mode))

    if config.resume:
        del ckpt
        torch.cuda.empty_cache()

    Path(config.out_dir).mkdir(parents=True, exist_ok=True)
    (Path(config.out_dir) / "samples").mkdir(parents=True, exist_ok=True)

    step = resume_step

    # When profiling, run for profile_steps and then exit
    if config.profile:
        config.max_steps = resume_step + config.profile_steps
        print(f"Profile mode: running {config.profile_steps} steps then printing breakdown")
        print(f"  (torch.compile disabled, eval/save/val skipped)")

    loader_iter = iter(train_loader)
    raw_model.train()

    # Profiling accumulators (CUDA events, sync once per opt-step)
    if config.profile:
        import collections
        _E = torch.cuda.Event
        prof_buf = collections.defaultdict(list)
        prof_count = collections.defaultdict(int)

    pbar = tqdm(initial=resume_step, total=config.max_steps,
                desc="train", unit="step", dynamic_ncols=True)
    steps_without_improvement = 0
    while step < config.max_steps:
        # Accumulate loss on-device across grad-accum micro-batches and call
        # .item() only ONCE per optimizer step. Calling .item() per micro-batch
        # forces a CUDA sync that serializes CPU/GPU and is the dominant cost on
        # this small model (overhead-bound regime).
        running_loss = torch.zeros((), device=device, dtype=torch.float32)
        running_per_cb: list[torch.Tensor] | None = None
        for _ in range(config.grad_accum):
            if config.profile:
                dl_s = _E(enable_timing=True); fw_s = _E(enable_timing=True)
                bw_s = _E(enable_timing=True); dl_e = _E(enable_timing=True)
                fw_e = _E(enable_timing=True); bw_e = _E(enable_timing=True)
                dl_s.record()
            try:
                tokens, mask, artist_ids = next(loader_iter)
            except StopIteration:
                loader_iter = iter(train_loader)
                tokens, mask, artist_ids = next(loader_iter)
            tokens, mask = tokens.to(device), mask.to(device)
            artist_ids = artist_ids.to(device)
            if config.profile:
                dl_e.record()
                prof_buf["data_load"].append((dl_s, dl_e))
                prof_count["data_load"] += 1
                fw_s.record()

            # Mark the CUDA-graph step boundary before every forward so the
            # reduce-overhead compiler mode can replay the graph per iteration
            # instead of seeing stale tensor overwrites across micro-batches.
            if device == "cuda":
                torch.compiler.cudagraph_mark_step_begin()
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=config.bf16):
                if config.mode == "diffusion":
                    loss = train_step_diffusion(
                        model, ae, tokens, mask,
                        latent_scale=config.latent_scale,
                        sigma_loc=config.diff_sigma_loc,
                        sigma_scale=config.diff_sigma_scale,
                        min_snr_gamma=config.min_snr_gamma,
                    )
                elif config.mode == "ae":
                    current_kl_beta = min(config.ae_kl_beta, config.ae_kl_beta * (step / config.ae_kl_warmup_steps))
                    total_loss, ce_loss, kl_loss, per_cb = train_step_ae(
                        model, tokens, mask,
                        pad_token=CODEBOOK_SIZE,
                        label_smooth=config.label_smooth,
                        kl_beta=current_kl_beta,
                        codebook_weights=config.ae_codebook_weights,
                    )
                    loss = total_loss
                    if running_per_cb is None:
                        running_per_cb = [torch.zeros_like(x) for x in per_cb]
                    for i, cb_val in enumerate(per_cb):
                        running_per_cb[i] += cb_val.detach()
                else:
                    cb_weights = (get_curriculum_weights(step, config.max_steps, n_cb)
                                  if config.curriculum_enabled else config.codebook_weights)
                    loss, per_cb = train_step(model, tokens, mask,
                                            pad_token=CODEBOOK_SIZE,
                                            label_smooth=config.label_smooth,
                                            artist_ids=artist_ids,
                                            codebook_weights=cb_weights,
                                            melody_loss_weight=config.melody_loss_weight)
                    if running_per_cb is None:
                        running_per_cb = [torch.zeros_like(x) for x in per_cb]
                    for i, cb_val in enumerate(per_cb):
                        running_per_cb[i] += cb_val.detach()
            if config.profile:
                fw_e.record()
                prof_buf["forward"].append((fw_s, fw_e))
                prof_count["forward"] += 1
                bw_s.record()
            (loss / config.grad_accum).backward()
            if config.profile:
                bw_e.record()
                prof_buf["backward"].append((bw_s, bw_e))
                prof_count["backward"] += 1
            running_loss += loss.detach()

        if config.profile:
            cp_s = _E(enable_timing=True); cp_e = _E(enable_timing=True); cp_s.record()
        torch.nn.utils.clip_grad_norm_(raw_model.parameters(), max_norm=1.0)
        if config.profile:
            cp_e.record()
            prof_buf["clip"].append((cp_s, cp_e))
            prof_count["clip"] += 1

        peak_lr = config.diff_lr if config.mode == "diffusion" else config.lr
        lr = get_lr(step, config, peak_lr=peak_lr)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        if config.profile:
            opt_s = _E(enable_timing=True); opt_e = _E(enable_timing=True); opt_s.record()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        if config.profile:
            opt_e.record()
            prof_buf["optimizer"].append((opt_s, opt_e))
            prof_count["optimizer"] += 1

        if config.profile:
            ema_s = _E(enable_timing=True); ema_e = _E(enable_timing=True); ema_s.record()
        if config.use_ema:
            with torch.no_grad():
                for ema_p, model_p in zip(ema_model.parameters(), raw_model.parameters()):
                    ema_p.mul_(config.ema_decay).add_(model_p, alpha=1 - config.ema_decay)
        if config.profile:
            ema_e.record()
            prof_buf["ema"].append((ema_s, ema_e))
            prof_count["ema"] += 1

            steps_done = step - resume_step + 1
            if steps_done >= config.profile_steps:
                torch.cuda.synchronize()
                prof_acc = {}
                for name, pairs in prof_buf.items():
                    total = sum(e0.elapsed_time(e1) for e0, e1 in pairs)
                    prof_acc[name] = total
                cum = sum(prof_acc.values())
                pbar.close()
                print("\n===== PROFILE RESULTS (CUDA time) =====")
                print(f"  Ran {steps_done} opt-steps (batch={config.batch_size}, "
                      f"grad_accum={config.grad_accum}, eff_batch={config.batch_size*config.grad_accum})")
                print(f"  Total GPU time: {cum:.0f}ms, {cum / steps_done:.0f}ms/opt-step")
                sections = ["data_load", "forward", "backward", "clip", "optimizer", "ema"]
                for name in sections:
                    total = prof_acc.get(name, 0.0)
                    count = prof_count.get(name, 0)
                    avg = total / max(count, 1)
                    pct = total / cum * 100 if cum > 0 else 0
                    print(f"  {name:>12s}: {total:>8.0f}ms  {avg:>7.2f}ms/call  "
                          f"{pct:>5.1f}%  ({count} calls)")
                compute = prof_acc.get("forward", 0) + prof_acc.get("backward", 0)
                dl = prof_acc.get("data_load", 0)
                overhead = cum - compute - dl
                print(f"  {'-' * 52}")
                print(f"  {'compute (fwd+bwd)':>18s}: {compute / steps_done:>8.1f}ms/step  "
                      f"{compute/cum*100:.1f}%")
                print(f"  {'data_load':>18s}: {dl / steps_done:>8.1f}ms/step  "
                      f"{dl/cum*100:.1f}%")
                print(f"  {'overhead':>18s}: {overhead / steps_done:>8.1f}ms/step  "
                      f"{overhead/cum*100:.1f}%")
                break

        avg_loss = (running_loss / config.grad_accum).item()

        if math.isnan(avg_loss) or math.isinf(avg_loss):
            pbar.write(f"NaN/inf train loss at step {step}. Saving emergency checkpoint...")
            if config.mode == "diffusion":
                ckpt_save = {"dit": raw_model.state_dict(),
                             "ae_config": {"d_model": ae_d_model, "latent_dim": ae_latent_dim, "downsample": ae_downsample_val, "n_blocks": ae_n_blocks_val},
                             "latent_scale": config.latent_scale,
                             "step": step, "val_loss": float("inf"), "config": config}
            elif config.mode == "two_stage":
                ckpt_save = {"coarse": raw_model.coarse.state_dict(),
                             "fine": raw_model.fine.state_dict(),
                             "step": step, "config": config}
            else:
                ckpt_save = {"model": raw_model.state_dict(),
                             "step": step, "config": config}
            if config.use_ema and ema_model is not None:
                ckpt_save["ema_model"] = ema_model.state_dict()
            ckpt_save["optimizer"] = optimizer.state_dict()
            emergency_path = Path(config.out_dir) / f"lm_emergency_step{step}.pt"
            torch.save(ckpt_save, emergency_path)
            pbar.write(f"saved emergency checkpoint: {emergency_path}")
            break

        step += 1
        pbar.update(1)
        if config.mode == "ae":
            pbar.set_postfix(loss=f"{avg_loss:.4f}", ce=f"{ce_loss:.4f}", kl=f"{kl_loss:.2e}", lr=f"{lr:.2e}")
        elif config.mode == "diffusion":
            pbar.set_postfix(loss=f"{avg_loss:.4f}", lr=f"{lr:.2e}")
        else:
            pbar.set_postfix(loss=f"{avg_loss:.4f}", lr=f"{lr:.2e}")

        if step % 100 == 0:
            if config.log_csv:
                log_path = Path(config.log_csv)
                log_path.parent.mkdir(parents=True, exist_ok=True)
                is_new = not log_path.exists()
                with open(log_path, "a", newline="") as f:
                    w = csv.writer(f)
                    if is_new:
                        w.writerow(["step", "train_loss", "lr"])
                    w.writerow([step, f"{avg_loss:.4f}", f"{lr:.2e}"])

            if running_per_cb is not None:
                n_cb = len(running_per_cb)
                avg_per_cb = [(x / config.grad_accum).item() for x in running_per_cb]
                cb_log_path = Path(config.out_dir) / "per_codebook_log.csv"
                cb_is_new = not cb_log_path.exists()
                with open(cb_log_path, "a", newline="") as f:
                    w = csv.writer(f)
                    if cb_is_new:
                        w.writerow(["step"] + [f"cb{k}" for k in range(n_cb)])
                    w.writerow([step] + [f"{v:.4f}" for v in avg_per_cb])

        if step % config.eval_every == 0:
            eval_model = ema_model if config.use_ema else raw_model
            eval_model.eval()

            val_loss_total = 0.0
            val_batches = 0
            for val_tokens, val_mask, val_artist_ids in val_loader:
                val_tokens = val_tokens.to(device)
                val_mask = val_mask.to(device)
                val_artist_ids = val_artist_ids.to(device)
                with torch.no_grad():
                    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=config.bf16):
                        if config.mode == "diffusion":
                            mu, _, _ = ae.encode(val_tokens)
                            z = mu / config.latent_scale
                            vloss = diffusion_loss(
                                eval_model, z, lognormal_sigma(z.size(0),
                                    loc=config.diff_sigma_loc, scale=config.diff_sigma_scale,
                                    device=z.device),
                                min_snr_gamma=config.min_snr_gamma,
                            )
                        elif config.mode == "ae":
                            current_kl_beta = min(config.ae_kl_beta, config.ae_kl_beta * (step / config.ae_kl_warmup_steps))
                            logits, mu, logvar = eval_model(val_tokens)
                            targets = val_tokens.masked_fill(~val_mask.unsqueeze(-1), CODEBOOK_SIZE)
                            vtotal, vce, vkl = ae_loss(
                                logits, targets, mu, logvar,
                                kl_beta=current_kl_beta,
                                ignore_index=CODEBOOK_SIZE,
                                label_smoothing=config.label_smooth,
                                codebook_weights=config.codebook_weights,
                            )
                            vloss = vtotal
                        else:
                            B, T, n_q = val_tokens.shape
                            val_codes = val_tokens.transpose(1, 2)
                            flat_inp = build_delay_input(val_codes, CODEBOOK_SIZE)
                            flat_tgt = build_delay_input(val_codes, CODEBOOK_SIZE)
                            logits = eval_model(flat_inp[:, :-1], artist_ids=val_artist_ids)
                            tgt = flat_tgt[:, 1:]
                            tgt = tgt.masked_fill(tgt == CODEBOOK_SIZE, CODEBOOK_SIZE)
                            vloss = F.cross_entropy(
                                logits.reshape(-1, logits.size(-1)),
                                tgt.reshape(-1),
                                ignore_index=CODEBOOK_SIZE,
                                label_smoothing=config.label_smooth,
                            )
                    val_loss_total += vloss.item()
                val_batches += 1
                if val_batches >= config.eval_max_batches:
                    break
            val_loss = val_loss_total / val_batches
            pbar.write(f"step {step}  val_loss={val_loss:.4f}")

            if config.log_csv:
                log_path = Path(config.log_csv)
                log_path.parent.mkdir(parents=True, exist_ok=True)
                is_new = not log_path.exists()
                with open(log_path, "a", newline="") as f:
                    w = csv.writer(f)
                    if is_new:
                        w.writerow(["step", "val_loss"])
                    w.writerow([step, f"{val_loss:.4f}"])

            plot_path = Path(config.out_dir) / "training_plot.png"
            plot_training(csv_path=config.log_csv, output_path=str(plot_path))

            if config.eval_generate and config.mode not in ("ae", "diffusion"):
                try:
                    wav = generate_audio(eval_model, seconds=config.eval_seconds,
                                         n_q=eval_model.config.n_codebooks,
                                         device=device, use_cache=True)
                    sample_path = Path(config.out_dir) / "samples" / f"step{step}.wav"
                    save_audio(wav, str(sample_path), sample_rate=SAMPLE_RATE)
                    pbar.write(f"saved sample: {sample_path}")
                except Exception:
                    pbar.write("eval sample generation failed (model may be too early)")
            if config.mode == "diffusion" and config.eval_generate:
                try:
                    from .generate import sample_diffusion, decode_from_z
                    z = sample_diffusion(eval_model, ae, config.latent_scale,
                                         seconds=config.eval_seconds,
                                         n_steps=config.n_sample_steps,
                                         sigma_max=config.eval_sigma_max)
                    wav = decode_from_z(z, ae, seconds=config.eval_seconds, device=device)
                    sample_path = Path(config.out_dir) / "samples" / f"diff_step{step}.wav"
                    save_audio(wav, str(sample_path), sample_rate=SAMPLE_RATE)
                    pbar.write(f"saved diffusion sample: {sample_path}")
                except Exception as e:
                    pbar.write(f"diffusion sample failed: {e}")

            if math.isnan(val_loss) or math.isinf(val_loss):
                pbar.write(f"NaN/inf val_loss at step {step} – skipping best-model save and early-stopping check.")
            elif val_loss < best_val_loss:
                best_val_loss = val_loss
                steps_without_improvement = 0
                if config.mode == "diffusion":
                    ckpt_save = {"dit": raw_model.state_dict(),
                                 "ae_config": {"d_model": ae_d_model, "latent_dim": ae_latent_dim, "downsample": ae_downsample_val, "n_blocks": ae_n_blocks_val},
                                 "latent_scale": config.latent_scale,
                                 "step": step, "val_loss": val_loss, "config": config}
                elif config.mode == "two_stage":
                    ckpt_save = {"coarse": raw_model.coarse.state_dict(),
                                 "fine": raw_model.fine.state_dict(),
                                 "step": step, "val_loss": val_loss, "config": config}
                elif config.mode == "ae":
                    ckpt_save = {"model": raw_model.state_dict(),
                                 "step": step, "val_loss": val_loss, "config": config}
                else:
                    ckpt_save = {"model": raw_model.state_dict(),
                                 "step": step, "val_loss": val_loss, "config": config}
                if config.use_ema and ema_model is not None:
                    ckpt_save["ema_model"] = ema_model.state_dict()
                ckpt_save["optimizer"] = optimizer.state_dict()
                best_path = Path(config.out_dir) / "lm_best.pt"
                torch.save(ckpt_save, best_path)
                pbar.write(f"best model saved (val_loss={val_loss:.4f})")
            else:
                steps_without_improvement += 1
                if steps_without_improvement >= config.patience:
                    pbar.write(f"early stopping after {config.patience} evals without improvement "
                               f"(best val_loss={best_val_loss:.4f})")
                    break

            raw_model.train()

        if step % config.save_every == 0:
            if config.mode == "diffusion":
                ckpt_save = {"dit": raw_model.state_dict(),
                             "ae_config": {"d_model": ae_d_model, "latent_dim": ae_latent_dim, "downsample": ae_downsample_val, "n_blocks": ae_n_blocks_val},
                             "latent_scale": config.latent_scale,
                             "step": step, "config": config}
            elif config.mode == "two_stage":
                ckpt_save = {"coarse": raw_model.coarse.state_dict(),
                             "fine": raw_model.fine.state_dict(),
                             "step": step, "config": config}
            else:
                ckpt_save = {"model": raw_model.state_dict(),
                             "step": step, "config": config}
            if config.use_ema and ema_model is not None:
                ckpt_save["ema_model"] = ema_model.state_dict()
            ckpt_save["optimizer"] = optimizer.state_dict()
            ckpt_path = Path(config.out_dir) / f"lm_step{step}.pt"
            torch.save(ckpt_save, ckpt_path)
            pbar.write(f"saved {ckpt_path}")

    pbar.close()




# ============================================================================
#  CLI
# ============================================================================
def _cli() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Train AudioLM")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--grad_accum", type=int, default=4)
    parser.add_argument("--max_steps", type=int, default=50000)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--n_codebooks", type=int, default=4,
                        help="Number of codebooks for the LM (default 4; pass 2 to train with 2)")
    parser.add_argument("--out_dir", type=str, default="checkpoints")
    parser.add_argument("--resume", type=str, default=None,
                        help="Resume from a checkpoint file")
    parser.add_argument("--target_length", type=int, default=None,
                        help="Fix all items to this many frames (e.g. 1050 for 14s). "
                             "Default: uniform-length batch sampler over (600, 750, 1050).")
    parser.add_argument("--eval_max_batches", type=int, default=50,
                        help="Max batches per validation (default 50)")
    parser.add_argument("--num_workers", type=int, default=2,
                        help="DataLoader worker processes (0 = sync in main; default 2)")
    parser.add_argument("--no-compile", action="store_true",
                        help="Disable torch.compile (use eager mode)")
    parser.add_argument("--lr_floor", type=float, default=0.01,
                        help="LR floor as fraction of peak (default 0.01)")
    parser.add_argument("--codebook_weights", type=float, nargs="+",
                        default=[1.0, 1.0, 1.0, 1.0],
                        help="Per-codebook loss weights (n_codebooks floats)")
    parser.add_argument("--mode", type=str, default="single",
                        choices=["single", "two_stage", "ae", "diffusion"],
                        help="'single'=AudioLM, 'two_stage'=CoarseToFine, 'ae'=LatentAE, 'diffusion'=DiT"
                        "  (requires --ae_checkpoint)")
    parser.add_argument("--d_model", type=int, default=768,
                        help="Transformer width (default 768)")
    parser.add_argument("--n_layers", type=int, default=10,
                        help="Number of transformer layers (default 10)")
    parser.add_argument("--n_heads", type=int, default=12,
                        help="Number of attention heads (default 12)")
    parser.add_argument("--n_kv_heads", type=int, default=6,
                        help="Number of KV heads for GQA (default 6)")
    parser.add_argument("--d_ff", type=int, default=6144,
                        help="FFN inner dim (default 6144; SwiGLU hidden = 2/3 = 4096)")
    parser.add_argument("--subset_n", type=int, default=0,
                        help="Use only N songs from the dataset for faster iteration (0 = all)")
    parser.add_argument("--ae_latent_dim", type=int, default=1024,
                        help="Latent AE: latent dimension (default 1024)")
    parser.add_argument("--ae_kl_beta", type=float, default=5e-4,
                        help="Latent AE: KL loss weight (default 5e-4)")
    parser.add_argument("--ae_kl_warmup_steps", type=int, default=6000,
                        help="Linear warmup steps for KL beta (default 6000)")
    parser.add_argument("--ae_downsample", type=int, default=2,
                        help="Latent AE temporal compression factor: 2 or 4 (default 2)")
    parser.add_argument("--ae_d_model", type=int, default=1280,
                        help="Latent AE hidden dimension (default 1280)")
    parser.add_argument("--ae_n_blocks", type=int, default=2,
                        help="Number of ResBlocks per encoder/decoder side (default 2)")
    parser.add_argument("--ae_codebook_weights", type=float, nargs="+",
                        default=[1.0, 1.0, 1.0, 1.0],
                        help="Per-codebook CE weights for AE training (n_codebooks floats)")
    parser.add_argument("--ae_checkpoint", type=str, default=None,
                        help="Frozen AE .pt path (required for --mode diffusion)")
    parser.add_argument("--latent_scale", type=float, default=0.0,
                        help="Latent scale factor (0=auto-calibrate)")
    parser.add_argument("--diff_lr", type=float, default=1e-4,
                        help="Learning rate for diffusion mode (default 1e-4)")
    parser.add_argument("--n_sample_steps", type=int, default=30,
                        help="DPM++ 2M sampling steps")
    parser.add_argument("--eval_sigma_max", type=float, default=2.0,
                        help="Max noise level for diffusion eval sampling "
                             "(default 2.0; higher => wind artifacts)")
    parser.add_argument("--diff_sigma_loc", type=float, default=-1.4,
                        help="LogNormal mean for training sigma distribution (default -1.4)")
    parser.add_argument("--diff_sigma_scale", type=float, default=1.0,
                        help="LogNormal scale for training sigma distribution "
                             "(default 1.0; widen to 1.5 for better high-sigma coverage)")
    parser.add_argument("--min_snr_gamma", type=float, default=5.0,
                        help="Min-SNR clipping threshold (default 5.0; increase to 50-100 "
                             "for better fine-detail & temporal coherence)")
    parser.add_argument("--dit_d_model", type=int, default=1024,
                        help="DiT transformer width (default 1024)")
    parser.add_argument("--dit_n_heads", type=int, default=16,
                        help="DiT attention heads (default 16)")
    parser.add_argument("--dit_n_kv_heads", type=int, default=8,
                        help="DiT KV heads for GQA (default 8; must divide n_heads)")
    parser.add_argument("--dit_n_layers", type=int, default=12,
                        help="DiT transformer depth (default 12)")
    parser.add_argument("--dit_d_ff", type=int, default=4096,
                        help="DiT FFN hidden dim (default 4096; SwiGLU hidden = 2/3 of this)")
    parser.add_argument("--coarse_codebooks", type=int, default=2,
                        help="Number of coarse codebooks (two-stage mode, default 2)")
    parser.add_argument("--fine_codebooks", type=int, default=4,
                        help="Number of fine codebooks (two-stage mode, default 4)")
    parser.add_argument("--no-curriculum", action="store_true",
                        help="Disable curriculum learning for codebook weights")
    parser.add_argument("--melody_loss_weight", type=float, default=0.3,
                        help="Weight for auxiliary melody-head cb0 loss (0=off, default 0.3)")
    parser.add_argument("--profile", action="store_true",
                        help="Run with lightweight CUDA-event profiling and exit after --profile_steps")
    parser.add_argument("--profile_steps", type=int, default=50,
                        help="Number of optimizer steps to profile (default 50)")
    args = parser.parse_args()

    config = TrainConfig(
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        max_steps=args.max_steps,
        lr=args.lr,
        out_dir=args.out_dir,
        resume=args.resume,
        num_workers=args.num_workers,
        no_compile=args.no_compile,
        lr_floor=args.lr_floor,
        codebook_weights=tuple(args.codebook_weights),
        curriculum_enabled=not args.no_curriculum,
        melody_loss_weight=args.melody_loss_weight,
        mode=args.mode,
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_codebooks=args.n_codebooks,
        n_heads=args.n_heads,
        n_kv_heads=args.n_kv_heads,
        d_ff=args.d_ff,
        coarse_codebooks=args.coarse_codebooks,
        fine_codebooks=args.fine_codebooks,
        ae_latent_dim=args.ae_latent_dim,
        ae_kl_beta=args.ae_kl_beta,
        ae_kl_warmup_steps=args.ae_kl_warmup_steps,
        ae_downsample=args.ae_downsample,
        ae_d_model=args.ae_d_model,
        ae_n_blocks=args.ae_n_blocks,
        ae_codebook_weights=tuple(args.ae_codebook_weights),
        ae_checkpoint=args.ae_checkpoint,
        latent_scale=args.latent_scale,
        diff_lr=args.diff_lr,
        n_sample_steps=args.n_sample_steps,
        eval_sigma_max=args.eval_sigma_max,
        diff_sigma_loc=args.diff_sigma_loc,
        diff_sigma_scale=args.diff_sigma_scale,
        min_snr_gamma=args.min_snr_gamma,
        dit_d_model=args.dit_d_model,
        dit_n_heads=args.dit_n_heads,
        dit_n_kv_heads=args.dit_n_kv_heads,
        dit_n_layers=args.dit_n_layers,
        dit_d_ff=args.dit_d_ff,
        subset_n=args.subset_n,
        target_length=args.target_length,
        eval_max_batches=args.eval_max_batches,
        profile=args.profile,
        profile_steps=args.profile_steps,
    )
    train(config)


if __name__ == "__main__":
    _cli()
