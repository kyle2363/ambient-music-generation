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

    python -m src.train --mode ae --batch_size 8 --grad_accum 4 --max_steps 20000 --out_dir checkpoints_ae
    python -m src.train --mode diffusion --batch_size 8 --grad_accum 4 --max_steps 50000 --ae_checkpoint checkpoints_ae_goodOne/lm_best.pt --out_dir checkpoints_dit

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
    collate_fn,
    LM_N_CODEBOOKS,
)
from .encode import CODEBOOK_SIZE, SAMPLE_RATE, save_audio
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
    eval_seconds: float = 3.0
    log_csv: str | None = "checkpoints/training_log.csv"
    resume: str | None = None
    num_workers: int = 2
    prefetch_factor: int = 2
    no_compile: bool = False
    codebook_weights: tuple = (1.0, 1.0, 1.0, 1.0, 1.0, 1.0)
    lr_floor: float = 0.01
    mode: str = "single"
    coarse_codebooks: int = 2
    fine_codebooks: int = 4
    ae_latent_dim: int = 768
    ae_kl_beta: float = 1e-4
    ae_kl_warmup_steps: int = 5000
    ae_downsample: int = 2
    ae_d_model: int = 1024
    ae_checkpoint: str | None = None
    latent_scale: float = 0.0        # 0 = auto-calibrate at startup
    diff_sigma_min: float = 0.002
    diff_sigma_max: float = 80.0
    diff_sigma_loc: float = -1.4
    diff_sigma_scale: float = 1.0
    n_sample_steps: int = 30


# ============================================================================
#  Learning rate schedule (linear warmup + cosine decay)
# ============================================================================
def get_lr(step: int, config: TrainConfig) -> float:
    """Compute the learning rate for a given step.

    ------------------------------------------------------------------
    IMPLEMENTATION GUIDE
    ------------------------------------------------------------------
    1. if step < config.warmup_steps:
         # Linear warmup from 0 to config.lr
         return config.lr * (step / config.warmup_steps)
    2. if step >= config.max_steps:
         # After training, return a small floor (or 0)
         return config.lr * 0.1   # or 0.0
    3. # Cosine decay from config.lr to ~0 over remaining steps
         progress = (step - config.warmup_steps) / (config.max_steps - config.warmup_steps)
         return config.lr * 0.5 * (1.0 + math.cos(math.pi * progress))

    This is the standard GPT-style schedule. The floor at the end (0.1x)
    can help the model settle; some prefer a hard 0.
    """
    if step < config.warmup_steps:
        return config.lr * (step / config.warmup_steps)
    if step >= config.max_steps:
         return config.lr * config.lr_floor   
    progress = (step - config.warmup_steps) / (config.max_steps - config.warmup_steps)
    return config.lr * 0.5 * (1.0 + math.cos(math.pi * progress))
    


# ============================================================================
#  Train one step (forward + backward, no optimizer step)
# ============================================================================
def train_step(
    model: AudioLM | CoarseToFineAudioLM,
    tokens: torch.Tensor,
    mask: torch.Tensor,
    pad_token: int,
    label_smooth: float,
    codebook_weights: tuple = (1.0, 1.0, 1.0, 1.0),
) -> torch.Tensor:
    B, T, n_q = tokens.shape

    bos_frame = torch.full(
        (B, 1, n_q), pad_token, dtype=tokens.dtype, device=tokens.device
    )
    input_tokens = torch.cat([bos_frame, tokens[:, :-1, :]], dim=1)

    logits = model(input_tokens, cond_codes=tokens)
    targets = tokens.masked_fill(~mask.unsqueeze(-1), pad_token)

    loss = weighted_lm_loss(
        logits, targets, weights=list(codebook_weights),
        ignore_index=pad_token, label_smoothing=label_smooth,
    )
    return loss


def train_step_ae(
    model: LatentAE,
    tokens: torch.Tensor,
    mask: torch.Tensor,
    pad_token: int,
    label_smooth: float,
    kl_beta: float = 1e-4,
    codebook_weights: tuple | list | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Train one autoencoder step (reconstruction, not next-frame)."""
    logits, mu, logvar = model(tokens)
    targets = tokens.masked_fill(~mask.unsqueeze(-1), pad_token)
    total, ce, kl = ae_loss(
        logits, targets, mu, logvar,
        kl_beta=kl_beta,
        ignore_index=pad_token,
        label_smoothing=label_smooth,
        codebook_weights=codebook_weights,
    )
    return total, ce, kl


def train_step_diffusion(
    dit: DiT,
    ae: LatentAE,
    tokens: torch.Tensor,
    mask: torch.Tensor,
    latent_scale: float,
    sigma_loc: float = -1.4,
    sigma_scale: float = 1.0,
) -> torch.Tensor:
    """Diffusion training step: encode latents, add noise, predict \u03b5."""
    with torch.no_grad():
        _, _, z = ae.encode(tokens)           # [B, T/2, d]
        z = z / latent_scale                    # normalise to ~unit var
    B = z.size(0)
    sigma = lognormal_sigma(B, loc=sigma_loc, scale=sigma_scale,
                            device=z.device)
    loss = diffusion_loss(dit, z, sigma)
    return loss


def calibrate_latent_scale(
    ae: LatentAE, loader, device: torch.device, n_batches: int = 50
) -> float:
    """Run frozen AE over a few batches, return scalar std of z."""
    z_vals = []
    ae.eval()
    with torch.no_grad():
        for i, (tokens, mask) in enumerate(loader):
            if i >= n_batches:
                break
            _, _, z = ae.encode(tokens.to(device))
            z_vals.append(z.flatten())
    std = torch.cat(z_vals).std().item()
    print(f"calibrated latent_scale = {std:.4f}")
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

    # Pre-load frozen AE for diffusion mode (must happen before DiT creation)
    ae = None
    ae_d_model = 1024   # defaults, updated from checkpoint
    ae_latent_dim = 768
    ae_downsample_val = 2
    if config.mode == "diffusion":
        from .latent_ae import LatentAE, LatentAEConfig
        import sys as _sys
        torch.serialization.add_safe_globals([TrainConfig])
        setattr(_sys.modules.get("__main__", _sys.modules["builtins"]), "TrainConfig", TrainConfig)
        ae_ckpt = torch.load(config.ae_checkpoint, map_location=device, weights_only=False)
        sd = ae_ckpt.get("model", ae_ckpt)
        if any(k.startswith("_orig_mod.") for k in sd):
            sd = {k.replace("_orig_mod.", "", 1): v for k, v in sd.items()}
        # Infer config from checkpoint state dict shapes
        latent_proj_w = sd["latent_proj.weight"]  # [2*latent_dim, d_model]
        latent_unproj_w = sd["latent_unproj.weight"]  # [d_model, latent_dim]
        ae_d_model = latent_proj_w.size(1)
        ae_latent_dim = latent_unproj_w.size(1)
        ae_downsample_val = config.ae_downsample or 2
        ae_cfg = LatentAEConfig(
            d_model=ae_d_model,
            latent_dim=ae_latent_dim,
            downsample=ae_downsample_val,
            n_codebooks=LM_N_CODEBOOKS,
        )
        ae = LatentAE(ae_cfg).to(device)
        ae.load_state_dict(sd)
        ae.eval()
        for p in ae.parameters():
            p.requires_grad = False
        print(f"loaded AE from {config.ae_checkpoint}")
        print(f"  AE arch: d_model={ae_d_model}, latent_dim={ae_latent_dim}, downsample={ae_downsample_val}, params={ae.num_params()/1e6:.1f}M")


    if config.mode == "diffusion":
        # AE should be loaded first (see "Pre-load AE" block)
        dit_cfg = DiTConfig(latent_dim=ae_latent_dim)
        raw_model = DiT(dit_cfg).to(device)
    elif config.mode == "ae":
        ae_cfg = LatentAEConfig(latent_dim=config.ae_latent_dim, kl_beta=config.ae_kl_beta, downsample=config.ae_downsample, d_model=config.ae_d_model)
        raw_model = LatentAE(ae_cfg).to(device)
    elif config.mode == "two_stage":
        coarse_cfg = ModelConfig(n_codebooks=config.coarse_codebooks)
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
        raw_model = AudioLM(ModelConfig()).to(device)

    if config.mode == "diffusion":
        n_cb = 6  # not used for loss, only for per-codebook logging
    elif config.mode == "ae":
        n_cb = raw_model.n_codebooks
    else:
        n_cb = raw_model.config.n_codebooks
    if config.mode not in ("ae", "diffusion") and len(config.codebook_weights) != n_cb:
        raise ValueError(
            f"codebook_weights has {len(config.codebook_weights)} values "
            f"but model has {n_cb} codebooks; "
            f"pass --codebook_weights with {n_cb} floats"
        )

    resume_step = 0
    best_val_loss = float("inf")
    if config.mode == "diffusion":
        n_cb = 6
    elif config.mode == "ae":
        n_cb = raw_model.n_codebooks
    else:
        n_cb = raw_model.config.n_codebooks
    if config.resume:
        import sys as _sys
        torch.serialization.add_safe_globals([TrainConfig])
        setattr(_sys.modules.get("__main__", _sys.modules["builtins"]), "TrainConfig", TrainConfig)
        ckpt = torch.load(config.resume, map_location=device, weights_only=False)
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
            raw_model.load_state_dict(sd)
        resume_step = ckpt.get("step", 0)
        best_val_loss = ckpt.get("val_loss", float("inf"))
        print(f"resumed from {config.resume} at step {resume_step} (val_loss={best_val_loss:.4f})")

    model = raw_model
    if device == "cuda" and not config.no_compile:
        # mode="default" compiles via TorchDynamo inductor for ~2x speedup.
        # First forward call triggers compilation (can take minutes on Windows).
        # Use --no-compile to skip this if compilation hangs or is too slow.
        model = torch.compile(raw_model, mode="default")
    print(f"Model params: {raw_model.num_params()/1e6:.1f}M")
    if device == "cuda":
        print("torch.compile " + ("enabled" if not config.no_compile else "disabled (--no-compile)"))

    train_ds = AudioCodeDataset(CACHE_DIR, subset="train", val_size=config.val_size)
    val_ds = AudioCodeDataset(CACHE_DIR, subset="val", val_size=config.val_size)
    # num_workers>0 is now safe: the dataset no longer holds any GPU/CUDA
    # state — every __getitem__ returns a CPU long tensor read lazily from
    # disk (either a per-clip .pt or a memory-mapped slice of cache.bin),
    # so each worker process can independently decompress/read batches
    # in parallel with the GPU step. persistent_workers keeps the worker
    # processes (and their open file handles / memmaps) alive across epochs
    # so we don't pay the spawn cost every iteration.
    loader_kwargs = dict(
        batch_size=config.batch_size, collate_fn=collate_fn,
        num_workers=config.num_workers,
        persistent_workers=(config.num_workers > 0),
        prefetch_factor=(config.prefetch_factor if config.num_workers > 0 else None),
    )
    train_loader = DataLoader(train_ds, shuffle=True, drop_last=True, **loader_kwargs)
    val_loader = DataLoader(val_ds, shuffle=False, drop_last=False, **loader_kwargs)

    # Calibrate latent scale for diffusion (needs train_loader)
    if config.mode == "diffusion" and config.latent_scale == 0.0:
        config.latent_scale = calibrate_latent_scale(ae, train_loader, device)
    if config.mode == "diffusion":
        print(f"  latent_scale = {config.latent_scale:.4f}")

    optimizer = torch.optim.AdamW(
             raw_model.parameters(), lr=config.lr, weight_decay=config.weight_decay,
             betas=(0.9, 0.95))

    ema_model = None


    if config.use_ema:
        if config.mode == "diffusion":
            ema_model = DiT(DiTConfig(latent_dim=ae_latent_dim)).to(device)
        elif config.mode == "ae":
            ema_model = LatentAE(LatentAEConfig(latent_dim=config.ae_latent_dim, kl_beta=config.ae_kl_beta, downsample=config.ae_downsample, d_model=config.ae_d_model)).to(device)
        elif config.mode == "two_stage":
            ema_model = CoarseToFineAudioLM(coarse_config=coarse_cfg, fine_config=fine_cfg).to(device)
        else:
            ema_model = AudioLM(ModelConfig()).to(device)
        if config.resume and "ema_model" in ckpt:
            ema_sd = ckpt["ema_model"]
            if any(k.startswith("_orig_mod.") for k in ema_sd):
                ema_sd = {k.replace("_orig_mod.", "", 1): v for k, v in ema_sd.items()}
            ema_model.load_state_dict(ema_sd)
        else:
            ema_model.load_state_dict(raw_model.state_dict())
        ema_model.eval()
        print("EMA enabled (mode={})".format(config.mode))

    Path(config.out_dir).mkdir(parents=True, exist_ok=True)
    (Path(config.out_dir) / "samples").mkdir(parents=True, exist_ok=True)

    step = resume_step
    loader_iter = iter(train_loader)
    raw_model.train()
    pbar = tqdm(initial=resume_step, total=config.max_steps,
                desc="train", unit="step", dynamic_ncols=True)
    steps_without_improvement = 0
    while step < config.max_steps:
        # Accumulate loss on-device across grad-accum micro-batches and call
        # .item() only ONCE per optimizer step. Calling .item() per micro-batch
        # forces a CUDA sync that serializes CPU/GPU and is the dominant cost on
        # this small model (overhead-bound regime).
        running_loss = torch.zeros((), device=device, dtype=torch.float32)
        for _ in range(config.grad_accum):
            try:
                tokens, mask = next(loader_iter)
            except StopIteration:
                loader_iter = iter(train_loader)
                tokens, mask = next(loader_iter)
            tokens, mask = tokens.to(device), mask.to(device)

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
                    )
                elif config.mode == "ae":
                    current_kl_beta = min(config.ae_kl_beta, config.ae_kl_beta * (step / config.ae_kl_warmup_steps))
                    total_loss, ce_loss, kl_loss = train_step_ae(
                        model, tokens, mask,
                        pad_token=CODEBOOK_SIZE,
                        label_smooth=config.label_smooth,
                        kl_beta=current_kl_beta,
                        codebook_weights=config.codebook_weights,
                    )
                    loss = total_loss
                else:
                    loss = train_step(model, tokens, mask,
                                    pad_token=CODEBOOK_SIZE,
                                    label_smooth=config.label_smooth,
                                    codebook_weights=config.codebook_weights)
            (loss / config.grad_accum).backward()
            running_loss += loss.detach()

        torch.nn.utils.clip_grad_norm_(raw_model.parameters(), max_norm=1.0)

        lr = get_lr(step, config)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

        if config.use_ema:
            with torch.no_grad():
                for ema_p, model_p in zip(ema_model.parameters(), raw_model.parameters()):
                    ema_p.mul_(config.ema_decay).add_(model_p, alpha=1 - config.ema_decay)

        avg_loss = (running_loss / config.grad_accum).item()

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

        if step % config.eval_every == 0:
            eval_model = ema_model if config.use_ema else raw_model
            eval_model.eval()

            val_loss_total = 0.0
            per_cb_total = [0.0] * n_cb
            val_batches = 0
            for val_tokens, val_mask in val_loader:
                val_tokens = val_tokens.to(device)
                val_mask = val_mask.to(device)
                with torch.no_grad():
                    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=config.bf16):
                        if config.mode == "diffusion":
                            _, _, z = ae.encode(val_tokens)
                            z = z / config.latent_scale
                            vloss = diffusion_loss(
                                eval_model, z, lognormal_sigma(z.size(0),
                                    loc=config.diff_sigma_loc, scale=config.diff_sigma_scale,
                                    device=z.device)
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
                            bos_frame = torch.full(
                                (B, 1, n_q), CODEBOOK_SIZE,
                                dtype=val_tokens.dtype, device=device,
                            )
                            input_tokens = torch.cat([bos_frame, val_tokens[:, :-1, :]], dim=1)
                            logits = eval_model(input_tokens, cond_codes=val_tokens)
                            targets = val_tokens.masked_fill(
                                ~val_mask.unsqueeze(-1), CODEBOOK_SIZE
                            )
                            vloss = weighted_lm_loss(
                                logits, targets, weights=list(config.codebook_weights),
                                ignore_index=CODEBOOK_SIZE,
                                label_smoothing=config.label_smooth,
                            )
                        if config.mode != "diffusion":
                            for k in range(n_cb):
                                cb_loss = F.cross_entropy(
                                    logits[:, :, k].reshape(-1, logits.size(-1)),
                                    targets[:, :, k].reshape(-1),
                                    ignore_index=CODEBOOK_SIZE,
                                    label_smoothing=config.label_smooth,
                                )
                                per_cb_total[k] += cb_loss.item()
                val_loss_total += vloss.item()
                val_batches += 1
            val_loss = val_loss_total / val_batches
            per_cb_avg = [t / val_batches for t in per_cb_total]
            cb_str = "  ".join(f"cb{k}={v:.4f}" for k, v in enumerate(per_cb_avg))
            pbar.write(f"step {step}  val_loss={val_loss:.4f}  {cb_str}")

            if config.log_csv:
                log_path = Path(config.log_csv)
                log_path.parent.mkdir(parents=True, exist_ok=True)
                is_new = not log_path.exists()
                with open(log_path, "a", newline="") as f:
                    w = csv.writer(f)
                    if is_new:
                        w.writerow(["step", "val_loss"])
                    w.writerow([step, f"{val_loss:.4f}"])

                # Per-codebook loss in a separate CSV
                cb_path = log_path.parent / "per_codebook_log.csv"
                cb_new = not cb_path.exists()
                with open(cb_path, "a", newline="") as f:
                    w = csv.writer(f)
                    if cb_new:
                        w.writerow(["step"] + [f"cb{k}" for k in range(len(per_cb_avg))])
                    w.writerow([step] + [f"{v:.4f}" for v in per_cb_avg])

            plot_path = Path(config.out_dir) / "training_plot.png"
            plot_training(csv_path=config.log_csv, output_path=str(plot_path))

            if config.eval_generate and config.mode not in ("ae", "diffusion"):
                try:
                    wav = generate_audio(eval_model, seconds=config.eval_seconds,
                                         device=device, use_cache=True)
                    sample_path = Path(config.out_dir) / "samples" / f"step{step}.wav"
                    save_audio(wav, str(sample_path), sample_rate=SAMPLE_RATE)
                    pbar.write(f"saved sample: {sample_path}")
                except Exception:
                    pbar.write("eval sample generation failed (model may be too early)")
            if config.mode == "diffusion" and config.eval_generate:
                try:
                    from .generate import sample_diffusion, decode_audio
                    z = sample_diffusion(eval_model, ae, config.latent_scale,
                                         seconds=config.eval_seconds)
                    wav = decode_audio(z, ae, device)
                    sample_path = Path(config.out_dir) / "samples" / f"diff_step{step}.wav"
                    save_audio(wav, str(sample_path), sample_rate=SAMPLE_RATE)
                    pbar.write(f"saved diffusion sample: {sample_path}")
                except Exception as e:
                    pbar.write(f"diffusion sample failed: {e}")

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                steps_without_improvement = 0
                if config.mode == "diffusion":
                    ckpt_save = {"dit": raw_model.state_dict(),
                                 "ae_config": {"d_model": 1024, "latent_dim": 768, "downsample": 2},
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
                             "ae_config": {"d_model": 1024, "latent_dim": 768, "downsample": 2},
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
            ckpt = Path(config.out_dir) / f"lm_step{step}.pt"
            torch.save(ckpt_save, ckpt)
            pbar.write(f"saved {ckpt}")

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
    parser.add_argument("--out_dir", type=str, default="checkpoints")
    parser.add_argument("--resume", type=str, default=None,
                        help="Resume from a checkpoint file")
    parser.add_argument("--num_workers", type=int, default=2,
                        help="DataLoader worker processes (0 = sync in main; default 2)")
    parser.add_argument("--no-compile", action="store_true",
                        help="Disable torch.compile (use eager mode)")
    parser.add_argument("--lr_floor", type=float, default=0.01,
                        help="LR floor as fraction of peak (default 0.01)")
    parser.add_argument("--codebook_weights", type=float, nargs="+",
                        default=[1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
                        help="Per-codebook loss weights (n_codebooks floats)")
    parser.add_argument("--mode", type=str, default="single",
                        choices=["single", "two_stage", "ae", "diffusion"],
                        help="'single'=AudioLM, 'two_stage'=CoarseToFine, 'ae'=LatentAE, 'diffusion'=DiT"
                        "  (requires --ae_checkpoint)")
    parser.add_argument("--ae_latent_dim", type=int, default=512,
                        help="Latent AE: latent dimension (default 512)")
    parser.add_argument("--ae_kl_beta", type=float, default=1e-4,
                        help="Latent AE: KL loss weight (default 1e-4)")
    parser.add_argument("--ae_checkpoint", type=str, default=None,
                        help="Frozen AE .pt path (required for --mode diffusion)")
    parser.add_argument("--latent_scale", type=float, default=0.0,
                        help="Latent scale factor (0=auto-calibrate)")
    parser.add_argument("--n_sample_steps", type=int, default=30,
                        help="DPM++ 2M sampling steps")
    parser.add_argument("--ae_kl_warmup_steps", type=int, default=5000,
                        help="Linear warmup steps for KL beta (default 5000)")
    parser.add_argument("--ae_downsample", type=int, default=2,
                        help="Latent AE temporal compression factor: 2 or 4 (default 2)")
    parser.add_argument("--ae_d_model", type=int, default=1024,
                        help="Latent AE hidden dimension (default 1024)")
    parser.add_argument("--coarse_codebooks", type=int, default=2,
                        help="Number of coarse codebooks (two-stage mode, default 2)")
    parser.add_argument("--fine_codebooks", type=int, default=4,
                        help="Number of fine codebooks (two-stage mode, default 4)")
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
        mode=args.mode,
        coarse_codebooks=args.coarse_codebooks,
        fine_codebooks=args.fine_codebooks,
        ae_latent_dim=args.ae_latent_dim,
        ae_kl_beta=args.ae_kl_beta,
        ae_kl_warmup_steps=args.ae_kl_warmup_steps,
        ae_downsample=args.ae_downsample,
        ae_d_model=args.ae_d_model,
        ae_checkpoint=args.ae_checkpoint,
        latent_scale=args.latent_scale,
        n_sample_steps=args.n_sample_steps,
    )
    train(config)


if __name__ == "__main__":
    _cli()
