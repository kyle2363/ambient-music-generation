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
    .\\.venv\\Scripts\\python.exe -m src.train --epochs 50 --batch_size 8 --grad_accum 4

Run the test:
    .\\.venv\\Scripts\\python.exe -m pytest tests/test_train.py -s
============================================================================
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .model import AudioLM, ModelConfig, lm_loss
from .dataset import (
    AudioCodeDataset,
    CACHE_DIR,
    collate_fn,
    LM_N_CODEBOOKS,
)
from .encode import CODEBOOK_SIZE


# ============================================================================
#  Training configuration
# ============================================================================
@dataclass
class TrainConfig:
    """Configuration for the training loop.

    ------------------------------------------------------------------
    IMPLEMENTATION GUIDE
    ------------------------------------------------------------------
    Fields:
    batch_size   : int   = 8         # physical batch (fits in 16GB with bf16)
    grad_accum   : int   = 4         # gradient accumulation steps
    lr           : float = 3e-4      # peak learning rate
    weight_decay : float = 0.1
    warmup_steps : int   = 2000      # linear warmup
    max_steps    : int   = 50000     # total optimizer steps (not epochs)
    eval_every   : int   = 1000      # steps between eval checks
    save_every   : int   = 5000      # steps between checkpoint saves
    out_dir      : str   = "checkpoints"
    bf16         : bool  = True      # use bf16 autocast
    label_smooth : float = 0.1       # cross-entropy label smoothing
    seed         : int   = 42

    Why not epochs? With 210 clips and batch 8, one epoch = ~26 steps.
    50k steps / 26 = ~1900 epochs — "epochs" is meaningless. Count steps.
    """
    batch_size: int = 8
    grad_accum: int = 4
    lr: float = 3e-4
    weight_decay: float = 0.1
    warmup_steps: int = 2000
    max_steps: int = 50000
    eval_every: int = 1000
    save_every: int = 5000
    out_dir: str = "checkpoints"
    bf16: bool = True
    label_smooth: float = 0.1
    seed: int = 42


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
         return config.lr * 0.1   
    progress = (step - config.warmup_steps) / (config.max_steps - config.warmup_steps)
    return config.lr * 0.5 * (1.0 + math.cos(math.pi * progress))
    


# ============================================================================
#  Train one step (forward + backward, no optimizer step)
# ============================================================================
def train_step(
    model: AudioLM,
    tokens: torch.Tensor,
    mask: torch.Tensor,
    pad_token: int,
    label_smooth: float,
) -> torch.Tensor:
    """Run a single forward + backward pass. Returns the loss scalar.

    ------------------------------------------------------------------
    IMPLEMENTATION GUIDE
    ------------------------------------------------------------------
    1. tokens, mask are on GPU. tokens: [B, T], mask: [B, T].
    2. Build targets for next-token prediction:
         targets = tokens.clone()
         targets[:, :-1] = tokens[:, 1:]      # shift left
         targets[:, -1] = pad_token           # last position predicts pad (ignore)
         targets[~mask] = pad_token           # ignore pad positions in loss
       (pad_token is the ignore_index in cross_entropy.)
    3. Forward:
         logits = model(tokens)               # [B, T, vocab]
    4. Loss (use lm_loss from model.py, or inline):
         loss = F.cross_entropy(
             logits.reshape(-1, logits.size(-1)),
             targets.reshape(-1),
             ignore_index=pad_token,
             label_smoothing=label_smooth,
         )
    5. loss.backward()   # accumulate gradients
    6. Return loss.detach() for logging.

    Note: The caller handles gradient scaling (if bf16), gradient clipping,
    and the optimizer step. This function only does forward+backward so it
    composes cleanly with gradient accumulation.
    """
    targets = tokens.clone()
    targets[:, :-1] = tokens[:, 1:]      # shift left
    targets[:, -1] = pad_token           # last position predicts pad (ignore)
    targets[~mask] = pad_token

    logits = model(tokens)

    loss = F.cross_entropy(
        logits.reshape(-1, logits.size(-1)),
        targets.reshape(-1),
        ignore_index=pad_token,
        label_smoothing=label_smooth,
    )
    return loss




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
    model = AudioLM(ModelConfig()).to(device)
    print(f"Model params: {model.num_params()/1e6:.1f}M")
    if device == "cuda":
        model = torch.compile(model)
        print("torch.compile enabled")
    dataset = AudioCodeDataset(CACHE_DIR)
    loader = DataLoader(dataset, batch_size=config.batch_size,
                        shuffle=True, collate_fn=collate_fn,
                        num_workers=0, drop_last=True)
    optimizer = torch.optim.AdamW(
             model.parameters(), lr=config.lr, weight_decay=config.weight_decay,
             betas=(0.9, 0.95))
    Path(config.out_dir).mkdir(parents=True, exist_ok=True)

    step = 0
    loader_iter = iter(loader)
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

            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=config.bf16):
                loss = train_step(model, tokens, mask,
                                pad_token=CODEBOOK_SIZE,
                                label_smooth=config.label_smooth)
            (loss / config.grad_accum).backward()
            accum_loss += loss.item()

        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        lr = get_lr(step, config)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        step += 1

        if step % 100 == 0:
            print(f"step {step}/{config.max_steps}  loss={accum_loss/config.grad_accum:.4f}  lr={lr:.2e}")

        if step % config.eval_every == 0:
            pass
        if step % config.save_every == 0:
            ckpt = Path(config.out_dir) / f"lm_step{step}.pt"
            torch.save({"model": model.state_dict(), "step": step, "config": config}, ckpt)
            print(f"saved {ckpt}")




# ============================================================================
#  CLI
# ============================================================================
def _cli() -> None:
    """CLI entry point for training.

    ------------------------------------------------------------------
    IMPLEMENTATION GUIDE
    ------------------------------------------------------------------
    1. import argparse
    2. parser with --batch_size, --grad_accum, --max_steps, --lr, --out_dir
    3. Build TrainConfig from args (use defaults for the rest).
    4. Call train(config).
    """
    import argparse

    parser = argparse.ArgumentParser(description="Train AudioLM")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--grad_accum", type=int, default=4)
    parser.add_argument("--max_steps", type=int, default=50000)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--out_dir", type=str, default="checkpoints")
    args = parser.parse_args()

    config = TrainConfig(
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        max_steps=args.max_steps,
        lr=args.lr,
        out_dir=args.out_dir,
    )
    train(config)


if __name__ == "__main__":
    _cli()
