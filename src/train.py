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
    .\\.venv\\Scripts\\python.exe -m src.train --batch_size 8 --grad_accum 4 --max_steps 4000

    .\\.venv\\Scripts\\python.exe -m src.train --resume checkpoints\\lm_step6000.pt --max_steps 20000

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

from .model import AudioLM, ModelConfig, lm_loss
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
    label_smooth: float = 0.1
    seed: int = 42
    val_size: int = 168
    patience: int = 5
    ema_decay: float = 0.999
    use_ema: bool = True
    eval_generate: bool = True
    eval_seconds: float = 3.0
    log_csv: str | None = "checkpoints/training_log.csv"
    resume: str | None = None
    no_compile: bool = False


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
    """Run a single forward + backward pass.

    tokens : [B, T, n_q] long  — parallel codebook frame codes (no flatten).
    mask   : [B, T] bool       — True at valid (non-pad) frames.
    pad_token: int             — id used for BOS and padding (typically 1024).

    The model is fed a shifted input (BOS frame, then frames 0..T-2) and must
    predict the all-codebook target at each frame position (next-frame
    prediction across n_q codebooks in parallel).
    """
    B, T, n_q = tokens.shape

    bos_frame = torch.full(
        (B, 1, n_q), pad_token, dtype=tokens.dtype, device=tokens.device
    )
    # Input frame t is codes[t-1] (with t=0 being BOS); predict codes[t].
    input_tokens = torch.cat([bos_frame, tokens[:, :-1, :]], dim=1)  # [B, T, n_q]

    logits = model(input_tokens)                     # [B, T, n_q, vocab]
    targets = tokens.masked_fill(~mask.unsqueeze(-1), pad_token)  # [B, T, n_q]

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

    raw_model = AudioLM(ModelConfig()).to(device)

    resume_step = 0
    best_val_loss = float("inf")
    if config.resume:
        import sys as _sys
        torch.serialization.add_safe_globals([TrainConfig])
        setattr(_sys.modules.get("__main__", _sys.modules["builtins"]), "TrainConfig", TrainConfig)
        ckpt = torch.load(config.resume, map_location=device, weights_only=False)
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
    train_loader = DataLoader(train_ds, batch_size=config.batch_size,
                              shuffle=True, collate_fn=collate_fn,
                              num_workers=0, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=config.batch_size,
                            shuffle=False, collate_fn=collate_fn,
                            num_workers=0, drop_last=False)

    optimizer = torch.optim.AdamW(
             raw_model.parameters(), lr=config.lr, weight_decay=config.weight_decay,
             betas=(0.9, 0.95))

    ema_model = None
    if config.use_ema:
        ema_model = AudioLM(ModelConfig()).to(device)
        if config.resume and "ema_model" in ckpt:
            ema_sd = ckpt["ema_model"]
            if any(k.startswith("_orig_mod.") for k in ema_sd):
                ema_sd = {k.replace("_orig_mod.", "", 1): v for k, v in ema_sd.items()}
            ema_model.load_state_dict(ema_sd)
        else:
            ema_model.load_state_dict(raw_model.state_dict())
        ema_model.eval()
        print("EMA enabled")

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
                loss = train_step(model, tokens, mask,
                                pad_token=CODEBOOK_SIZE,
                                label_smooth=config.label_smooth)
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
            val_batches = 0
            for val_tokens, val_mask in val_loader:
                val_tokens = val_tokens.to(device)
                val_mask = val_mask.to(device)
                B, T, n_q = val_tokens.shape
                bos_frame = torch.full(
                    (B, 1, n_q), CODEBOOK_SIZE,
                    dtype=val_tokens.dtype, device=device,
                )
                input_tokens = torch.cat([bos_frame, val_tokens[:, :-1, :]], dim=1)
                with torch.no_grad():
                    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=config.bf16):
                        logits = eval_model(input_tokens)
                        targets = val_tokens.masked_fill(
                            ~val_mask.unsqueeze(-1), CODEBOOK_SIZE
                        )
                        vloss = F.cross_entropy(
                            logits.reshape(-1, logits.size(-1)),
                            targets.reshape(-1),
                            ignore_index=CODEBOOK_SIZE,
                        )
                val_loss_total += vloss.item()
                val_batches += 1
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

            if config.eval_generate:
                try:
                    wav = generate_audio(eval_model, seconds=config.eval_seconds,
                                         device=device, use_cache=True)
                    sample_path = Path(config.out_dir) / "samples" / f"step{step}.wav"
                    save_audio(wav, str(sample_path), sample_rate=SAMPLE_RATE)
                    pbar.write(f"saved sample: {sample_path}")
                except Exception:
                    pbar.write("eval sample generation failed (model may be too early)")

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                steps_without_improvement = 0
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
    parser.add_argument("--no-compile", action="store_true",
                        help="Disable torch.compile (use eager mode)")
    args = parser.parse_args()

    config = TrainConfig(
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        max_steps=args.max_steps,
        lr=args.lr,
        out_dir=args.out_dir,
        resume=args.resume,
        no_compile=args.no_compile,
    )
    train(config)


if __name__ == "__main__":
    _cli()
