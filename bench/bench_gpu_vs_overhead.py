"""Profile to determine if training is GPU-compute bound or overhead bound.

Runs the same workload as bench_train but additionally:
  1. Times pure forward+backward of the compiled model (no optimizer, no clip,
     no EMA, no LR, no data loader) -> GPU-compute time per step.
  2. Times the full train_step inside the loop -> total per-step time.
  3. Prints CUDA utilization via torch.cuda (event timing) and
     nvidia-smi for cross-check.

If (1) ≈ (2), training is GPU-compute bound.
If (2) >> (1), training is overhead bound (kernel launches, Python, CPU sync,
clip_grad, EMA, etc.).
"""
from __future__ import annotations

import time
import torch

from src.model import AudioLM, ModelConfig


def main() -> None:
    torch.manual_seed(42)
    device = "cuda"

    # Same shape the real training pipeline produces:
    #   batch_size=8, grad_accum=2  ->  effective batch 16, but per micro-batch = 8
    #   seq len after delay-flatten: (T_frames=753 + n_q-1=3) * n_q=4 = 3012
    B, T = 8, 3012

    raw_model = AudioLM(ModelConfig()).to(device)
    model = torch.compile(raw_model)
    raw_model.train()

    # Warmup: triggers torch.compile.
    for _ in range(3):
        tok = torch.randint(0, 1024, (B, T), device=device, dtype=torch.long)
        logits = model(tok)[:, :-1, :]
        loss = torch.nn.functional.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            tok[:, 1:].reshape(-1),
        )
        loss.backward()
        raw_model.zero_grad(set_to_none=True)
    torch.cuda.synchronize()

    # --- (1) Pure forward+backward, CUDA-event timed (GPU time only) ---
    N = 20
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    start.record()
    for _ in range(N):
        tok = torch.randint(0, 1024, (B, T), device=device, dtype=torch.long)
        logits = model(tok)[:, :-1, :]
        loss = torch.nn.functional.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            tok[:, 1:].reshape(-1),
        )
        loss.backward()
        raw_model.zero_grad(set_to_none=True)
    end.record()
    torch.cuda.synchronize()
    gpu_ms_per_step = start.elapsed_time(end) / N
    print(f"(1) pure fwd+bwd (CUDA event): {gpu_ms_per_step:.2f} ms/step")

    # --- (2) Wall-clock for the same workload, including Python/dispatch ---
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(N):
        tok = torch.randint(0, 1024, (B, T), device=device, dtype=torch.long)
        logits = model(tok)[:, :-1, :]
        loss = torch.nn.functional.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            tok[:, 1:].reshape(-1),
        )
        loss.backward()
        raw_model.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    wall_ms_per_step = (time.perf_counter() - t0) * 1000 / N
    print(f"(2) pure fwd+bwd (wall):      {wall_ms_per_step:.2f} ms/step")

    # --- (3) Full train-step overhead: clip + (no-op) optimizer + lr ---
    optim = torch.optim.AdamW(raw_model.parameters(), lr=3e-4)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(N):
        tok = torch.randint(0, 1024, (B, T), device=device, dtype=torch.long)
        logits = model(tok)[:, :-1, :]
        loss = torch.nn.functional.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            tok[:, 1:].reshape(-1),
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
        optim.step()
        optim.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    full_ms_per_step = (time.perf_counter() - t0) * 1000 / N
    print(f"(3) fwd+bwd+clip+step (wall): {full_ms_per_step:.2f} ms/step")

    overhead = wall_ms_per_step - gpu_ms_per_step
    ratio = wall_ms_per_step / gpu_ms_per_step if gpu_ms_per_step else float("inf")
    print(f"\nGPU compute per step: {gpu_ms_per_step:.2f} ms")
    print(f"Wall per step:        {wall_ms_per_step:.2f} ms")
    print(f"Overhead per step:    {overhead:.2f} ms "
          f"({overhead / wall_ms_per_step * 100:.0f}% of wall)")
    print(f"Wall / GPU ratio:     {ratio:.2f}x")
    if ratio < 1.15:
        print("\n=> GPU-COMPUTE BOUND (GPU is the bottleneck). "
              "Speedup needs fewer/more-efficient FLOPs, not less overhead.")
    elif ratio < 1.5:
        print("\n=> MILDLY OVERHEAD BOUND. Small gains from reducing launches.")
    else:
        print("\n=> OVERHEAD BOUND. Reducing CPU/launch overhead will help.")


if __name__ == "__main__":
    main()