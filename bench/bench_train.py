"""Benchmark harness: time train() for N steps on the real model + real cache.

Usage:
    .\\.venv\\Scripts\\python.exe bench\\bench_train.py
"""
from __future__ import annotations

import time
import torch

from src.train import TrainConfig, train


def main() -> None:
    config = TrainConfig(
        batch_size=8,
        grad_accum=2,
        max_steps=30,
        eval_every=100_000,        # skip eval generation during bench
        save_every=100_000,
        bf16=True,
        val_size=12,
        use_ema=True,
        eval_generate=False,
        log_csv=None,             # no CSV writes during bench
        out_dir="bench/checkpoints",
        warmup_steps=1,
        seed=42,
    )
    t0 = time.perf_counter()
    train(config)
    dt = time.perf_counter() - t0
    print(f"\nBENCH: {config.max_steps} steps in {dt:.3f}s "
          f"-> {dt / config.max_steps * 1000:.2f} ms/step")


if __name__ == "__main__":
    main()