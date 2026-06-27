"""Profile a single training step with torch.profiler.

Usage:
    .\.venv\Scripts\python.exe bench\bench_profile.py
    .\.venv\Scripts\python.exe bench\bench_profile.py --no-compile
    .\.venv\Scripts\python.exe bench\bench_profile.py --compile reduce-overhead
"""
from __future__ import annotations

import argparse
import time
import torch

from src.model import AudioLM, ModelConfig
from src.dataset import AudioCodeDataset, collate_fn, CACHE_DIR, LM_N_CODEBOOKS
from src.encode import CODEBOOK_SIZE
from src.train import train_step


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--no-compile", action="store_true")
    p.add_argument("--compile", default=None,
                   help="torch.compile mode (e.g. default, reduce-overhead, max-autotune)")
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--grad_accum", type=int, default=4)
    p.add_argument("--n_warmup", type=int, default=3)
    p.add_argument("--n_meas", type=int, default=8)
    p.add_argument("--no-prof", action="store_true",
                   help="skip torch.profiler; just time steps")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(42)

    raw = AudioLM(ModelConfig()).to(device)
    print(f"params: {raw.num_params() / 1e6:.2f}M  device={device}")
    if device == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        free, total = torch.cuda.mem_get_info()
        print(f"VRAM free: {free / 1e9:.2f} GB / {total / 1e9:.2f} GB")

    model = raw
    compile_mode = None if args.no_compile else (args.compile or "default")
    if device == "cuda" and compile_mode is not None:
        print(f"torch.compile mode={compile_mode}")
        model = torch.compile(raw, mode=compile_mode)

    # Build a tiny dataset just so we can pull a real batch.
    ds = AudioCodeDataset(CACHE_DIR, subset="train", val_size=12)
    print(f"dataset: {len(ds)} clips")
    loader = torch.utils.data.DataLoader(
        ds, batch_size=args.batch_size, shuffle=True,
        collate_fn=collate_fn, num_workers=0, drop_last=True,
    )
    it = iter(loader)
    tokens, mask = next(it)
    tokens = tokens.to(device); mask = mask.to(device)
    print(f"batch tokens shape: {tuple(tokens.shape)}  "
          f"min_len={int(mask.sum(1).min().item())}  "
          f"max_len={int(mask.sum(1).max().item())}")

    opt = torch.optim.AdamW(raw.parameters(), lr=3e-4, weight_decay=0.1, betas=(0.9, 0.95))

    # Warmup (also triggers compilation)
    raw.train()
    print("warmup...")
    for i in range(args.n_warmup):
        try:
            t, m = next(it)
        except StopIteration:
            it = iter(loader); t, m = next(it)
        t = t.to(device); m = m.to(device)
        if device == "cuda":
            torch.compiler.cudagraph_mark_step_begin()
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=True):
            loss = train_step(model, t, m, pad_token=CODEBOOK_SIZE, label_smooth=0.1)
        (loss / args.grad_accum).backward()
        opt.step(); opt.zero_grad(set_to_none=True)
        if device == "cuda":
            torch.cuda.synchronize()
        print(f"  warmup {i}: loss={loss.item():.4f}")

    if device == "cuda":
        torch.cuda.synchronize()

    if not args.no_prof:
        from torch.profiler import profile, ProfilerActivity
        activities = [ProfilerActivity.CPU]
        if device == "cuda":
            activities.append(ProfilerActivity.CUDA)

        with profile(
            activities=activities,
            record_shapes=False,
            with_stack=False,
            with_modules=True,
        ) as prof:
            with torch.profiler.record_function("train_step_full"):
                for i in range(args.n_meas):
                    try:
                        t, m = next(it)
                    except StopIteration:
                        it = iter(loader); t, m = next(it)
                    t = t.to(device); m = m.to(device)
                    if device == "cuda":
                        torch.compiler.cudagraph_mark_step_begin()
                    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=True):
                        loss = train_step(model, t, m, pad_token=CODEBOOK_SIZE,
                                          label_smooth=0.1)
                    (loss / args.grad_accum).backward()
                    opt.step(); opt.zero_grad(set_to_none=True)
                    if device == "cuda":
                        torch.cuda.synchronize()

    # Pure timing run (no profiler) for wall-clock per-step
    if device == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    accum_loss = 0.0
    for i in range(args.n_meas):
        for _ in range(args.grad_accum):
            try:
                t, m = next(it)
            except StopIteration:
                it = iter(loader); t, m = next(it)
            t = t.to(device); m = m.to(device)
            if device == "cuda":
                torch.compiler.cudagraph_mark_step_begin()
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=True):
                loss = train_step(model, t, m, pad_token=CODEBOOK_SIZE, label_smooth=0.1)
            (loss / args.grad_accum).backward()
            accum_loss += loss.item()
        opt.step(); opt.zero_grad(set_to_none=True)
    if device == "cuda":
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    print(f"\nTIMING: {args.n_meas} optimizer-steps in {dt:.3f}s "
          f"-> {dt / args.n_meas * 1000:.2f} ms/opt-step "
          f"(effective batch {args.batch_size * args.grad_accum})")
    print(f"  mean loss: {accum_loss / (args.n_meas * args.grad_accum):.4f}")

    if not args.no_prof:
        print("\n==== TOP BY CUDA TIME ====")
        print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=25))
        print("\n==== TOP BY CPU TIME ====")
        print(prof.key_averages().table(sort_by="cpu_time_total", row_limit=15))
        print("\n==== TOP BY CUDA MEM ====")
        print(prof.key_averages().table(sort_by="cuda_memory_usage", row_limit=15))

        prof.export_chrome_trace("bench/trace.json")
        print("trace written to bench/trace.json")


if __name__ == "__main__":
    main()