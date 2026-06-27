"""Sweep batch size to show the GPU is starved of work at batch=8.

For each batch size, time pure fwd+bwd (CUDA event) and report:
  ms/step, tokens/s (batch * seq), ms per token
If batch=8 is compute-bound due to underutilization (60 SMs, skinny matmuls),
larger batches should show *sub-linear* ms-per-step growth but *super-linear*
throughput, confirming SM-occupancy is the bottleneck.
"""
from __future__ import annotations

import gc
import torch
import torch.nn.functional as F
from src.model import AudioLM, ModelConfig


def time_one_batch(B: int, T: int, N: int = 10) -> tuple[float, int] | None:
    """Time fwd+bwd in ms/step for given B. Returns (ms, vram_mb) or None on OOM."""
    n_q = 4
    pad = 1024
    try:
        torch.cuda.empty_cache()
        gc.collect()
        torch.manual_seed(42)
        m = AudioLM(ModelConfig()).to("cuda").train()
        cm = torch.compile(m)
        for _ in range(2):  # warmup (compile)
            tok = torch.randint(0, 1024, (B, T, n_q), device="cuda")
            bos = torch.full((B, 1, n_q), pad, device="cuda", dtype=torch.long)
            inp = torch.cat([bos, tok[:, :-1, :]], dim=1)
            l = cm(inp)
            F.cross_entropy(l.reshape(-1, l.size(-1)),
                            tok.reshape(-1),
                            ignore_index=pad).backward()
            m.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        vram_mb = torch.cuda.memory_allocated() // (1024 * 1024)

        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
        s.record()
        for _ in range(N):
            tok = torch.randint(0, 1024, (B, T, n_q), device="cuda")
            bos = torch.full((B, 1, n_q), pad, device="cuda", dtype=torch.long)
            inp = torch.cat([bos, tok[:, :-1, :]], dim=1)
            l = cm(inp)
            F.cross_entropy(l.reshape(-1, l.size(-1)),
                            tok.reshape(-1),
                            ignore_index=pad).backward()
            m.zero_grad(set_to_none=True)
        e.record()
        torch.cuda.synchronize()
        peak_mb = torch.cuda.max_memory_allocated() // (1024 * 1024)
        return s.elapsed_time(e) / N, peak_mb
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        return None
    finally:
        try:
            del m, cm
        except Exception:
            pass
        torch.cuda.empty_cache()


def main() -> None:
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    T = 750                      # ~10 s @ 75 Hz; 4 codebooks (== FRAME_RATE * 10)
    batches = [8, 16, 32, 64]
    print(f"seq T={T}  (RTX 5080 Laptop, 60 SMs, 16 GB)  parallel-head n_q=4")
    print(f"{'B':>4} {'ms/step':>10} {'tok/s':>14} {'ms/tok':>10} "
          f"{'speedup vs 8':>14} {'VRAM (MB)':>12}")
    base_ms = None
    for B in batches:
        res = time_one_batch(B, T)
        if res is None:
            print(f"{B:>4}     OOM")
            continue
        ms, vram = res
        toks = B * T
        if base_ms is None:
            base_ms = ms
            speedup = 1.0
        else:
            speedup = base_ms / ms
        print(f"{B:>4} {ms:>10.2f} {toks/(ms/1000):>14.0f} "
              f"{ms*1000/toks:>10.3f} {speedup:>13.2f}x {vram:>10}")


if __name__ == "__main__":
    main()