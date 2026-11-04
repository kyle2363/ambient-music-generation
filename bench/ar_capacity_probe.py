r"""Bounded memory/throughput probe; not a model-quality benchmark.

Run from the repository root:
    .\.venv\Scripts\python.exe -m bench.ar_capacity_probe --out work/ar_capacity.json
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .ar_redesign_probe import ModelConfig, Parallel, ROOT, pattern


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(42)
    cfg = ModelConfig(d_model=512, n_heads=8, n_kv_heads=4, n_layers=12,
                      d_ff=2304, dropout=0, max_seq_len=2304,
                      use_melody_head=False, use_code_cond=False)
    model = Parallel(cfg).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    meta = json.loads((ROOT / 'data/encoded_cache/cache.index.json').read_text())
    data = np.memmap(ROOT / 'data/encoded_cache/cache.bin', dtype=np.int16,
                     mode='r', shape=(meta['frames'], 4))
    results = []
    # Reuse the same weights across lengths: memory/throughput, not quality.
    for seconds in (8, 20):
        frames = seconds * 75
        codes = torch.stack([
            torch.from_numpy(np.array(data[s['offset'] + 750:s['offset'] + 750 + frames],
                                      dtype=np.int64))
            for s in meta['songs'][:4]
        ]).cuda()
        sequence = pattern(codes)
        inputs = sequence[:, :-1]
        targets = sequence[:, 1:].masked_fill(sequence[:, 1:] == 1024, -100)
        torch.cuda.reset_peak_memory_stats()
        times, losses = [], []
        for _ in range(12):
            torch.cuda.synchronize()
            started = time.perf_counter()
            with torch.autocast('cuda', dtype=torch.bfloat16):
                logits = model(inputs)
                loss = F.cross_entropy(logits.reshape(-1, 1024), targets.reshape(-1),
                                       ignore_index=-100)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
            optimizer.step()
            torch.cuda.synchronize()
            times.append(time.perf_counter() - started)
            losses.append(float(loss.detach()))
        result = dict(seconds=seconds, batch_size=4,
                      parameters=sum(p.numel() for p in model.parameters()),
                      dtype='bf16 autocast, fp32 parameters', compiled=False,
                      steps=12, warm_step_median_seconds=float(np.median(times[3:])),
                      peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                      peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,
                      loss_start=losses[0], loss_end=losses[-1])
        results.append(result)
        print(json.dumps(result), flush=True)
        del sequence, inputs, targets, logits, loss, codes
        torch.cuda.empty_cache()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
