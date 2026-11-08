"""Explicit <=45-second GPU work check. Never launches a training run."""
import os
from pathlib import Path
import threading
import time

import torch

from src.ar.audio import Codec
from src.ar.config import TrainConfig
from src.ar.data import CodeStore, atomic_json
from src.ar.train import optimizer_for
from src.ar_guided.guide import extract, fit, normalize
from src.ar_guided.model import GuidedAR
from src.ar_guided.train import loss_for


def main():
    torch.set_num_threads(2)
    store = CodeStore('data/dac8_corpus_expanded/manifest.json')
    cfg = TrainConfig.load('configs/ar_guided.json')
    rows = [{'group': g, 'start': (store.groups[g]['frames']-600)//2}
            for g in sorted(store.manifest['splits']['train']) if store.groups[g]['frames'] >= 600][:2]
    codes, lengths = store.batch(rows, 600)
    timer = threading.Timer(45, lambda: os._exit(124))
    timer.daemon = True
    timer.start()
    started = time.monotonic()
    try:
        codec = Codec(store.manifest['codec'], device='cuda')
        torch.cuda.reset_peak_memory_stats()
        raw = torch.stack([extract(codec.decode(codes[i:i+1].cuda())) for i in range(2)])
        torch.cuda.synchronize()
        decode_seconds = time.monotonic()-started
        decode_peak = torch.cuda.max_memory_allocated()/2**20
        del codec
        torch.cuda.empty_cache()
        model = GuidedAR(cfg.model).cuda().train()
        optimizer = optimizer_for(model, cfg)
        x = codes[..., :2].repeat(2, 1, 1).cuda()
        guide = normalize(raw, fit(raw)).repeat(2, 1, 1).cuda()
        lens = lengths.repeat(2).cuda()
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        begin_updates = time.monotonic()
        for _ in range(2):
            optimizer.zero_grad(set_to_none=True)
            for _ in range(cfg.grad_accum):
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    loss = loss_for(model, x, lens, guide)[0]
                if not torch.isfinite(loss):
                    raise FloatingPointError('Nonfinite smoke loss')
                (loss/cfg.grad_accum).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
            optimizer.step()
        torch.cuda.synchronize()
        report = {'device': torch.cuda.get_device_name(), 'updates': 2, 'decoded_clips': 2,
                  'decode_seconds_including_codec_load': decode_seconds,
                  'decode_peak_allocated_mib': decode_peak,
                  'seconds_per_update': (time.monotonic()-begin_updates)/2,
                  'training_peak_allocated_mib': torch.cuda.max_memory_allocated()/2**20,
                  'parameters': sum(p.numel() for p in model.parameters()),
                  'total_gpu_phase_seconds': time.monotonic()-started,
                  'quality_evaluated': False, 'checkpoint_saved': False,
                  'outcome': 'finite two-update plumbing check only'}
        atomic_json(Path('runs/ar_guided_checks/gpu_smoke.json'), report)
        print(report)
    finally:
        timer.cancel()


if __name__ == '__main__':
    main()
