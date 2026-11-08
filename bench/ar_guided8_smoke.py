"""Explicit two-update DAC8 check; hard 45-second GPU bound, no pilot launch."""
import os
from pathlib import Path
import threading
import time

import torch

from src.ar.audio import Codec
from src.ar.config import TrainConfig
from src.ar.data import CodeStore, atomic_json
from src.ar.sampling import sample_codes
from src.ar.train import optimizer_for
from src.ar_guided.model import BoundGuide, GuidedAR
from src.ar_guided8.train import Bank, loss_for


def main():
    torch.set_num_threads(2)
    cfg=TrainConfig.load('configs/ar_guided8.json')
    store=CodeStore(cfg.manifest)
    bank=Bank('data/ar_guide_bank_phase1_b_final',store)
    rows=bank.descriptors(cfg.seed,0,cfg.batch_size)
    codes,lengths=store.batch(rows,600)
    watch=threading.Timer(45,lambda:os._exit(124));watch.daemon=True;watch.start()
    started=time.monotonic()
    try:
        model=GuidedAR(cfg.model).cuda().train()
        optimizer=optimizer_for(model,cfg)
        guide=bank.batch(rows,'cuda')
        codes,lengths=codes.cuda(),lengths.cuda()
        torch.cuda.reset_peak_memory_stats()
        begin=time.monotonic()
        for _ in range(2):
            optimizer.zero_grad(set_to_none=True)
            for _ in range(cfg.grad_accum):
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    loss=loss_for(model,codes,lengths,guide)[0]
                if not torch.isfinite(loss):raise FloatingPointError('Nonfinite smoke loss')
                (loss/cfg.grad_accum).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1,error_if_nonfinite=True)
            optimizer.step()
        torch.cuda.synchronize()
        seconds=(time.monotonic()-begin)/2
        peak=torch.cuda.max_memory_allocated()/2**20
        model.eval();bound=BoundGuide(model,guide[:1]);prompt=codes[:1,:5]
        a=sample_codes(bound,12,prompt=prompt,temperature=0,use_cache=True)
        b=sample_codes(bound,12,prompt=prompt,temperature=0,use_cache=False)
        assert torch.equal(a,b) and torch.equal(a[:,:5],prompt) and int(a.max())<1024
        audio=Codec(store.manifest['codec'],device='cuda').decode(a,samples=3840)
        assert audio.shape==(3840,) and torch.isfinite(audio).all()
        report={'updates':2,'n_codebooks':8,'seconds_per_update':seconds,'training_peak_allocated_mib':peak,
                'parameters':sum(p.numel() for p in model.parameters()),'cached_greedy_equal':True,
                'all_eight_prompt_books_preserved':True,'decoded_samples':3840,
                'total_gpu_seconds':time.monotonic()-started,'quality_evaluated':False,'checkpoint_saved':False}
        atomic_json(Path('runs/ar_guided8_checks/gpu_smoke.json'),report);print(report,flush=True)
    finally:watch.cancel()


if __name__=='__main__':main()
