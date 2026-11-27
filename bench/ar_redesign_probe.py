"""Disposable AR feasibility probe. Imports baseline source without modifying it."""
from __future__ import annotations
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.model import AudioLM, ModelConfig, RotaryEmbedding, TransformerBlock, RMSNorm
from src.delay_pattern import build_delay_input, flat_to_codes
from src.generate import sample
from src.train import train_step

SPECIAL = 1024


def config():
    return ModelConfig(d_model=128, n_heads=4, n_kv_heads=2, n_layers=4,
                       d_ff=768, dropout=0.0, max_seq_len=2048,
                       use_melody_head=False, use_code_cond=False)


def pattern(codes):
    b, t, k = codes.shape
    seq = torch.full((b, t+k, k), SPECIAL, dtype=torch.long, device=codes.device)
    for i in range(k):
        seq[:, 1+i:1+i+t, i] = codes[:, :, i]
    return seq


class Parallel(nn.Module):
    def __init__(self, cfg=None):
        super().__init__()
        cfg = cfg or config()
        self.emb = nn.ModuleList([nn.Embedding(1025, cfg.d_model) for _ in range(4)])
        self.heads = nn.ModuleList([nn.Linear(cfg.d_model, 1024, bias=False) for _ in range(4)])
        self.rope = RotaryEmbedding(cfg.d_model // cfg.n_heads, max_seq_len=2048)
        self.blocks = nn.ModuleList([TransformerBlock(cfg, self.rope) for _ in range(cfg.n_layers)])
        self.norm = RMSNorm(cfg.d_model)

    def forward(self, tokens, cache=None):
        x = sum(e(tokens[:, :, i]) for i, e in enumerate(self.emb))/2
        offset = cache[0][0].size(2) if cache else 0
        cos, sin = self.rope(offset+x.size(1), x.device)
        cos, sin = cos[offset:], sin[offset:]
        present = []
        for i, block in enumerate(self.blocks):
            x, kv = block(x, cos, sin, past_kv=cache[i] if cache else None)
            present.append(kv)
        logits = torch.stack([h(self.norm(x)) for h in self.heads], dim=2)
        return (logits, present) if cache is not None else logits


@torch.no_grad()
def generate_parallel(model, frames):
    model.eval()
    seq = torch.full((1, frames+4, 4), SPECIAL, dtype=torch.long, device='cuda')
    cache = []
    for s in range(1, frames+4):
        logits, cache = model(seq[:, s-1:s], cache)
        tokens = logits[:, -1].argmax(-1)
        for k in range(4):
            if 0 <= s-1-k < frames:
                seq[:, s, k] = tokens[:, k]
    return torch.stack([seq[:, 1+k:1+k+frames, k] for k in range(4)], dim=-1)


@torch.no_grad()
def generate_flat(model, frames):
    template = build_delay_input(torch.zeros(1,4,frames,dtype=torch.long,device='cuda'),SPECIAL)
    ctx = torch.full((1,1), SPECIAL,dtype=torch.long,device='cuda')
    cache = []
    result=[]
    for p in range(template.size(1)):
        logits,cache=model(ctx,past_kvs=cache,artist_ids=torch.zeros(1,dtype=torch.long,device='cuda'))
        token = logits[:,-1,:1024].argmax(-1,keepdim=True)
        if template[0,p].item()==SPECIAL:
            token.fill_(SPECIAL)
        result.append(token)
        ctx=token
    return flat_to_codes(torch.cat(result,1),4,frames).transpose(1,2)


def run(kind, codes, steps):
    torch.manual_seed(42)
    if kind == 'delayed_parallel':
        m=Parallel().cuda()
        seq=pattern(codes)
        x=seq[:,:-1]
        y=seq[:,1:].masked_fill(seq[:,1:]==SPECIAL,-100)
    else:
        cfg=config()
        cfg.use_code_cond=(kind=='production_flat')
        m=AudioLM(cfg).cuda()
        flat=build_delay_input(codes.transpose(1,2),SPECIAL)
        if kind=='corrected_flat':
            x=torch.cat([torch.full_like(flat[:,:1],SPECIAL),flat[:,:-1]],dim=1)
            y=flat.masked_fill(flat==SPECIAL,-100)
        else:
            x=flat[:,:-1]
            y=flat[:,1:].masked_fill(flat[:,1:]==SPECIAL,-100)
    opt=torch.optim.AdamW(m.parameters(),lr=1e-3,weight_decay=0.0)
    trace=[]
    torch.cuda.reset_peak_memory_stats()
    started=time.perf_counter()
    for step in range(1,steps+1):
        m.train()
        if kind=='production_flat':
            loss,_=train_step(m,codes,torch.ones(codes.shape[:2],dtype=torch.bool,device='cuda'),
                             SPECIAL,0.0,artist_ids=torch.zeros(1,dtype=torch.long,device='cuda'),
                             cfg_dropout_prob=0,codebook_weights=(1,1,1,1),melody_loss_weight=0)
        else:
            logits=m(x) if kind=='delayed_parallel' else m(x,artist_ids=torch.zeros(1,dtype=torch.long,device='cuda'))
            loss=F.cross_entropy(logits.reshape(-1,logits.size(-1)),y.reshape(-1),ignore_index=-100)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(m.parameters(),1.0)
        opt.step()
        if step==1 or step%100==0:
            value=float(loss.detach())
            trace.append({'step':step,'loss':value})
            print(kind,step,round(value,5),flush=True)
        if step>=100 and float(loss.detach())<0.01:
            break
    torch.cuda.synchronize()
    train_seconds=time.perf_counter()-started
    peak_memory=torch.cuda.max_memory_allocated()
    m.eval()
    with torch.no_grad():
        if kind=='production_flat':
            h=m.body_forward(x,artist_ids=torch.zeros(1,dtype=torch.long,device='cuda'))
            logits=m.lm_head(m._add_codebook_cond(h,x))
            eval_logits=m(x,artist_ids=torch.zeros(1,dtype=torch.long,device='cuda'))
        else:
            logits=m(x) if kind=='delayed_parallel' else m(x,artist_ids=torch.zeros(1,dtype=torch.long,device='cuda'))
            eval_logits=logits
        teacher_accuracy=float((logits.argmax(-1)[y!=-100]==y[y!=-100]).float().mean())
        eval_loss=float(F.cross_entropy(eval_logits.reshape(-1,eval_logits.size(-1)),y.reshape(-1),ignore_index=-100))
        train_ce=float(F.cross_entropy(logits.reshape(-1,logits.size(-1)),y.reshape(-1),ignore_index=-100))
        t=time.perf_counter()
        if kind=='delayed_parallel':
            generated=generate_parallel(m,codes.size(1))
            first_logits,kv=m(x[:,:1],[])
            parts=[first_logits]
            for pos in range(1,x.size(1)):
                l,kv=m(x[:,pos:pos+1],kv)
                parts.append(l)
            cached=torch.cat(parts,1)
            cache_diff=float((cached-logits).abs().max())
            cache_argmax_equal=bool(torch.equal(cached.argmax(-1),logits.argmax(-1)))
        elif kind=='corrected_flat':
            generated=generate_flat(m,codes.size(1))
            cache_diff=None;cache_argmax_equal=None
        else:
            generated=sample(m,codes.size(1),n_q=4,temperature=0,device='cuda',use_cache=True).t().unsqueeze(0)
            cache_diff=None;cache_argmax_equal=None
        torch.cuda.synchronize()
        generation_seconds=time.perf_counter()-t
        accuracy=float((generated==codes).float().mean())
        per_cb=[float((generated[:,:,k]==codes[:,:,k]).float().mean()) for k in range(4)]
    result=dict(kind=kind,parameters=sum(p.numel() for p in m.parameters()),steps=step,
                train_seconds=train_seconds,peak_allocated_mib=peak_memory/2**20,
                train_ce=train_ce,validation_path_ce=eval_loss,teacher_forced_accuracy=teacher_accuracy,
                free_generation_token_accuracy=accuracy,free_generation_per_codebook_accuracy=per_cb,
                generation_seconds_including_cache_check=generation_seconds,
                full_vs_cached_logits_max_difference=cache_diff,
                full_vs_cached_greedy_equal=cache_argmax_equal,trace=trace)
    print(json.dumps(result),flush=True)
    del m,opt
    torch.cuda.empty_cache()
    return result,generated.cpu()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--steps',type=int,default=600)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(4)
    meta=json.loads((ROOT/'data/encoded_cache/cache.index.json').read_text())
    song=meta['songs'][0]
    mem=np.memmap(ROOT/'data/encoded_cache/cache.bin',dtype=np.int16,mode='r',shape=(meta['frames'],4))
    start=song['offset']+750
    codes=torch.from_numpy(np.array(mem[start:start+300],dtype=np.int64)).unsqueeze(0).cuda()
    report={'baseline_commit':'c460265','purpose':'Single-clip memorization and train/inference consistency; not generalization or musical-quality evaluation',
            'seed':42,'frames':300,'audio_seconds':4,'song_stem':song['stem'],'song_start_frame':750,
            'torch':torch.__version__,'device':torch.cuda.get_device_name(0),'runs':[]}
    for kind in ('production_flat','corrected_flat','delayed_parallel'):
        result,generated=run(kind,codes,args.steps)
        report['runs'].append(result)
        (args.out/'probe_results.json').write_text(json.dumps(report,indent=2))
        if kind=='delayed_parallel':
            np.save(args.out/'parallel_generated_codes.npy',generated.numpy())
    np.save(args.out/'reference_codes.npy',codes.cpu().numpy())


if __name__=='__main__':
    main()
