"""Bounded inference-only coarse/detail and sampling diagnosis; never trains."""
import argparse
import json
import os
from pathlib import Path
import threading
import time

import torch

from src.ar.audio import Codec, audio_summary, write_wav
from src.ar.data import CodeStore, atomic_json, file_hash, fingerprint
from src.ar.pattern import delayed_pattern, masked_metrics, revert_pattern
from src.ar.sampling import choose, sample_codes
from src.ar_guided.guide import normalize
from src.ar_guided.model import BoundGuide
from src.ar_guided8.train import load


@torch.inference_mode()
def forced_books(model, reference, books=(0,1), *, prompt_frames=150, temperature=1.15, seed=42, use_cache=True):
    """Oracle condition: force true coarse coordinates, predict detail causally."""
    cfg=model.config
    if reference.ndim!=3 or reference.dtype!=torch.long or reference.size(-1)!=cfg.n_codebooks or bool(((reference<0)|(reference>=cfg.vocab_size)).any()):
        raise ValueError('Invalid reference codes')
    if not 0<=prompt_frames<=reference.size(1) or any(k<0 or k>=cfg.n_codebooks for k in books):
        raise ValueError('Invalid forced coordinates')
    device=next(model.parameters()).device
    reference=reference.to(device)
    batch,frames,k=reference.shape
    if frames+k-1>cfg.max_seq_len:raise ValueError('Diagnostic exceeds context')
    sequence=torch.full((batch,frames+k,k),cfg.vocab_size,dtype=torch.long,device=device)
    rng=torch.Generator(device=device).manual_seed(seed)
    cache=None
    was_training=model.training;model.eval()
    try:
        for s in range(1,frames+k):
            if use_cache:logits,cache=model(sequence[:,s-1:s],cache,use_cache=True)
            else:logits=model(sequence[:,:s])
            for head in range(k):
                t=s-1-head
                if 0<=t<frames:
                    sequence[:,s,head]=reference[:,t,head] if t<prompt_frames or head in books else choose(logits[:,-1,head],temperature,250,1.,rng)
        result=revert_pattern(sequence,frames)
        assert torch.equal(result[:,:prompt_frames],reference[:,:prompt_frames])
        for head in books:assert torch.equal(result[:,:,head],reference[:,:,head])
        return result
    finally:model.train(was_training)


def read_guide(bank_dir, row, payload):
    bank=json.loads((bank_dir/'bank.json').read_text())
    assert fingerprint({k:v for k,v in bank.items() if k!='fingerprint'})==bank['fingerprint']==payload['bank_fingerprint']
    plan=bank['plan']
    assert fingerprint({k:v for k,v in plan.items() if k!='fingerprint'})==plan['fingerprint']
    assert row in plan['rows'] and row['split']=='val'
    key=fingerprint(row);path=bank_dir/'items'/f'{key}.pt'
    assert file_hash(path)==bank['item_hashes'][key]
    item=torch.load(path,weights_only=True)
    assert item['descriptor']==row and item['plan']==plan['fingerprint']
    assert item['raw'].shape==(32,13) and torch.isfinite(item['raw']).all()
    return normalize(item['raw'],bank['stats'])[None]


@torch.inference_mode()
def run(out_dir, gpu_seconds=180):
    torch.set_num_threads(2)
    out=Path(out_dir)
    if out.exists():raise ValueError('Choose a fresh diagnostic output directory')
    checkpoint='runs/ar_guided8/last.pt'
    model,payload=load(checkpoint)
    store=CodeStore(payload['train_config']['manifest'])
    assert store.fingerprint==payload['dataset_fingerprint'] and store.manifest['codec']==payload['codec']
    bank=Path('data/ar_guide_bank_phase1_b_final')
    frozen=json.loads((bank/'listening.json').read_text())
    assert fingerprint({k:v for k,v in frozen.items() if k!='fingerprint'})==frozen['fingerprint']
    selections=[]
    for clip in (0,4):
        row=frozen['rows'][clip]
        assert row['group'] in store.manifest['splits']['val']
        guide=read_guide(bank,row,payload)
        codes,lengths=store.batch([row],600);assert int(lengths[0])==600
        selections.append((clip,row,codes,guide))
    out.mkdir(parents=True)
    watch=threading.Timer(gpu_seconds,lambda:os._exit(124));watch.daemon=True;watch.start()
    started=time.monotonic()
    try:
        model=model.cuda().eval();codec=Codec(payload['codec'],device='cuda')
        report={'checkpoint_sha256':file_hash(checkpoint),'training_performed':False,'clips':[],
                'warning':'Real coarse / predicted details and teacher-forced outputs are oracle diagnostics, not generated music successes.'}
        for clip,row,reference,guide in selections:
            reference=reference.cuda();guide=guide.cuda();bound=BoundGuide(model,guide)
            seq,mask=delayed_pattern(reference)
            raw=torch.arange(seq.size(1),device='cuda')[:,None]-1-torch.arange(8,device='cuda')
            mask &= (raw>=150)[None]
            logits=model(seq[:,:-1],guide=guide)
            _,ce,_,_=masked_metrics(logits,seq[:,1:],mask[:,1:])
            teacher=reference.clone()
            for k in range(8):
                teacher[:,150:,k]=logits[:,torch.arange(150,600,device='cuda')+k,k].argmax(-1)
            generated={}
            for name,temp in [('sampled',1.15),('cooler',.7),('greedy',0.)]:
                generated[name]=sample_codes(bound,600,prompt=reference[:,:150],temperature=temp,top_k=250,top_p=1.,seed=42)
            oracle=forced_books(bound,reference)
            versions={'reference8':(reference,8),'reference2':(reference,2),
                      'sampled8':(generated['sampled'],8),'sampled2':(generated['sampled'],2),
                      'cooler8':(generated['cooler'],8),'greedy8':(generated['greedy'],8),
                      'greedy2':(generated['greedy'],2),'real_coarse_predicted_details':(oracle,8),
                      'teacher_forced':(teacher,8)}
            metrics={}
            for name,(codes,books) in versions.items():
                assert codes.shape==(1,600,8) and int(codes.min())>=0 and int(codes.max())<1024
                assert torch.equal(codes[:,:150],reference[:,:150])
                audio=codec.decode(codes,samples=192000,n_codebooks=books)
                assert audio.shape==(192000,) and torch.isfinite(audio).all()
                write_wav(out/f'clip_{clip}_{name}_full.wav',audio)
                write_wav(out/f'clip_{clip}_{name}_tail.wav',audio[48000:])
                metrics[name]=audio_summary(audio[48000:])
            report['clips'].append({'clip':clip,'descriptor':row,'per_book_teacher_forced_ce':ce.tolist(),
                'teacher_forced_perplexity':ce.exp().tolist(),'metrics':metrics})
            print(f'Diagnosed frozen clip {clip}',flush=True)
        report['gpu_seconds']=time.monotonic()-started
        atomic_json(out/'report.json',report)
        labels=[('reference8','Real reference · 8 books'),('sampled8','Original sampling · 8 books'),
                ('cooler8','Lower temperature 0.7 · 8 books'),('greedy8','Greedy · 8 books'),
                ('reference2','Real reference · first 2 books'),('sampled2','Sampled coarse books only'),
                ('greedy2','Greedy coarse books only'),('real_coarse_predicted_details','ORACLE: real coarse + predicted details'),
                ('teacher_forced','ORACLE: predictions given real delayed history')]
        html='''<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Eight-book diagnosis</title><style>body{font:16px/1.5 system-ui;background:#131621;color:#eef0fa;margin:32px auto;padding:0 24px;max-width:1000px}h1{margin-bottom:0}p{color:#bac3d5}section{border:1px solid #3b4359;border-radius:16px;padding:22px;margin:24px 0;background:#1d2232}button{background:#303950;color:white;border:1px solid #586078;padding:12px;border-radius:8px;cursor:pointer;margin:5px}button:hover{background:#514479}audio{width:100%;margin-top:18px}.label{color:#ceb9ff;min-height:24px}small{color:#f1c483}</style></head><body><h1>Eight-book diagnosis</h1><p>One existing checkpoint. No training. All players use the six-second continuation at original gain.</p><p>First compare reference → original sampling → lower temperature → greedy. Then compare the two-book coarse versions. Oracle clips use real audio information and cannot count as successful generation.</p>'''
        for clip in (0,4):
            html+=f'<section><h2>Frozen passage {clip+1}</h2><div>'
            for name,label in labels:
                html+=f'<button onclick="play({clip},\'{name}\',this.textContent)">{label}</button>'
            html+=f'</div><div class="label" id="label{clip}">Choose a version</div><audio controls id="audio{clip}"></audio></section>'
        html+='''<p><small>Oracle real-coarse test: true first two books are supplied at every delayed coordinate while the model generates the other six. Teacher-forced test: predictions see true delayed history rather than their own previous mistakes. These help diagnose failure; neither is a normal continuation.</small></p><script>function play(clip,name,label){document.querySelectorAll('audio').forEach(a=>a.pause());let a=document.getElementById('audio'+clip);a.src='clip_'+clip+'_'+name+'_tail.wav';document.getElementById('label'+clip).textContent=label;a.play().catch(()=>{});}</script></body></html>'''
        (out/'index.html').write_text(html,encoding='utf-8')
        print(json.dumps(report),flush=True)
    finally:watch.cancel()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out-dir',default='runs/ar_guided8_diagnostic')
    args=parser.parse_args();run(args.out_dir)
