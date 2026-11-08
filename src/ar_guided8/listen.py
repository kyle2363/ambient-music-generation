"""One DAC8 model, frozen passages, correct/shuffled/absent guide controls."""
import argparse
import csv
import json
from pathlib import Path
import random

import torch

from src.ar.audio import Codec, write_wav
from src.ar.data import CodeStore, atomic_json, file_hash, fingerprint
from src.ar.sampling import sample_codes
from src.ar_guided.guide import control, extract
from src.ar_guided.listen import SAMPLING, diagnostics
from src.ar_guided.model import BoundGuide
from .train import Bank, load


@torch.inference_mode()
def export(checkpoint, bank_dir, out_dir, *, device='cuda', blind_seed=8061126):
    torch.set_num_threads(2)
    out = Path(out_dir)
    if out.exists():
        raise ValueError('Choose a fresh export directory')
    payload = torch.load(checkpoint, map_location='cpu', weights_only=True)
    store = CodeStore(payload['train_config']['manifest'])
    bank = Bank(bank_dir, store)
    model, payload = load(checkpoint, device=device, bank=bank, store=store)
    panel = json.loads((Path(bank_dir)/'listening.json').read_text())
    if panel['plan'] != bank.metadata['plan'].get('frozen_plan', bank.metadata['plan']['fingerprint']) or fingerprint({k:v for k,v in panel.items() if k!='fingerprint'}) != panel['fingerprint']:
        raise ValueError('Frozen listening panel differs')
    rows = panel['rows']
    if len(rows) != 7 or any(r['split']!='val' or r['group'] not in store.manifest['splits']['val'] or fingerprint(r) not in bank.guides for r in rows):
        raise ValueError('Expected seven prepared validation passages')
    codec = Codec(payload['codec'], device=device)
    generated, measures = {}, []
    for clip, row in enumerate(rows):
        reference, lengths = store.batch([row], 600)
        if int(lengths[0]) != 600:
            raise ValueError('Truncated reference')
        reference = reference.to(device)
        audio = codec.decode(reference, samples=192000)
        raw = extract(audio)
        write_wav(out/'references'/f'clip_{clip}_dac8.wav', audio)
        guide = bank.batch([row], device)
        for seed in (42, 137):
            for condition in ('correct', 'shuffled', 'none'):
                predictor = BoundGuide(model, control(guide, condition, seed=seed))
                codes = sample_codes(predictor, 600, prompt=reference[:, :150], seed=seed, **SAMPLING)
                if not torch.equal(codes[:, :150], reference[:, :150]) or bool(((codes<0)|(codes>=1024)).any()):
                    raise ValueError('Invalid generation or changed prompt coordinate')
                waveform = codec.decode(codes, samples=192000)
                generated[clip, seed, condition] = waveform
                write_wav(out/'conditions'/f'clip_{clip}_seed_{seed}_{condition}_full.wav', waveform)
                write_wav(out/'conditions'/f'clip_{clip}_seed_{seed}_{condition}_tail.wav', waveform[48000:])
                measures.append({'clip':clip, 'seed':seed, 'condition':condition, **diagnostics(waveform,raw)})
        print(f'Exported passage {clip+1}/7', flush=True)
    first = ['correct']*7 + ['none']*7
    random.Random(blind_seed).shuffle(first)
    fields = ['pair','clip','seed','preferred_A_B_tie','A_musical_0_4','B_musical_0_4','boundary_event_A_B_both_neither','A_harshness_0_4','B_harshness_0_4','notes']
    entries, scores = [], []
    for clip in range(7):
        for seed in (42,137):
            i = len(scores)
            pair = f'{i+1:02d}'
            conditions = [first[i], 'none' if first[i]=='correct' else 'correct']
            pieces = []
            for letter, condition in zip(('A','B'),conditions):
                waveform = generated[clip,seed,condition]
                write_wav(out/'blind'/f'{pair}_{letter}_full.wav',waveform)
                write_wav(out/'blind'/f'{pair}_{letter}_tail.wav',waveform[48000:])
                pieces.extend((waveform[48000:],torch.zeros(12000)))
                entries.append({'pair':pair,'clip':clip,'seed':seed,'letter':letter,'condition':condition})
            write_wav(out/'blind'/f'{pair}_pair.wav',torch.cat(pieces))
            scores.append({'pair':pair,'clip':clip,'seed':seed})
    with (out/'blind'/'scores.csv').open('w',newline='',encoding='utf-8') as handle:
        writer=csv.DictWriter(handle,fieldnames=fields);writer.writeheader();writer.writerows(scores)
    atomic_json(out/'answer_key.json',{'entries':entries,'blind_seed':blind_seed,'comparison':'one eight-book model: correct vs absent continuation guide'})
    atomic_json(out/'diagnostics.json',{'checkpoint':str(checkpoint),'checkpoint_sha256':file_hash(checkpoint),
        'bank':bank.metadata['fingerprint'],'panel':panel['fingerprint'],'descriptors':rows,
        'sampling':SAMPLING,'seeds':[42,137],'n_codebooks':8,'metrics':measures,
        'test_accessed':False,'listening_decision':'pending user','trained_models':1})
    return {'out':str(out),'pairs':14,'trained_models':1}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',default='runs/ar_guided8/last.pt')
    p.add_argument('--bank',default='data/ar_guide_bank_phase1_b_final')
    p.add_argument('--out-dir',default='runs/ar_guided8/listening_5000')
    p.add_argument('--device',default='cuda')
    a=p.parse_args()
    print(export(a.checkpoint,a.bank,a.out_dir,device=a.device))


if __name__=='__main__':
    main()
