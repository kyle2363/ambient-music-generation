"""Batch listening set for the EnCodec AR run: favourite songs, unseen validation
songs, random training songs and unconditional clips, plus a static gallery.

Foreground, bounded GPU work (sampling only, no training). Usage:
  .venv-ar/Scripts/python.exe -m bench.ar_encodec_listen --checkpoint runs/ar_encodec/best.pt
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random
import shutil
import time

import numpy as np
import soundfile as sf
import torch

from src.ar.audio import code_summary
from src.ar.checkpoint import load_model
from src.ar.codecs import make_codec
from src.ar.data import CodeStore
from src.ar.sampling import sample_codes

FAVOURITES = {  # cache stem of the original (non-slowed) upload -> display name
    '72473fceea693b4d': 'antent – hope to see you again',
    '0b045af8008adc33': 'øneheart x reidenshi – snowfall',
    '3d5190d266b60da1': 'flawed mangoes – killswitch lullaby',
}
MAIN = {'temperature': 1.0, 'top_k': 250}
ALT = {'temperature': 0.9, 'top_k': 100}


def song_names(cache_dir):
    names = {}
    for path in Path(cache_dir, 'songs').glob('*.json'):
        source = json.loads(path.read_text(encoding='utf-8'))['provenance']['path']
        names[path.stem] = Path(source.replace('\\', '/')).stem.split(' (')[0].strip()
    return names


def loudness_envelope(x, rate):
    hop = rate // 4
    return [round(20*math.log10(float(np.sqrt(np.mean(x[i:i+hop]**2))) + 1e-9), 1)
            for i in range(0, len(x) - hop + 1, hop)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', default='runs/ar_encodec/best.pt')
    parser.add_argument('--manifest', help='Override the location of the training corpus manifest')
    parser.add_argument('--out', default='runs/ar_encodec/listening_final')
    parser.add_argument('--seconds', type=float, default=20)
    parser.add_argument('--prompt-seconds', type=float, default=5)
    parser.add_argument('--val-songs', type=int, default=16)
    parser.add_argument('--train-songs', type=int, default=8)
    parser.add_argument('--unconditional', type=int, default=8)
    parser.add_argument('--batch', type=int, default=12)
    parser.add_argument('--seed', type=int, default=2026)
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()

    t0 = time.time()
    model, metadata = load_model(args.checkpoint, device=args.device)
    manifest = Path(args.manifest or metadata['train_config']['manifest'])
    store = CodeStore(manifest)
    if store.fingerprint != metadata['dataset_fingerprint']:
        raise ValueError('Listening corpus differs from the checkpoint training corpus')
    names = song_names(manifest.parent)
    codec = make_codec(store.manifest['codec'], device=args.device)
    rate, fps = codec.sample_rate, store.frame_rate
    frames, prompt_frames = math.ceil(args.seconds*fps), round(args.prompt_seconds*fps)
    samples = round(args.seconds*rate)
    out = Path(args.out)
    if out.exists():
        shutil.rmtree(out)
    (out/'audio').mkdir(parents=True)
    rng = random.Random(args.seed)
    splits = store.manifest['splits']
    split_of = {g: s for s, ids in splits.items() for g in ids}
    by_stem = {stem: gid for gid, g in store.groups.items() for stem in g['stems']}

    def title(gid):
        return names.get(store.groups[gid]['stems'][0], gid[:12])

    def start_at(gid, fraction):
        return int(max(0, store.groups[gid]['frames'] - frames)*fraction)

    # Each job: one prompt window; `takes` lists (setting_name, setting) to sample.
    jobs = []
    for stem, name in FAVOURITES.items():
        if stem not in by_stem or store.groups[by_stem[stem]]['frames'] < frames:
            continue
        gid = by_stem[stem]
        for fraction in (.1, .35, .6, .85):
            jobs.append({'section': 'favourites', 'group': gid, 'song': name, 'split': split_of[gid],
                         'start': start_at(gid, fraction),
                         'takes': [('A', MAIN), ('B', MAIN), ('C', ALT)]})
    long_enough = lambda ids: [g for g in ids if store.groups[g]['frames'] >= frames]
    for section, split, count in (('unseen', 'val', args.val_songs), ('train', 'train', args.train_songs)):
        pool = long_enough(sorted(splits[split]))
        if section == 'train':
            pool = [g for g in pool if not set(store.groups[g]['stems']) & set(FAVOURITES)]
        for gid in rng.sample(pool, min(count, len(pool))):
            jobs.append({'section': section, 'group': gid, 'song': title(gid), 'split': split,
                         'start': start_at(gid, rng.uniform(.1, .9)), 'takes': [('A', MAIN)]})

    entries, prompted = [], []
    for j, job in enumerate(jobs):
        ref, n = store.batch([{'group': job['group'], 'start': job['start']}], frames)
        job['ref'] = ref[0, :int(n[0])]
        job['id'] = f'{job["section"][:3]}{j:02d}'
        for take, setting in job['takes']:
            prompted.append((job, take, setting))

    def save(name, wav):
        x = wav.numpy()
        sf.write(out/'audio'/name, x, rate, subtype='PCM_16')
        return {'file': f'audio/{name}', 'rms': float(np.sqrt(np.mean(x**2))),
                'peak': float(np.abs(x).max()), 'envelope': loudness_envelope(x, rate)}

    for job in jobs:  # real continuation, decoded through the same codec
        if job['ref'].size(0) >= frames:
            job['reference'] = save(f'{job["id"]}_real.wav', codec.decode(job['ref'][None].to(args.device), samples=samples))

    # Group identical settings into batches; rows of one batch draw independent samples.
    batches = {}
    for item in prompted:
        batches.setdefault(json.dumps(item[2], sort_keys=True), []).append(item)
    seed = args.seed
    for key, items in batches.items():
        setting = json.loads(key)
        for i in range(0, len(items), args.batch):
            chunk = items[i:i+args.batch]
            prompt = torch.stack([job['ref'][:prompt_frames] for job, _, _ in chunk]).to(args.device)
            seed += 1
            codes = sample_codes(model, frames, prompt=prompt, seed=seed, **setting)
            for row, (job, take, _) in enumerate(chunk):
                c = codes[row:row+1]
                audio = save(f'{job["id"]}_{take}.wav', codec.decode(c, samples=samples))
                entries.append({'id': f'{job["id"]}_{take}', 'group_key': job['id'], 'section': job['section'],
                                'song': job['song'], 'split': job['split'], 'take': take,
                                'start_seconds': round(job['start']/fps, 1), 'seed': seed, 'batch_row': row,
                                **setting, **audio, 'reference': job.get('reference'),
                                'codes': [{k: round(v, 3) for k, v in s.items()}
                                          for s in code_summary(c[:, prompt_frames:])]})
            print(f'{len(entries)}/{len(prompted)+args.unconditional} clips  {time.time()-t0:.0f}s', flush=True)

    if args.unconditional:
        seed += 1
        empty = torch.empty((args.unconditional, 0, store.n_codebooks), dtype=torch.long, device=args.device)
        codes = sample_codes(model, frames, prompt=empty, seed=seed, **MAIN)
        for row in range(args.unconditional):
            audio = save(f'unc{row:02d}.wav', codec.decode(codes[row:row+1], samples=samples))
            entries.append({'id': f'unc{row:02d}', 'group_key': f'unc{row:02d}', 'section': 'unconditional',
                            'song': f'From nothing #{row+1}', 'split': None, 'take': 'A', 'start_seconds': None,
                            'seed': seed, 'batch_row': row, **MAIN, **audio, 'reference': None,
                            'codes': [{k: round(v, 3) for k, v in s.items()} for s in code_summary(codes[row:row+1])]})

    info = {'checkpoint': args.checkpoint, 'seconds': args.seconds,
            'prompt_seconds': args.prompt_seconds, 'sample_rate': rate,
            'created': time.strftime('%Y-%m-%d %H:%M'), 'settings': {'main': MAIN, 'alt': ALT},
            'elapsed_seconds': round(time.time()-t0)}
    (out/'clips.json').write_text(json.dumps({'info': info, 'clips': entries}, ensure_ascii=False), encoding='utf-8')
    shutil.copy(Path(__file__).with_name('ar_encodec_gallery.html'), out/'index.html')
    print(f'DONE {len(entries)} clips in {time.time()-t0:.0f}s -> {out}')


if __name__ == '__main__':
    main()
