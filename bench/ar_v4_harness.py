"""V4 step 0 evaluation harness: a fixed-seed sample set scored for fades and
memorisation. Sampling only, no training. Announce GPU runs before launching.

  .venv-ar/Scripts/python.exe -m bench.ar_v4_harness --checkpoint runs/ar_encodec_v3/best.pt \
      --out runs/harness/v3_best_t1 [--temperature 1,0.9,0.9,0.9]

Reports, per sample and in aggregate: quiet fraction (overall and second half),
the share of samples above 25% quiet, and the longest generated codebook-0 run
covered by exact `--match-frames`-long windows of the training split.

Not yet included: CLAP Frechet distance and nearest-training-track similarity
(they need V4 step 2's embeddings). Beat similarity is dropped on purpose.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

from src.ar.audio import quiet_summary
from src.ar.checkpoint import load_model
from src.ar.codecs import make_codec, same_codec_except_length_cap, write_wav
from src.ar.data import CodeStore, atomic_json, file_hash
from src.ar.sampling import sample_codes, temperatures
from src.ar.train import sample_prompt_descriptors

HASH_BASE = np.uint64(0x9E3779B97F4A7C15)
QUIET_LIMIT = 0.25


def window_hashes(codes, length):
    """Polynomial hash (mod 2**64) of every `length`-long window of a 1-D int array."""
    codes = np.asarray(codes, dtype=np.uint64)
    n = codes.size-length+1
    if n <= 0:
        return np.empty(0, dtype=np.uint64)
    h = np.zeros(n, dtype=np.uint64)
    with np.errstate(over='ignore'):
        for j in range(length):
            h = h*HASH_BASE + codes[j:j+n] + np.uint64(1)
    return h


def training_index(store, length):
    """Sorted unique hashes of every codebook-0 window lying inside one training group."""
    parts = []
    for gid in store.manifest['splits']['train']:
        group = store.groups[gid]
        for member in [group, *group.get('variants', [])]:
            codes = np.asarray(store.array[member['offset']:member['offset']+member['frames'], 0])
            parts.append(np.unique(window_hashes(codes, length)))
    return np.unique(np.concatenate(parts)) if parts else np.empty(0, dtype=np.uint64)


def distinct_counts(codes, length):
    codes = np.asarray(codes)
    return np.array([np.unique(codes[i:i+length]).size for i in range(codes.size-length+1)], dtype=np.int64)


def longest_shared_run(codes, index, length, min_distinct=1):
    """Longest run of frames covered by consecutive windows found in `index`
    (0 when no window matches). Windows with fewer than `min_distinct` distinct
    codes (silence, a held code) never count. Consecutive matches may come from
    different training locations, so this is an upper bound on one contiguous copy."""
    h = window_hashes(codes, length)
    if h.size == 0 or index.size == 0:
        return 0, 0
    pos = np.searchsorted(index, h).clip(max=index.size-1)
    hit = (index[pos] == h) & (distinct_counts(codes, length) >= min_distinct)
    best = run = 0
    for flag in hit:
        run = run+1 if flag else 0
        best = max(best, run)
    return (best+length-1 if best else 0), int(hit.sum())


def aggregate(rows, key):
    values = [r['quiet'][key] for r in rows]
    if not values:
        return None
    return {'mean': float(np.mean(values)), 'max': float(np.max(values)),
            'share_above_25pct': float(np.mean([v > QUIET_LIMIT for v in values]))}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--manifest', default='data/encodec_corpus_v2/manifest.json')
    parser.add_argument('--out', required=True)
    parser.add_argument('--unconditional', type=int, default=48)
    parser.add_argument('--continuations', type=int, default=24)
    parser.add_argument('--seconds', type=float, default=20)
    parser.add_argument('--prompt-seconds', type=float, default=5)
    parser.add_argument('--batch', type=int, default=12)
    parser.add_argument('--temperature', default='1.0', help='scalar or one comma-separated value per codebook')
    parser.add_argument('--top-k', type=int, default=250)
    parser.add_argument('--top-p', type=float, default=1.0)
    parser.add_argument('--seed', type=int, default=2026)
    parser.add_argument('--match-frames', type=int, default=100, help='memorisation window (100 = 2 s at 50 Hz)')
    parser.add_argument('--min-distinct', type=int, default=16,
                        help='ignore windows with fewer distinct codebook-0 codes (silence, held codes)')
    parser.add_argument('--end-ramp', action='store_true',
                        help='time-conditioned models: ramp "remaining" to zero at the clip end (unconditional samples)')
    parser.add_argument('--no-memorisation', action='store_true')
    parser.add_argument('--no-audio', action='store_true', help='score only, do not write WAV files')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()

    t0 = time.time()
    store = CodeStore(args.manifest)
    # Sampling only: the checkpoint may come from an earlier corpus fingerprint.
    model, payload = load_model(args.checkpoint, device=args.device)
    if args.end_ramp and not model.config.time_conditioning:
        raise SystemExit('--end-ramp needs a time-conditioned checkpoint')
    if not same_codec_except_length_cap(payload['codec'], store.manifest['codec']):
        raise ValueError('Checkpoint codec metadata differs from the manifest codec')
    k = model.config.n_codebooks
    temp = [float(x) for x in args.temperature.split(',')]
    temp = temperatures(temp[0] if len(temp) == 1 else temp, k)
    fps = store.frame_rate
    frames, prompt_frames = math.ceil(args.seconds*fps), round(args.prompt_seconds*fps)
    codec = make_codec(store.manifest['codec'], device=args.device)
    samples = round(args.seconds*codec.sample_rate)
    out = Path(args.out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f'{out} is not empty; choose a new --out')
    (out/'audio').mkdir(parents=True, exist_ok=True)
    setting = {'temperature': temp, 'top_k': args.top_k, 'top_p': args.top_p}

    rows, generated = [], []
    jobs = [('unconditional', None)]*args.unconditional
    if args.continuations:
        descriptors = sample_prompt_descriptors(store, frames, args.continuations)
        jobs += [('continuation', d) for d in descriptors]
    sample_seconds = 0.0
    # Batch within each kind so every row of a batch has the same prompt length.
    batches = [(start, jobs[start:min(start+args.batch, end)])
               for begin, end in ((0, args.unconditional), (args.unconditional, len(jobs)))
               for start in range(begin, end, args.batch)]
    for start, chunk in batches:
        kind = chunk[0][0]
        seed = args.seed+start
        if kind == 'unconditional':
            prompt = torch.empty((len(chunk), 0, k), dtype=torch.long, device=args.device)
            used = 0
        else:
            ref, lengths = store.batch([d for _, d in chunk], frames)
            used = min(prompt_frames, int(lengths.min()))
            prompt = ref[:, :used].to(args.device)
        t = time.time()
        buckets = None
        if args.end_ramp and kind == 'unconditional':
            from src.ar.conditioning import generation_buckets
            buckets = generation_buckets(len(chunk), frames+k-1, fps, end_seconds=args.seconds, device=args.device)
        codes = sample_codes(model, frames, prompt=prompt, seed=seed, time_buckets=buckets, **setting)
        sample_seconds += time.time()-t
        for row, (_, descriptor) in enumerate(chunk):
            index = start+row
            audio = codec.decode(codes[row:row+1], samples=samples)
            name = f'{kind[:3]}{index:03d}.wav'
            if not args.no_audio:
                write_wav(out/'audio'/name, audio, codec.sample_rate)
            generated_from = round(used/fps*codec.sample_rate)
            rows.append({'file': None if args.no_audio else f'audio/{name}', 'kind': kind, 'seed': seed,
                         'batch_row': row, 'prompt': descriptor, 'prompt_frames': used,
                         'quiet': quiet_summary(audio[generated_from:], codec.sample_rate)})
            generated.append(codes[row, used:, 0].cpu().numpy())
        print(f'{len(rows)}/{len(jobs)} samples  {time.time()-t0:.0f}s', flush=True)

    memorisation = None
    if not args.no_memorisation:
        t = time.time()
        index = training_index(store, args.match_frames)
        for row, codes0 in zip(rows, generated):
            run, hits = longest_shared_run(codes0, index, args.match_frames, args.min_distinct)
            row['memorisation'] = {'longest_run_frames': run, 'matching_windows': hits,
                                   'flagged': run >= args.match_frames}
        memorisation = {'match_frames': args.match_frames, 'min_distinct': args.min_distinct, 'index_windows': int(index.size),
                        'flagged_samples': sum(r['memorisation']['flagged'] for r in rows),
                        'max_run_frames': max(r['memorisation']['longest_run_frames'] for r in rows),
                        'seconds': round(time.time()-t, 1)}

    summary = {kind: {'count': len(subset), 'quiet': aggregate(subset, 'quiet_fraction'),
                      'quiet_second_half': aggregate(subset, 'quiet_fraction_second_half')}
               for kind in ('unconditional', 'continuation')
               if (subset := [r for r in rows if r['kind'] == kind])}
    report = {'checkpoint': args.checkpoint, 'checkpoint_sha256': file_hash(args.checkpoint),
              'checkpoint_step': payload['step'], 'checkpoint_dataset_fingerprint': payload['dataset_fingerprint'],
              'dataset_fingerprint': store.fingerprint, 'seconds': args.seconds,
              'prompt_seconds': args.prompt_seconds, 'end_ramp': args.end_ramp,
              'time_conditioning': model.config.time_conditioning, 'batch': args.batch, 'seed': args.seed, **setting,
              'quiet_threshold': {'db': -45.0, 'window_seconds': 0.25},
              'summary': summary, 'memorisation': memorisation,
              'timing': {'sampling_seconds': round(sample_seconds, 1), 'total_seconds': round(time.time()-t0, 1)},
              'not_measured': ['CLAP Frechet distance', 'nearest training track by embedding'],
              'samples': rows}
    atomic_json(out/'report.json', report)
    print(json.dumps({'summary': summary, 'memorisation': memorisation, 'timing': report['timing']}, indent=2))


if __name__ == '__main__':
    main()
