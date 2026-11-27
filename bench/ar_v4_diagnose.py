"""V4 step 1 diagnosis: where a time-conditioned run gains or loses against its
control, and whether it uses the time signal. Evaluation only, no training.
Announce GPU runs before launching.

  .venv-ar/Scripts/python.exe -m bench.ar_v4_diagnose --control runs/ar_v4a_a/best.pt \
      --conditioned runs/ar_v4a_b/best.pt --out runs/harness/v4a_diagnosis

Parts:
  ce     validation CE split by true seconds-until-track-end and seconds-since-start,
         for the control and for the conditioned run under several conditioning
         inputs (true, remaining forced, shuffled between windows, tables zeroed,
         tables replaced by their mean row).
  quiet  quiet fraction of real validation audio (decoded from its codes, scored
         like the harness) mid-song, at track starts and at track ends, plus the
         level change across a clip for real endings and for harness sample sets.

Validation windows here are each song at 0/.1/.5/.9/1 of its range, so track
starts and ends are covered; the .1/.5/.9 subset reproduces the trainer's figure.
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
from src.ar.conditioning import (EDGES_SECONDS, LONG_BUCKET, UNKNOWN_REMAINING, batch_buckets,
                                 bucket, capped_groups)
from src.ar.data import CodeStore, atomic_json
from src.ar.pattern import delayed_pattern

FRACTIONS = (0.0, 0.1, 0.5, 0.9, 1.0)
STANDARD = (0.1, 0.5, 0.9)
BUCKET_NAMES = ['0-5 s', '5-15 s', '15-30 s', '30-60 s', '60+ s']
CAPPED = len(BUCKET_NAMES)  # extra "remaining" row: recordings cut at the encoder cap


def windows(store, frames):
    """Unique (group, start) windows; `standard` marks the trainer's .1/.5/.9 set."""
    result = {}
    for g in sorted(store.manifest['splits']['val']):
        last = max(0, store.groups[g]['frames']-frames)
        for fraction in FRACTIONS:
            key = (g, int(last*fraction))
            entry = result.setdefault(key, {'group': g, 'start': key[1], 'standard': False})
            entry['standard'] |= fraction in STANDARD
    return list(result.values())


@torch.inference_mode()
def frame_ce(model, codes, lengths, time_buckets):
    """Per-frame, per-codebook CE [B, T, K] and its validity mask [B, T]."""
    sequence, _ = delayed_pattern(codes, lengths, model.config.vocab_size)
    logits = model(sequence[:, :-1], time_buckets=time_buckets).float()
    targets = sequence[:, 1:]
    b, t, k = codes.shape
    ce = torch.nn.functional.cross_entropy(
        logits.reshape(-1, logits.size(-1)), targets.clamp(max=model.config.vocab_size-1).reshape(-1),
        reduction='none').reshape(b, t+k-1, k)
    grid = torch.stack([ce[:, i:i+t, i] for i in range(k)], -1)
    valid = torch.arange(t, device=codes.device)[None] < lengths[:, None]
    return grid, valid


def score(model, store, items, frames, device, batch_size, transform=None, permutation=None):
    """CE sums and counts [windows, remaining(6), elapsed(5), K] by true position."""
    capped = capped_groups(store)
    k, fps = model.config.n_codebooks, store.frame_rate
    sums = np.zeros((len(items), CAPPED+1, len(BUCKET_NAMES), k))
    counts = np.zeros_like(sums)
    steps = frames+k-1
    for begin in range(0, len(items), batch_size):
        chunk = items[begin:begin+batch_size]
        codes, lengths = store.batch(chunk, frames)
        codes, lengths = codes.to(device), lengths.to(device)
        buckets = None
        if model.config.time_conditioning:
            source = chunk if permutation is None else [items[permutation[begin+i]] for i in range(len(chunk))]
            buckets = batch_buckets(store, source, steps, device=device)
            if transform is not None:
                buckets = transform(*buckets)
        grid, valid = frame_ce(model, codes, lengths, buckets)
        for row, item in enumerate(chunk):
            n = int(lengths[row])
            track = store.groups[item['group']]['frames']
            frame = item['start']+torch.arange(n, dtype=torch.float64)
            elapsed = bucket(frame/fps).numpy()
            remaining = (np.full(n, CAPPED) if item['group'] in capped else bucket((track-frame)/fps).numpy())
            values = grid[row, :n].double().cpu().numpy()
            np.add.at(sums[begin+row], (remaining, elapsed), values)
            np.add.at(counts[begin+row], (remaining, elapsed), 1.0)
    return sums, counts


def mean_ce(sums, counts, axes):
    """Equal mean over codebooks of the per-codebook CE, kept along `axes`."""
    drop = tuple(a for a in range(sums.ndim-1) if a not in axes)
    s, c = sums.sum(drop), counts.sum(drop)
    with np.errstate(invalid='ignore', divide='ignore'):
        return (s/c).mean(-1), c[..., 0]


def table(sums, counts, standard):
    overall, _ = mean_ce(sums, counts, ())
    std, _ = mean_ce(sums[standard], counts[standard], ())
    by_remaining, n_remaining = mean_ce(sums, counts, (1,))
    by_elapsed, n_elapsed = mean_ce(sums, counts, (2,))
    per_cb = sums.sum((0, 1, 2))/counts.sum((0, 1, 2))
    return {'ce_all_windows': float(overall), 'ce_standard_windows': float(std),
            'per_codebook_ce': per_cb.tolist(),
            'by_remaining': {name: (None if not n else float(v)) for name, v, n in
                             zip(BUCKET_NAMES+['capped (end unknown)'], by_remaining, n_remaining)},
            'frames_by_remaining': dict(zip(BUCKET_NAMES+['capped (end unknown)'], n_remaining.astype(int).tolist())),
            'by_elapsed': {name: float(v) for name, v in zip(BUCKET_NAMES, by_elapsed)},
            'frames_by_elapsed': dict(zip(BUCKET_NAMES, n_elapsed.astype(int).tolist()))}


def run_ce(args, store, frames):
    items = windows(store, frames)
    standard = np.array([i['standard'] for i in items])
    result = {'windows': len(items), 'standard_windows': int(standard.sum())}
    control, _ = load_model(args.control, device=args.device, dataset_fingerprint=store.fingerprint)
    result['control'] = table(*score(control, store, items, frames, args.device, args.batch), standard)
    del control
    model, _ = load_model(args.conditioned, device=args.device, dataset_fingerprint=store.fingerprint)
    if not model.config.time_conditioning:
        raise SystemExit('--conditioned is not a time-conditioned checkpoint')
    permutation = np.random.default_rng(args.seed).permutation(len(items))
    variants = {
        'true': {},
        'remaining_60plus': {'transform': lambda e, r: (e, torch.full_like(r, LONG_BUCKET))},
        'remaining_0-5': {'transform': lambda e, r: (e, torch.zeros_like(r))},
        'remaining_unknown': {'transform': lambda e, r: (e, torch.full_like(r, UNKNOWN_REMAINING))},
        'generation_default': {'transform': lambda e, r: (torch.full_like(e, LONG_BUCKET), torch.full_like(r, LONG_BUCKET))},
        'shuffled_between_windows': {'permutation': permutation},
    }
    result['conditioned'] = {name: table(*score(model, store, items, frames, args.device, args.batch, **options), standard)
                             for name, options in variants.items()}
    tables = (model.elapsed_embedding.weight, model.remaining_embedding.weight)
    saved = [w.detach().clone() for w in tables]
    for name, replace in (('tables_mean_row', lambda w: w.mean(0, keepdim=True).expand_as(w)),
                          ('tables_zeroed', torch.zeros_like)):
        with torch.no_grad():
            for w, original in zip(tables, saved):
                w.copy_(replace(original))
        result['conditioned'][name] = table(*score(model, store, items, frames, args.device, args.batch), standard)
    with torch.no_grad():
        for w, original in zip(tables, saved):
            w.copy_(original)

    def geometry(w):
        unit = torch.nn.functional.normalize(w, dim=1)
        centred = w-w.mean(0, keepdim=True)
        return {'row_norms': w.norm(dim=1).tolist(), 'mean_row_norm': float(w.mean(0).norm()),
                'norms_after_removing_mean_row': centred.norm(dim=1).tolist(),
                'cosine_to_60plus_row': (unit@unit[LONG_BUCKET]).tolist()}
    token = [float(e.weight[:-1].norm(dim=1).mean()) for e in model.embeddings]
    result['embedding_geometry'] = {
        'elapsed': geometry(saved[0].cpu()), 'remaining': geometry(saved[1].cpu()),
        'token_row_norm_mean_per_codebook': token,
        'typical_token_input_norm': float(np.sqrt(np.square(token).sum())/math.sqrt(len(token)))}
    del model
    return result


def window_db(audio, sample_rate, seconds=0.25):
    width = round(seconds*sample_rate)
    n = audio.numel()//width
    rms = audio[:n*width].view(n, width).square().mean(1).sqrt()
    return 20*torch.log10(rms.clamp_min(1e-9))


def level_change(db, seconds=0.25, span=5.0):
    """Mean level of the last `span` seconds minus that of the first, in dB."""
    n = round(span/seconds)
    return float(db[-n:].mean()-db[:n].mean()) if db.numel() >= 2*n else None


def summarise(rows):
    if not rows:
        return None
    quiet = np.array([r['quiet_fraction'] for r in rows])
    change = np.array([r['level_change_db'] for r in rows if r['level_change_db'] is not None])
    return {'count': len(rows), 'mean_quiet': float(quiet.mean()), 'max_quiet': float(quiet.max()),
            'share_above_25pct': float((quiet > 0.25).mean()), 'share_any_quiet': float((quiet > 0).mean()),
            'mean_quiet_second_half': float(np.mean([r['quiet_fraction_second_half'] for r in rows])),
            'median_level_change_db': float(np.median(change)) if change.size else None,
            'share_dropping_10db': float((change < -10).mean()) if change.size else None}


def run_quiet(args, store, frames):
    from src.ar.codecs import make_codec
    import soundfile as sf
    codec = make_codec(store.manifest['codec'], device=args.device)
    fps, capped = store.frame_rate, capped_groups(store)
    margin = round(EDGES_SECONDS[-1]*fps)
    rows = {'mid_song_60s_from_both_edges': [], 'track_start': [], 'track_end': []}
    by_remaining = np.zeros((len(BUCKET_NAMES), 2))
    for g in sorted(store.manifest['splits']['val']):
        track = store.groups[g]['frames']
        if track < frames:
            continue
        picks = {'track_start': 0}
        if g not in capped:
            picks['track_end'] = track-frames
        middle = (track-frames)//2
        if middle >= margin and track-(middle+frames) >= margin and g not in capped:
            picks['mid_song_60s_from_both_edges'] = middle
        for name, start in picks.items():
            codes, _ = store.batch([{'group': g, 'start': start}], frames)
            audio = codec.decode(codes.to(args.device), samples=round(frames/fps*codec.sample_rate))
            db = window_db(audio.flatten(), codec.sample_rate)
            rows[name].append({'group': g, **quiet_summary(audio, codec.sample_rate), 'level_change_db': level_change(db)})
            if name == 'track_end':
                # Quiet 250 ms windows by seconds until the true track end.
                remaining = frames/fps-(torch.arange(db.numel())+0.5)*0.25
                ids = bucket(remaining.double()).numpy()
                np.add.at(by_remaining, (ids, 0), (db < -45.0).double().numpy())
                np.add.at(by_remaining, (ids, 1), 1.0)
    result = {'real_validation_audio': {name: summarise(r) for name, r in rows.items()},
              'real_quiet_share_by_seconds_until_end': {
                  name: float(q/n) for name, (q, n) in zip(BUCKET_NAMES, by_remaining) if n}}
    generated = {}
    for directory in args.harness or []:
        report = json.loads((Path(directory)/'report.json').read_text(encoding='utf-8'))
        sets = {}
        for sample in report['samples']:
            if not sample['file']:
                continue
            audio, rate = sf.read(Path(directory)/sample['file'], dtype='float32')
            audio = torch.from_numpy(audio)[round(sample['prompt_frames']/fps*rate):]
            sets.setdefault(sample['kind'], []).append(
                {**sample['quiet'], 'level_change_db': level_change(window_db(audio, rate))})
        generated[Path(directory).name] = {kind: summarise(r) for kind, r in sets.items()}
    result['harness_sets'] = generated
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--control', help='unconditioned checkpoint (needed for the ce part)')
    parser.add_argument('--conditioned', help='time-conditioned checkpoint (needed for the ce part)')
    parser.add_argument('--manifest', default='data/encodec_corpus_v2/manifest.json')
    parser.add_argument('--out', required=True)
    parser.add_argument('--parts', default='ce,quiet')
    parser.add_argument('--harness', nargs='*', help='harness output directories whose audio gets level statistics')
    parser.add_argument('--seconds', type=float, default=20)
    parser.add_argument('--batch', type=int, default=16)
    parser.add_argument('--seed', type=int, default=2026)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    parts = args.parts.split(',')
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    store = CodeStore(args.manifest)
    frames = math.ceil(args.seconds*store.frame_rate)
    report = {'dataset_fingerprint': store.fingerprint, 'seconds': args.seconds, 'split': 'val',
              'control': args.control, 'conditioned': args.conditioned}
    for part, function in (('ce', run_ce), ('quiet', run_quiet)):
        if part in parts:
            started = time.time()
            report[part] = function(args, store, frames)
            report[part]['seconds_taken'] = round(time.time()-started, 1)
            atomic_json(out/'report.json', report)
            print(f'{part} done in {time.time()-started:.0f}s', flush=True)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
