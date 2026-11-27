"""Memorisation search: are generated samples copies of training audio?

Every generated sample is cut into windows (default 10 s, every 2.5 s). Each
window is matched against every training window (every 1 s) by a time-pooled
feature (per-channel mean and standard deviation of the scaled latents); the
best few training songs are then compared frame by frame, sliding up to one
index hop either way, as relative error |gen - train|^2 / |train|^2. A copy
scores near 0 (the one-clip memorisation check reached 0.001); unrelated audio
scores near 1 or above.

Two references come with every report:
- self-check: random training windows, off the index grid, must find
  themselves (error below 0.01), or the search is broken;
- baseline: held-out validation windows searched the same way show how close
  real music that was never trained on comes to the training set (median about
  1.6 on data/sao_latents_v1). Generated windows far below it are suspicious;
  values near it are not. Windows below --flag (default 0.25) are listed. A low
  baseline value means a near-duplicate recording across splits (a known corpus
  limitation); those are printed too.

Measured 2026-11-19 on runs/ld_v1_base step 30,000 (15 samples, 12 min):
self-check 16/16, baseline median 1.57, generated windows 1.53-1.75, none flagged.

Generated latents are read from <name>.npy next to each .wav (written by
src.ld.generate). Older sample folders without them are re-encoded from the
wav with the frozen VAE, undoing the peak normalisation recorded in index.json;
that path needs the VAE weights (a GPU makes it quick). Files ending in _real
are skipped, and for prompt_* files the real prompt prefix is left out.

    .venv-ar/Scripts/python.exe -m src.ld.memorisation --samples runs/ld_v1_base/samples_030000 runs/ld_v1_base/long_030000 --device cuda

The training-window index is built once per corpus and settings (about a
minute of reading data/sao_latents_v1) and cached under --index-cache.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

from .data import LatentStore

FORMAT = 1


def pooled(x, frames, starts):
    """x: float [n, dim] -> float32 [len(starts), 2*dim]: mean and std per channel of x[s:s+frames]."""
    x = np.asarray(x, np.float64)
    starts = np.asarray(starts, np.int64)
    c1 = np.concatenate((np.zeros((1, x.shape[1])), np.cumsum(x, 0)))
    c2 = np.concatenate((np.zeros((1, x.shape[1])), np.cumsum(x*x, 0)))
    mean = (c1[starts+frames]-c1[starts])/frames
    var = np.maximum((c2[starts+frames]-c2[starts])/frames - mean*mean, 0.)
    return np.concatenate((mean, np.sqrt(var)), 1).astype(np.float32)


def scaled_song(store, group):
    song = store.songs[group]
    return store.window(group, 0, song['frames'])


class TrainIndex:
    """Pooled features of every training window of `frames` latents, every `hop` latents."""

    def __init__(self, store, frames, hop, cache_dir=None, log=print):
        self.store, self.frames, self.hop = store, frames, hop
        name = f'index_{store.fingerprint[:16]}_{frames}_{hop}.npz'
        path = Path(cache_dir)/name if cache_dir else None
        if path and path.is_file():
            data = np.load(path, allow_pickle=False)
            if (str(data['fingerprint']) != store.fingerprint or int(data['format']) != FORMAT
                    or int(data['frames']) != frames or int(data['hop']) != hop):
                raise ValueError(f'{path} does not match this corpus or these settings; delete it')
            self.groups = [str(g) for g in data['groups']]
            self.features, self.song, self.start = data['features'], data['song'], data['start']
            self.skipped = int(data['skipped'])
            log(f'Loaded the training index from {path} ({len(self.start):,} windows)')
            return
        self.groups = sorted(store.splits['train'])
        features, song, start, self.skipped = [], [], [], 0
        for i, group in enumerate(self.groups):
            n = store.songs[group]['frames']
            if n < frames:
                self.skipped += 1
                continue
            starts = np.arange(0, n-frames+1, hop)
            features.append(pooled(scaled_song(store, group).numpy(), frames, starts).astype(np.float16))
            song.append(np.full(len(starts), i, np.int32))
            start.append(starts.astype(np.int32))
            if (i+1) % 1000 == 0:
                log(f'Indexed {i+1:,}/{len(self.groups):,} training songs')
        self.features, self.song, self.start = np.concatenate(features), np.concatenate(song), np.concatenate(start)
        log(f'Indexed {len(self.start):,} training windows; {self.skipped} songs shorter than one window')
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix('.tmp.npz')
            np.savez(tmp, fingerprint=store.fingerprint, format=FORMAT, frames=frames, hop=hop,
                     groups=np.array(self.groups), features=self.features, song=self.song, start=self.start,
                     skipped=self.skipped)
            tmp.replace(path)

    def nearest(self, queries, count, device='cpu', chunk=262144):
        """queries float32 [Q, 2*dim] -> (distance, index row) [Q, count], squared L2, ascending."""
        q = torch.as_tensor(queries, dtype=torch.float32, device=device)
        best_d = torch.full((len(q), 0), float('inf'), device=device)
        best_i = torch.zeros((len(q), 0), dtype=torch.long, device=device)
        for lo in range(0, len(self.features), chunk):
            x = torch.from_numpy(self.features[lo:lo+chunk].astype(np.float32)).to(device)
            d = (q*q).sum(1, keepdim=True) + (x*x).sum(1)[None] - 2*q@x.T
            k = min(count, d.size(1))
            d, i = d.topk(k, 1, largest=False)
            best_d, order = torch.cat((best_d, d), 1).sort(1)
            best_i = torch.cat((best_i, i+lo), 1).gather(1, order)
            best_d, best_i = best_d[:, :count], best_i[:, :count]
        return best_d.cpu().numpy(), best_i.cpu().numpy()


class Searcher:
    def __init__(self, index, songs=8, candidates=64, device='cpu'):
        self.index, self.songs, self.candidates, self.device = index, songs, candidates, device
        self._cache = {}

    def _song(self, i):
        if i not in self._cache:
            if len(self._cache) > 64:
                self._cache.clear()
            self._cache[i] = scaled_song(self.index.store, self.index.groups[i])
        return self._cache[i]

    def search(self, latents, starts):
        """latents: scaled [n, dim]; returns one dict per window start: the best
        frame-level match among the pooled feature's nearest training songs."""
        frames, hop = self.index.frames, self.index.hop
        x = torch.as_tensor(latents, dtype=torch.float32)
        if not len(starts):
            return []
        _, rows = self.index.nearest(pooled(x.numpy(), frames, starts), self.candidates, self.device)
        out = []
        for start, row in zip(starts, rows):
            q = x[start:start+frames]
            seen, best = set(), None
            for r in row:                       # nearest windows, at most one per training song
                song = int(self.index.song[r])
                if song in seen:
                    continue
                seen.add(song)
                values = self._song(song)
                centre = int(self.index.start[r])
                lo, hi = max(0, centre-hop), min(len(values)-frames, centre+hop)
                windows = values[lo:hi+frames].unfold(0, frames, 1)          # [shifts, dim, frames]
                err = ((windows-q.T[None])**2).sum((1, 2))/(windows**2).sum((1, 2)).clamp_min(1e-8)
                j = int(err.argmin())
                if best is None or float(err[j]) < best['error']:
                    best = {'error': float(err[j]), 'song': song, 'train_start': lo+j}
                if len(seen) >= self.songs:
                    break
            best['start'] = int(start)
            out.append(best)
        return out


def window_starts(n, frames, step, skip=0):
    return list(range(skip, n-frames+1, step))


def load_sample_latents(folder, store, vae_holder, device):
    """[(name, scaled latents [n, dim], prefix frames)] for every generated wav in folder."""
    folder = Path(folder)
    index_path = folder/'index.json'
    meta = json.loads(index_path.read_text(encoding='utf-8')) if index_path.is_file() else {}
    peaks = {f['file']: f.get('peak', 1.) for f in meta.get('files', [])}
    prompt = round((meta.get('prompt_seconds') or 0)*store.manifest['frame_rate'])
    out = []
    for wav in sorted(folder.glob('*.wav')):
        name = wav.stem
        if name.endswith('_real'):
            continue
        npy = wav.with_suffix('.npy')
        if npy.is_file():
            latents = torch.from_numpy(np.load(npy).astype(np.float32))
        else:
            if vae_holder.get('vae') is None:
                from .vae import OobleckVAE
                vae_holder['vae'] = OobleckVAE(vae_holder.get('dir'), device=device)
            from .encode import encode_chunked
            from .vae import load_stereo
            vae = vae_holder['vae']
            audio, rate = load_stereo(wav)
            if rate != vae.sample_rate:
                raise ValueError(f'{wav} is {rate} Hz, expected {vae.sample_rate}')
            raw = encode_chunked(vae, audio*max(1., float(peaks.get(wav.name, 1.))))
            latents = (raw-store.mean)/store.std
        if latents.ndim != 2 or latents.size(1) != store.dim:
            raise ValueError(f'{wav}: latents of shape {tuple(latents.shape)}')
        out.append((f'{folder.name}/{name}', latents, prompt if name.startswith('prompt_') else 0))
    return out


def summarise(errors):
    if not errors:
        return {}
    e = np.array(errors)
    return {'count': len(e), 'min': float(e.min()), 'p01': float(np.quantile(e, .01)), 'p05': float(np.quantile(e, .05)),
            'median': float(np.median(e)), 'max': float(e.max())}


def run(store, samples, *, window, hop, query_step, songs=8, candidates=64, flag=.25, baseline=64, self_check=16,
        seed=0, cache_dir=None, device='cpu', log=print):
    """samples: [(name, scaled latents, prefix frames)]. Returns the report dict."""
    rate = store.manifest['frame_rate']
    index = TrainIndex(store, window, hop, cache_dir, log)
    searcher = Searcher(index, songs, candidates, device)

    def describe(m, name=None):
        group = index.groups[m['song']]
        song = store.songs[group]
        return {**({'sample': name} if name else {}), 'error': round(m['error'], 5),
                'sample_seconds': round(m['start']/rate, 2), 'group': group,
                'source': song.get('source', {}).get('path', song.get('stem')),
                'train_seconds': round(m['train_start']/rate, 2)}

    rng = np.random.default_rng(seed)
    checks = []
    eligible = [g for g in index.groups if store.songs[g]['frames'] >= window]
    for g in rng.choice(eligible, size=min(self_check, len(eligible)), replace=False):
        values = scaled_song(store, str(g))
        start = int(rng.integers(0, len(values)-window+1))
        found = searcher.search(values, [start])[0]
        checks.append(found['error'])
    if checks and max(checks) > .01:
        raise RuntimeError(f'Self-check failed: a training window did not find itself (errors {checks})')
    log(f'Self-check passed: {len(checks)} training windows found themselves (max error {max(checks or [0]):.2g})')

    base = []
    for group, start in store.eval_windows('val', window, baseline):
        m = searcher.search(scaled_song(store, group), [start])[0]
        base.append(describe(m, f'val:{group[:12]}'))
    base_errors = [b['error'] for b in base]
    stats = summarise(base_errors)
    threshold = flag
    log(f'Baseline over {len(base)} validation windows: {stats}; flag threshold {threshold:.3g}')
    for b in base:
        if b['error'] < threshold:
            log(f'  validation window {b["sample"]} nearly duplicates training audio ({b["error"]:.4f}): '
                f'{b["source"]} @ {b["train_seconds"]} s')

    files, flagged = [], []
    for name, latents, skip in samples:
        starts = window_starts(len(latents), window, query_step, skip)
        matches = searcher.search(latents, starts)
        errors = [m['error'] for m in matches]
        best = min(matches, key=lambda m: m['error']) if matches else None
        hits = [describe(m, name) for m in matches if m['error'] < threshold]
        flagged += hits
        files.append({'sample': name, 'seconds': round(len(latents)/rate, 1), 'windows': len(matches),
                      'prefix_seconds_skipped': round(skip/rate, 2), **summarise(errors),
                      'flagged': len(hits), 'closest': describe(best, name) if best else None})
        log(f'{name}: {len(matches)} windows, min error {min(errors) if errors else float("nan"):.3f}, '
            f'median {np.median(errors) if errors else float("nan"):.3f}, flagged {len(hits)}')
    every = sorted((f['closest'] for f in files if f['closest']), key=lambda m: m['error'])
    return {'window_seconds': round(window/rate, 2), 'index_hop_seconds': round(hop/rate, 2),
            'query_step_seconds': round(query_step/rate, 2), 'songs_compared': songs, 'candidates': candidates,
            'corpus': store.fingerprint, 'train_windows': int(len(index.start)),
            'train_songs_too_short': index.skipped, 'self_check_errors': [round(c, 6) for c in checks],
            'threshold': threshold, 'baseline': {'stats': stats, 'closest': sorted(base, key=lambda b: b['error'])[:5]},
            'files': files, 'flagged': sorted(flagged, key=lambda m: m['error']), 'closest_overall': every[:10]}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--samples', nargs='+', required=True, help='sample folders written by src.ld.generate')
    parser.add_argument('--manifest', default='data/sao_latents_v1/manifest.json')
    parser.add_argument('--out', help='report path (default: memorisation.json in the first folder)')
    parser.add_argument('--window-seconds', type=float, default=10)
    parser.add_argument('--index-hop-seconds', type=float, default=1)
    parser.add_argument('--query-step-seconds', type=float, default=2.5)
    parser.add_argument('--songs', type=int, default=8, help='training songs compared frame by frame per window')
    parser.add_argument('--candidates', type=int, default=64, help='nearest pooled windows considered')
    parser.add_argument('--flag', type=float, default=.25, help='relative-error threshold for flagging a window')
    parser.add_argument('--baseline', type=int, default=64, help='validation windows for the baseline')
    parser.add_argument('--self-check', type=int, default=16)
    parser.add_argument('--index-cache', default='runs/ld_memorisation_index')
    parser.add_argument('--vae-dir')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    sys.stdout.reconfigure(errors='backslashreplace')          # source paths may not fit the console code page
    store = LatentStore(args.manifest)
    rate = store.manifest['frame_rate']
    window, hop, step = (max(1, round(s*rate)) for s in (args.window_seconds, args.index_hop_seconds,
                                                          args.query_step_seconds))
    holder = {'dir': args.vae_dir}
    samples = [s for folder in args.samples for s in load_sample_latents(folder, store, holder, args.device)]
    holder.clear()
    if args.device.startswith('cuda'):
        torch.cuda.empty_cache()
    print(f'Searching {len(samples)} samples', flush=True)
    report = run(store, samples, window=window, hop=hop, query_step=step, songs=args.songs,
                 candidates=args.candidates, flag=args.flag, baseline=args.baseline, self_check=args.self_check,
                 cache_dir=args.index_cache, device=args.device, log=lambda s: print(s, flush=True))
    out = Path(args.out or Path(args.samples[0])/'memorisation.json')
    out.write_text(json.dumps({'samples': args.samples, **report}, indent=2), encoding='utf-8')
    print(f'{len(report["flagged"])} flagged windows. Closest overall:')
    for m in report['closest_overall'][:5]:
        print(f'  {m["error"]:.3f}  {m["sample"]} @ {m["sample_seconds"]} s  <-  {m["source"]} @ {m["train_seconds"]} s')
    print(f'Wrote {out}')


if __name__ == '__main__':
    main()
