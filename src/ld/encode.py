"""Resumable Stable Audio Open VAE latent corpus (data/sao_latents_v1); never
launches training. Corpus-scale: run it in the foreground only once the user
says the computer is ready.

Every song group of corpus v2 (data/encodec_corpus_v2) is re-encoded from its
source file, so both corpora cover the same audio with the same splits: one
recording per group (its first stem; the others are exact duplicates). For each:

* the same span corpus v2 kept (its 40 dB edge trim and length cap, read from
  the v2 recording's provenance) is cut from the stereo source and resampled
  to 44.1 kHz;
* corpus v2's boost-only gain is applied, lowered where the stereo signal's
  4x-oversampled true peak would pass TRUE_PEAK_DBTP, never below 0 dB
  (nothing is turned down, no limiter);
* encoded in CHUNK_LATENTS chunks, each seen with CONTEXT_LATENTS of real audio
  on both sides that is encoded and discarded (--check-seams compares this with
  encoding whole);
* stored as the posterior mean, float16 [latents, 64].

Stop with Ctrl+C; rerun the same command to resume. manifest.json (with
per-channel statistics over the training split) appears only after every
group is done. data/encodec_corpus_v2 is only read.

    .venv-ar/Scripts/python.exe -m src.ld.encode --out-dir data/sao_latents_v1 --device cuda
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

from src.ar.data import CodeStore, atomic_json, atomic_replace, file_hash, fingerprint
from src.ar.encode import atomic_npy, path_key, read_json, writer_lock

CHUNK_LATENTS = 512          # 23.8 s per encoder call
CONTEXT_LATENTS = 32         # 1.5 s each side, far beyond the encoder's receptive field
TRUE_PEAK_DBTP = -1.0
SETTINGS = {'channels': 'stereo', 'span': 'corpus_v2_trim_and_cap', 'gain': 'corpus_v2_boost_only_stereo_true_peak',
            'true_peak_dbtp': TRUE_PEAK_DBTP, 'true_peak_oversample': 4, 'limiter': None,
            'chunk_latents': CHUNK_LATENTS, 'context_latents': CONTEXT_LATENTS,
            'posterior': 'mean', 'dtype': 'float16', 'precision': 'float32_cudnn_default'}


def true_peak(waveform, rate, oversample=4, block_seconds=60):
    import torchaudio
    block, pad, peak = block_seconds*rate, 64, float(waveform.abs().max())
    for start in range(0, waveform.size(-1), block):
        segment = waveform[:, max(0, start-pad):start+block+pad]
        peak = max(peak, float(torchaudio.functional.resample(segment, rate, rate*oversample).abs().max()))
    return peak


def stereo_gain(waveform, rate, v2_gain_db):
    """Corpus v2's gain, lowered until the stereo true peak is at the ceiling; never below 0 dB."""
    gain = max(0., float(v2_gain_db))
    if gain > 0:
        peak_db = 20*math.log10(max(true_peak(waveform*10**(gain/20), rate), 1e-12))
        if peak_db > TRUE_PEAK_DBTP:
            gain = max(0., gain-(peak_db-TRUE_PEAK_DBTP))
    return round(gain, 3)


def cut_span(native, native_rate, v2_rate, trim_start, v2_samples, rate):
    """The v2 span (start and length counted in v2 samples) as [2, samples] at `rate`."""
    from torchaudio.functional import resample
    begin = trim_start/v2_rate
    seconds = v2_samples/v2_rate
    a = round(begin*native_rate)
    piece = native[:, a:a+math.ceil(seconds*native_rate)+native_rate//10]
    if piece.size(1) == 0:
        raise ValueError('Corpus v2 span lies outside the source')
    if native_rate != rate:
        piece = resample(piece, native_rate, rate)
    n = round(seconds*rate)
    if piece.size(1) < n:  # the span ends at the file end; resampling may round one sample short
        if n-piece.size(1) > rate//100:
            raise ValueError('Source is shorter than the corpus v2 span')
        piece = torch.nn.functional.pad(piece, (0, n-piece.size(1)))
    return piece[:, :n].contiguous()


def preprocess(record, rate):
    from src.ld.vae import load_stereo
    prov = record['provenance']
    native, native_rate = load_stereo(prov['path'])
    piece = cut_span(native, native_rate, record['v2_rate'], prov['trim_samples'][0], prov['samples'], rate)
    del native
    gain = stereo_gain(piece, rate, prov['loudness']['gain_db'])
    if gain:
        piece = piece*10**(gain/20)
    return piece, {'path': prov['path'], 'source_sample_rate': native_rate, 'samples': int(piece.size(1)),
                   'v2_trim_samples': prov['trim_samples'], 'v2_samples': prov['samples'],
                   'v2_gain_db': prov['loudness']['gain_db'], 'gain_db': gain,
                   'peak_after_gain': round(float(piece.abs().max()), 4)}


def encode_chunked(vae, waveform, chunk=CHUNK_LATENTS, context=CONTEXT_LATENTS):
    """[2, samples] -> float32 [ceil(samples/hop), dim]. Each chunk is encoded with up
    to `context` latents of neighbouring audio on both sides, which are dropped."""
    hop = vae.hop_length
    total = math.ceil(waveform.size(1)/hop)
    waveform = torch.nn.functional.pad(waveform, (0, total*hop-waveform.size(1)))
    parts = []
    for start in range(0, total, chunk):
        stop = min(total, start+chunk)
        left, right = max(0, start-context), min(total, stop+context)
        latents = vae.encode(waveform[:, left*hop:right*hop])
        parts.append(latents[start-left:start-left+stop-start])
    result = torch.cat(parts)
    if result.shape != (total, vae.latent_dim):
        raise ValueError('Chunked encoding returned the wrong length')
    return result


def make_plan(v2_manifest, vae_sha256, device, limit=None):
    store = CodeStore(v2_manifest, verify_hashes=False)
    v2_rate = store.manifest['codec']['sample_rate']
    songs_dir = Path(store.manifest['cache_index']).parent/'songs'
    split_of = {g: s for s, ids in store.manifest['splits'].items() for g in ids}
    sources = []
    for gid in sorted(store.groups):
        group = store.groups[gid]
        stem = group['stems'][0]
        record = read_json(songs_dir/f'{stem}.json')
        if record['frames'] != group['frames']:
            raise ValueError(f'Corpus v2 record {stem} disagrees with its manifest group')
        sources.append({'group': gid, 'stem': stem, 'split': split_of[gid], 'v2_rate': v2_rate,
                        'provenance': {k: record['provenance'][k] for k in ('path', 'trim_samples', 'samples', 'loudness')}})
    if limit:  # bounded subset that keeps every split represented
        by = {k: [s for s in sources if s['split'] == k] for k in ('train', 'val', 'test')}
        sources = by['train'][:max(1, limit-4)] + by['val'][:2] + by['test'][:2]
    plan = {'format_version': 1, 'v2_manifest_fingerprint': store.fingerprint,
            'vae': {'repo': 'stabilityai/stable-audio-open-1.0', 'weights_sha256': vae_sha256},
            'settings': SETTINGS, 'runtime': {'torch': str(torch.__version__), 'device': device},
            'limit': limit, 'sources': sources}
    return {**plan, 'fingerprint': fingerprint(plan)}


def identity(plan):
    """What determines one recording's latents. The corpus v2 manifest (and with it
    the source list and splits) may change between runs, e.g. after files are added
    to train_data: each finished recording is checked against its own span and gain
    (done_record), and splits are taken from the current manifest at assembly."""
    return {k: plan[k] for k in ('format_version', 'vae', 'settings', 'runtime')}


def done_record(out, source):
    record_path, array_path = out/'songs'/f'{source["stem"]}.json', out/'songs'/f'{source["stem"]}.npy'
    if not record_path.exists() or not array_path.exists():
        return None
    record = read_json(record_path)
    prov = record['provenance']
    if (path_key(prov['path']) != path_key(source['provenance']['path'])
            or prov['v2_trim_samples'] != source['provenance']['trim_samples']
            or prov['v2_samples'] != source['provenance']['samples']
            or prov['v2_gain_db'] != source['provenance']['loudness']['gain_db']):
        return None
    if file_hash(array_path) != record['sha256']:
        raise ValueError(f'Encoded recording changed on disk: {array_path}')
    return record


def skip_record(out, source):
    path = out/'songs'/f'{source["stem"]}.skip.json'
    if not path.exists():
        return None
    record = read_json(path)
    return record if path_key(record['path']) == path_key(source['provenance']['path']) else None


def pending_sources(out, plan):
    return [s for s in plan['sources'] if done_record(out, s) is None and skip_record(out, s) is None]


def assemble(out, plan, rate, hop, dim):
    songs, skipped, offset = [], [], 0
    total, total_sq, train_frames = np.zeros(dim), np.zeros(dim), 0
    with (out/'latents.bin.tmp').open('wb') as handle:
        for source in plan['sources']:
            record = done_record(out, source)
            if record is None:
                skipped.append({'group': source['group'], 'path': source['provenance']['path'],
                                'error': skip_record(out, source)['error']})
                continue
            values = np.load(out/'songs'/f'{source["stem"]}.npy', allow_pickle=False)
            handle.write(values.tobytes())
            songs.append({'group': source['group'], 'stem': source['stem'], 'split': source['split'],
                          'offset': offset, 'frames': int(len(values)), 'source': record['provenance']})
            if source['split'] == 'train':
                v = values.astype(np.float64)
                total += v.sum(0)
                total_sq += np.square(v).sum(0)
                train_frames += len(v)
            offset += len(values)
        handle.flush()
        import os
        os.fsync(handle.fileno())
    atomic_replace(out/'latents.bin.tmp', out/'latents.bin')
    mean = total/max(train_frames, 1)
    std = np.sqrt(np.maximum(total_sq/max(train_frames, 1)-mean**2, 0))
    body = {'format_version': 1, 'kind': 'sao_vae_latents', 'dtype': 'float16', 'frames': offset,
            'sample_rate': rate, 'hop_length': hop, 'latent_dim': dim, 'frame_rate': rate/hop,
            'latents_sha256': file_hash(out/'latents.bin'), 'job_fingerprint': plan['fingerprint'], **identity(plan),
            'train_stats': {'frames': train_frames, 'mean': mean.round(6).tolist(), 'std': std.round(6).tolist()},
            'splits': {k: [s['group'] for s in songs if s['split'] == k] for k in ('train', 'val', 'test')},
            'songs': songs}
    manifest = {**body, 'fingerprint': fingerprint(body)}
    atomic_json(out/'manifest.json', manifest)
    summary = {'complete': True, 'manifest': str(out/'manifest.json'), 'fingerprint': manifest['fingerprint'],
               'recordings': len(songs), 'hours': offset*hop/rate/3600,
               'splits': {k: len(v) for k, v in body['splits'].items()}, 'skipped': skipped, 'training_started': False}
    atomic_json(out/'complete.json', summary)
    return summary


def check_seams(vae, waveform, seconds=60):
    """Max |chunked - whole| over the first `seconds`, relative to the latents' std."""
    piece = waveform[:, :int(seconds*vae.sample_rate)]
    whole, chunked = vae.encode(piece), encode_chunked(vae, piece)
    return float((whole-chunked).abs().max()/whole.std().clamp_min(1e-9))


def encode_corpus(v2_manifest, out_dir, *, vae_dir=None, device='cpu', limit=None, workers=2, stop_after=None,
                  seam_checks=0, strict=True):
    from src.ld.vae import OobleckVAE
    vae = OobleckVAE(vae_dir, device=device, strict=strict)
    plan = make_plan(v2_manifest, vae.weights_sha256, device, limit)
    out = Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    # Default float32 (cuDNN autotuning allowed): 10x faster than deterministic mode on
    # this VAE, differing by under 0.2% of the latent std, below float16 storage error.
    with writer_lock(out):
        job = out/'job.json'
        if job.exists():
            previous = read_json(job)
            if identity(previous) != identity(plan):
                raise ValueError('Corpus v2, VAE weights, settings or device changed since this job started; '
                                 'use a new --out-dir')
            if previous['fingerprint'] != plan['fingerprint']:
                before, after = {s['stem'] for s in previous['sources']}, {s['stem'] for s in plan['sources']}
                print(f'Corpus v2 changed: {len(after-before)} recordings added, {len(before-after)} removed; '
                      f'finished recordings are reused', flush=True)
                atomic_json(job, plan)
        else:
            atomic_json(job, plan)
        (out/'songs').mkdir(exist_ok=True)
        todo = pending_sources(out, plan)
        print(f'{len(plan["sources"])-len(todo)}/{len(plan["sources"])} recordings already encoded or skipped; '
              f'{len(todo)} to go', flush=True)
        started, audio_seconds, seams = time.perf_counter(), 0., []
        with ThreadPoolExecutor(max_workers=workers) as pool:
            pending = {}
            for i, source in enumerate(todo):
                for ahead in todo[i:i+workers+1]:  # bounded look-ahead: stereo sources are large
                    if ahead['stem'] not in pending:
                        pending[ahead['stem']] = pool.submit(preprocess, ahead, vae.sample_rate)
                try:
                    waveform, provenance = pending.pop(source['stem']).result()
                except Exception as exc:
                    atomic_json(out/'songs'/f'{source["stem"]}.skip.json',
                                {'path': source['provenance']['path'], 'error': f'{type(exc).__name__}: {exc}'[:2000],
                                 'job_fingerprint': plan['fingerprint']})
                    print(f'[{i+1}/{len(todo)}] SKIPPED {source["provenance"]["path"]}: {exc}', flush=True)
                    continue
                provenance['source_sha256'] = file_hash(provenance['path'])
                latents = encode_chunked(vae, waveform)
                if len(seams) < seam_checks:
                    seams.append(check_seams(vae, waveform))
                    print(f'  seam check: max |chunked - whole| = {seams[-1]:.2e} x latent std', flush=True)
                values = latents.numpy().astype(np.float16)
                if not np.isfinite(values).all():
                    raise ValueError(f'Latents overflow float16: {source["provenance"]["path"]}')
                array_path = out/'songs'/f'{source["stem"]}.npy'
                atomic_npy(array_path, values)
                atomic_json(out/'songs'/f'{source["stem"]}.json',
                            {'sha256': file_hash(array_path), 'frames': len(values), 'group': source['group'],
                             'provenance': provenance, 'job_fingerprint': plan['fingerprint']})
                audio_seconds += provenance['samples']/vae.sample_rate
                elapsed = time.perf_counter()-started
                print(f'[{i+1}/{len(todo)}] {source["stem"]} {provenance["samples"]/vae.sample_rate/60:.1f} min '
                      f'{provenance["gain_db"]:+.1f} dB | {audio_seconds/max(elapsed, 1e-6):.0f}x realtime | '
                      f'~{(len(todo)-i-1)*elapsed/(i+1)/60:.0f} min left', flush=True)
                if stop_after and i+1 >= stop_after:
                    for future in pending.values():
                        future.cancel()
                    return {'complete': False, 'encoded_this_run': i+1, 'audio_minutes': audio_seconds/60,
                            'elapsed_seconds': elapsed, 'realtime_factor': audio_seconds/max(elapsed, 1e-6),
                            'seam_checks': seams, 'resume': 'Rerun the same command'}
        return {**assemble(out, plan, vae.sample_rate, vae.hop_length, vae.latent_dim), 'seam_checks': seams}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--v2-manifest', default='data/encodec_corpus_v2/manifest.json')
    parser.add_argument('--out-dir', required=True)
    parser.add_argument('--vae-dir', help='folder with config.json and the VAE weights (default: Hugging Face cache)')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--limit', type=int, help='Encode a small subset (smoke test); use its own --out-dir')
    parser.add_argument('--workers', type=int, default=2, help='Audio decode threads')
    parser.add_argument('--stop-after', type=int, help='Stop after N recordings this run (resume later); '
                        'e.g. 20 to time the encode')
    parser.add_argument('--check-seams', type=int, default=0, metavar='N',
                        help='Also encode the first 60 s of the first N recordings whole and report the '
                             'largest difference from chunked encoding')
    args = parser.parse_args()
    torch.set_num_threads(4)
    try:
        result = encode_corpus(args.v2_manifest, args.out_dir, vae_dir=args.vae_dir, device=args.device,
                               limit=args.limit, workers=args.workers, stop_after=args.stop_after,
                               seam_checks=args.check_seams)
    except KeyboardInterrupt:
        print('\nStopped. Finished recordings are saved; rerun the same command to resume.', flush=True)
        raise SystemExit(130)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
