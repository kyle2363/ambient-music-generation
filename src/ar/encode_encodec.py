"""Resumable EnCodec-32k corpus encoding; never launches training.

Reuses the source recordings, source identities, artists and train/val/test
assignments of an existing audited cache (default: the DAC8 expanded corpus),
so the EnCodec dataset has exactly the same splits. Each recording is decoded,
mixed to mono, resampled to 32 kHz, 40 dB-trimmed and peak-normalized to 0.99
(the DAC pipeline's recipe at EnCodec's rate), then encoded in 30-second chunks.

Stop with Ctrl+C; rerun the same command to resume (finished recordings are
kept). The trainable manifest.json appears only after every recording is done.

    .venv-ar/Scripts/python.exe -m src.ar.encode_encodec --out-dir data/encodec_corpus --device cuda
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import io
import json
import math
import os
from pathlib import Path
import subprocess
import time

import numpy as np
import torch

from .codecs import ENCODEC, codec_geometry, default_codec_weights, EncodecCodec
from .data import CodeStore, atomic_json, atomic_replace, file_hash, fingerprint, prepare_manifest

SAMPLE_RATE = 32000
CHUNK_SECONDS = 30
SETTINGS = {'mono': 'channel_mean', 'sample_rate': SAMPLE_RATE,
            'trim': {'top_db': 40, 'frame_length': 2048, 'hop_length': 512},
            'normalization': 'peak_0.99_after_full_recording_trim', 'chunk_seconds': CHUNK_SECONDS,
            'bandwidth_kbps': 2.2, 'precision': 'float32_no_tf32', 'augmentation': None}


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def preprocess(path):
    """Decode a full recording -> float32 [1, samples] at 32 kHz, trimmed and normalized."""
    import librosa
    import soundfile as sf
    import torchaudio
    try:
        values, sr = sf.read(path, dtype='float32', always_2d=True)
        loader = 'soundfile'
    except (RuntimeError, ValueError, sf.LibsndfileError):
        out = subprocess.run(['ffmpeg', '-v', 'error', '-i', str(path), '-f', 'wav', '-acodec', 'pcm_f32le', 'pipe:1'],
                             capture_output=True, check=True, timeout=600).stdout
        values, sr = sf.read(io.BytesIO(out), dtype='float32', always_2d=True)
        loader = 'ffmpeg_pcm_f32le'
    waveform = torch.from_numpy(values.T.copy()).float().mean(0, keepdim=True)
    waveform = torchaudio.functional.resample(waveform, int(sr), SAMPLE_RATE)
    if not waveform.numel() or not torch.isfinite(waveform).all():
        raise ValueError(f'Empty or nonfinite recording: {path}')
    peak = float(waveform.abs().max())
    if peak > 1:
        waveform = waveform/peak
    _, bounds = librosa.effects.trim(waveform[0].numpy(), **SETTINGS['trim'])
    waveform = waveform[:, int(bounds[0]):int(bounds[1])]
    if waveform.size(-1) < 2*SAMPLE_RATE:
        raise ValueError(f'Recording too short after trimming: {path}')
    peak = float(waveform.abs().max())
    if peak > 0:
        waveform = waveform/peak*.99
    return waveform.contiguous(), {'path': str(path), 'source_sample_rate': int(sr), 'loader': loader,
                                   'trim_samples': [int(x) for x in bounds], 'samples': int(waveform.size(-1))}


def make_plan(base_manifest, weights, device, limit=None):
    base = CodeStore(base_manifest, verify_hashes=False)
    index = read_json(base.manifest['cache_index'])
    split_of = {stem: split for split, ids in base.manifest['splits'].items()
                for group_id in ids for stem in base.groups[group_id]['stems']}
    artists = read_json(Path(base.manifest['cache_index']).parent/'artist_map.json')
    sources = []
    for song in index['songs']:
        if song.get('augmentation'):
            continue
        stem = song['stem']
        if stem not in split_of:
            raise ValueError(f'Base cache song {stem} has no split assignment')
        sources.append({'stem': stem, 'source_id': song.get('source_id', stem), 'path': song['source']['path'],
                        'split': split_of[stem], 'artists': artists.get(stem, [])})
    sources.sort(key=lambda s: s['stem'])
    if limit:  # bounded smoke subset: keep all three splits represented
        by_split = {k: [s for s in sources if s['split'] == k] for k in ('train', 'val', 'test')}
        sources = by_split['train'][:max(1, limit-4)] + by_split['val'][:2] + by_split['test'][:2]
    codec = {**codec_geometry(4, ENCODEC), 'weights_sha256': file_hash(weights),
             'encoding_provenance': 'encodec_source_reencode_v1', 'encoder_settings': SETTINGS,
             'encoder_runtime': {'torch': str(torch.__version__), 'device': device}}
    plan = {'format_version': 1, 'base_manifest_fingerprint': base.fingerprint, 'codec': codec,
            'limit': limit, 'sources': sources}
    return {**plan, 'fingerprint': fingerprint(plan)}


def atomic_npy(path, values):
    temporary = path.with_suffix('.tmp')
    with temporary.open('wb') as handle:
        np.save(handle, values, allow_pickle=False)
        handle.flush()
        os.fsync(handle.fileno())
    atomic_replace(temporary, path)


def done_record(out, stem):
    record_path, array_path = out/'songs'/f'{stem}.json', out/'songs'/f'{stem}.npy'
    if not record_path.exists() or not array_path.exists():
        return None
    record = read_json(record_path)
    if file_hash(array_path) != record['sha256']:
        raise ValueError(f'Encoded recording changed on disk: {array_path}')
    return record


@torch.inference_mode()
def encode_waveform(codec, waveform, batch_chunks=8):
    chunk = CHUNK_SECONDS*SAMPLE_RATE
    full = waveform.size(-1)//chunk
    parts = []
    for start in range(0, full, batch_chunks):
        n = min(batch_chunks, full-start)
        batch = waveform[0, start*chunk:(start+n)*chunk].reshape(n, chunk)
        parts.extend(codec.encode(batch).cpu())          # each [1500, 4]
    if waveform.size(-1) > full*chunk:
        parts.append(codec.encode(waveform[:, full*chunk:]).cpu()[0])
    codes = torch.cat(parts, 0)
    expected = math.ceil(waveform.size(-1)/codec.hop_length)
    if codes.shape != (expected, 4) or bool(((codes < 0) | (codes >= 2048)).any()):
        raise ValueError(f'EnCodec returned invalid codes {tuple(codes.shape)} (expected {expected} frames)')
    return codes.numpy().astype(np.int16)


def assemble(out, plan, weights):
    songs, artist_map, splits, offset = [], {}, {}, 0
    with (out/'cache.bin.tmp').open('wb') as handle:
        for source in plan['sources']:
            record = done_record(out, source['stem'])
            values = np.load(out/'songs'/f'{source["stem"]}.npy', allow_pickle=False)
            handle.write(values.tobytes())
            songs.append({'stem': source['stem'], 'source_id': source['source_id'], 'offset': offset,
                          'T': int(len(values)), 'source': record['provenance'], 'augmentation': None})
            artist_map[source['stem']] = source['artists']
            splits[source['stem']] = source['split']
            offset += len(values)
        handle.flush()
        os.fsync(handle.fileno())
    atomic_replace(out/'cache.bin.tmp', out/'cache.bin')
    atomic_json(out/'cache.index.json', {'n_q': 4, 'dtype': 'int16', 'frames': offset,
                                         'codec': plan['codec'], 'songs': songs})
    atomic_json(out/'artist_map.json', artist_map)
    manifest = prepare_manifest(out, out/'manifest.json', codec_weights=weights, source_splits=splits)
    summary = {'complete': True, 'manifest': str(out/'manifest.json'), 'dataset_fingerprint': manifest['fingerprint'],
               'recordings': len(songs), 'hours': offset/50/3600,
               'splits': {k: len(v) for k, v in manifest['splits'].items()}, 'training_started': False}
    atomic_json(out/'complete.json', summary)
    return summary


def encode_corpus(base_manifest, out_dir, *, device='cpu', limit=None, workers=4, stop_after=None):
    from .encode import encoder_precision, writer_lock
    weights = default_codec_weights(ENCODEC)
    plan = make_plan(base_manifest, weights, device, limit)
    out = Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    with writer_lock(out), encoder_precision():
        job = out/'job.json'
        if job.exists():
            if read_json(job)['fingerprint'] != plan['fingerprint']:
                raise ValueError('Sources, settings or device changed since this job started; use a new --out-dir')
        else:
            atomic_json(job, plan)
        (out/'songs').mkdir(exist_ok=True)
        todo = [s for s in plan['sources'] if done_record(out, s['stem']) is None]
        print(f'{len(plan["sources"])-len(todo)}/{len(plan["sources"])} recordings already encoded; {len(todo)} to go',
              flush=True)
        codec = EncodecCodec(plan['codec'], device=device, weights=weights) if todo else None
        started, encoded_seconds = time.perf_counter(), 0.
        # Decoding/resampling runs ahead in worker threads (FFmpeg releases the GIL).
        with ThreadPoolExecutor(max_workers=workers) as pool:
            pending = {}
            for i, source in enumerate(todo):
                for ahead in todo[i:i+workers*2]:
                    if ahead['stem'] not in pending:
                        pending[ahead['stem']] = pool.submit(preprocess, ahead['path'])
                waveform, provenance = pending.pop(source['stem']).result()
                provenance['source_sha256'] = file_hash(source['path'])
                codes = encode_waveform(codec, waveform)
                array_path = out/'songs'/f'{source["stem"]}.npy'
                atomic_npy(array_path, codes)
                atomic_json(out/'songs'/f'{source["stem"]}.json', {'sha256': file_hash(array_path),
                            'frames': len(codes), 'provenance': provenance, 'job_fingerprint': plan['fingerprint']})
                encoded_seconds += provenance['samples']/SAMPLE_RATE
                elapsed = time.perf_counter()-started
                remaining = (len(todo)-i-1)*elapsed/(i+1)
                print(f'[{i+1}/{len(todo)}] {source["stem"]} {provenance["samples"]/SAMPLE_RATE/60:.1f} min audio | '
                      f'{encoded_seconds/max(elapsed, 1e-6):.0f}x realtime | ~{remaining/60:.0f} min left', flush=True)
                if stop_after and i+1 >= stop_after:
                    for future in pending.values():
                        future.cancel()
                    return {'complete': False, 'encoded_this_run': i+1, 'resume': 'Rerun the same command'}
        return assemble(out, plan, weights)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--base-manifest', default='data/dac8_corpus_expanded/manifest.json')
    parser.add_argument('--out-dir', required=True)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--limit', type=int, help='Encode a small subset (smoke test); use its own --out-dir')
    parser.add_argument('--workers', type=int, default=4, help='Audio decode threads')
    parser.add_argument('--stop-after', type=int, help='Stop after N recordings this run (resume later)')
    args = parser.parse_args()
    torch.set_num_threads(4)
    try:
        result = encode_corpus(args.base_manifest, args.out_dir, device=args.device, limit=args.limit,
                               workers=args.workers, stop_after=args.stop_after)
    except KeyboardInterrupt:
        print('\nStopped. Finished recordings are saved; rerun the same command to resume.', flush=True)
        raise SystemExit(130)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
