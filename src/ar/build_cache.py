"""Build a bounded, separate codec cache and verify the on-disk round trip.

This command deliberately cannot encode a corpus: at most ten excerpts, each at
most ten seconds. Source specs name an existing source stem, path, start_seconds
(relative to the trimmed recording), and seconds. Splits transfer by source ID.
"""
from __future__ import annotations

import argparse
import io
import json
import math
import os
from pathlib import Path
import subprocess

import numpy as np
import torch

from .audio import Codec, audio_summary, write_wav
from .data import (CodeStore, atomic_json, codec_geometry, default_codec_weights,
                   file_hash, prepare_manifest)


ENCODING = {'mono': 'channel_mean', 'sample_rate': 24000,
            'trim': {'top_db': 40, 'frame_length': 2048, 'hop_length': 512},
            'normalization': 'peak_0.99_after_full_recording_trim',
            'chunk_seconds': 30, 'augmentation': None}


def preprocess_source(path):
    """Decode, trim and normalize a complete source recording."""
    import librosa
    import torchaudio
    path = Path(path).resolve()
    try:
        waveform, sr = torchaudio.load(str(path))
        loader = 'torchaudio'
    except (RuntimeError, ValueError, ImportError):
        import soundfile as sf
        try:
            values, sr = sf.read(path, dtype='float32', always_2d=True)
            loader = 'soundfile'
        except (RuntimeError, ValueError):
            # AAC is not supported by libsndfile and TorchCodec is optional.
            # Preserve channels/rate here; apply the same mean and resampler below.
            result = subprocess.run(['ffmpeg', '-v', 'error', '-i', str(path),
                '-f', 'wav', '-acodec', 'pcm_f32le', 'pipe:1'],
                capture_output=True, check=True, timeout=300)
            values, sr = sf.read(io.BytesIO(result.stdout), dtype='float32', always_2d=True)
            loader = 'ffmpeg_pcm_f32le'
        waveform = torch.from_numpy(values.T.copy())
    waveform = waveform.float().mean(0, keepdim=True)
    waveform = torchaudio.functional.resample(waveform, int(sr), 24000)
    if not waveform.numel() or not torch.isfinite(waveform).all():
        raise ValueError(f'Empty or nonfinite recording: {path}')
    peak = float(waveform.abs().max())
    if peak > 1:
        waveform = waveform/peak
    _, bounds = librosa.effects.trim(waveform[0].numpy(), **ENCODING['trim'])
    waveform = waveform[:, int(bounds[0]):int(bounds[1])]
    if waveform.size(-1) < 48000:
        raise ValueError(f'Recording too short after trimming: {path}')
    peak = float(waveform.abs().max())
    if peak > 0:
        waveform = waveform/peak*.99
    provenance = {'path': str(path), 'source_sha256': file_hash(path),
                  'source_sample_rate': int(sr), 'loader': loader,
                  'trim_samples': [int(x) for x in bounds], 'trimmed_peak_before_normalization': peak,
                  'start_sample_after_trim': 0, 'samples': waveform.size(-1)}
    return waveform.contiguous(), provenance


def source_excerpt(codec, source):
    """Match legacy preprocessing, then select an explicitly logged crop."""
    waveform, provenance = preprocess_source(source['path'])
    start = round(source.get('start_seconds', 0)*24000)
    samples = round(source['seconds']*24000)
    if start < 0 or start+samples > waveform.size(-1):
        raise ValueError(f'Excerpt lies outside trimmed recording: {source["path"]}')
    return waveform[:, start:start+samples].contiguous(), {
        **provenance, 'start_sample_after_trim': start, 'samples': samples}


def build_cache(sources, out_dir, *, split_from, n_codebooks=8, device='cpu', weights=None):
    """Use reproducible full precision for discrete nearest-code decisions."""
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    precision = torch.get_float32_matmul_precision()
    deterministic = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.set_float32_matmul_precision('highest')
        torch.use_deterministic_algorithms(True)
        with torch.backends.cudnn.flags(benchmark=False, deterministic=True, allow_tf32=False):
            return _build_cache(sources, out_dir, split_from=split_from,
                                n_codebooks=n_codebooks, device=device, weights=weights)
    finally:
        torch.set_float32_matmul_precision(precision)
        torch.use_deterministic_algorithms(deterministic, warn_only=warn_only)


def _build_cache(sources, out_dir, *, split_from, n_codebooks, device, weights):
    if not 1 <= len(sources) <= 10:
        raise ValueError('Small cache requires 1..10 explicit source excerpts')
    for source in sources:
        seconds, start = source.get('seconds', 0), source.get('start_seconds', 0)
        if not all(math.isfinite(x) for x in (seconds, start)) or not 0 < seconds <= 10 or start < 0:
            raise ValueError('Small cache excerpts must be finite and at most ten seconds')
    previous = CodeStore(split_from)
    owners = {stem: g for g in previous.groups.values() for stem in g['stems']}
    if len({s['stem'] for s in sources}) != len(sources):
        raise ValueError('Each excerpt must have a distinct source identity')
    for source in sources:
        if source['stem'] not in owners or not Path(source['path']).is_file():
            raise ValueError(f'Missing source identity or recording: {source}')
    weights = Path(weights) if weights else default_codec_weights()
    metadata = {**codec_geometry(n_codebooks), 'weights_sha256': file_hash(weights),
                'encoding_provenance': 'source_reencode_v1', 'encoder_settings': ENCODING,
                'encoder_runtime': {'torch': str(torch.__version__), 'device': str(device),
                                    'precision': 'float32_no_tf32', 'deterministic': True}}
    codec = Codec(metadata, device=device, weights=weights)
    out = Path(out_dir).resolve()
    # Exclusive directory creation: never overwrite an old or partial cache.
    out.mkdir(parents=True, exist_ok=False)
    songs, artists, offset = [], {}, 0
    with (out/'cache.bin').open('xb') as handle:
        for source in sources:
            excerpt, provenance = source_excerpt(codec, source)
            codes = codec.encode(excerpt).cpu()
            payload = codes[0].numpy().astype(np.int16)
            handle.write(payload.tobytes())
            stem = source['stem']
            songs.append({'stem': stem, 'offset': offset, 'T': codes.size(1),
                          'source': provenance})
            artists[stem] = owners[stem]['artists']
            offset += codes.size(1)
    atomic_json(out/'cache.index.json', {'n_q': n_codebooks, 'dtype': 'int16',
                'frames': offset, 'codec': metadata, 'songs': songs})
    atomic_json(out/'artist_map.json', artists)
    # Keep the trainable manifest unpublished until the verification passes.
    manifest = prepare_manifest(out, out/'manifest.pending.json', codec_weights=weights, split_from=split_from)
    store = CodeStore(out/'manifest.pending.json')
    reports = []
    for source, song in zip(sources, songs):
        excerpt, provenance = source_excerpt(codec, source)
        if provenance != song['source']:
            raise ValueError('Source changed during cache verification')
        fresh = codec.encode(excerpt).cpu()
        # Read the actual trainer storage, not an in-memory copy of encoder output.
        group = next(g for g in store.groups.values() if source['stem'] in g['stems'])
        cached, lengths = store.batch([{'group': group['id'], 'start': 0}], song['T'])
        equal = torch.equal(cached, fresh) and int(lengths[0]) == fresh.size(1)
        if not equal:
            atomic_json(out/'verification_failed.json', {'stem': source['stem'],
                'mismatches_per_codebook': (cached != fresh).sum((0, 1)).tolist()})
            raise ValueError('On-disk cache differs from fresh source encoding')
        samples = song['source']['samples']
        decoded = codec.decode(cached, samples=samples)
        fresh_audio = codec.decode(fresh, samples=samples)
        filename = f'clip_{len(reports):02d}'
        write_wav(out/'review'/f'{filename}_source.wav', excerpt[0])
        write_wav(out/'review'/f'{filename}_cached.wav', decoded)
        write_wav(out/'review'/f'{filename}_fresh.wav', fresh_audio)
        reports.append({'stem': source['stem'], 'source': provenance, 'cache_codes_equal': equal,
                        'decoded_max_difference': float((decoded-fresh_audio).abs().max()),
                        'audio': audio_summary(decoded)})
    report = {'codec': metadata, 'dataset_fingerprint': manifest['fingerprint'], 'clips': reports,
              'known_wobble_passage': 'unidentified; comparison pending', 'listening_review': 'pending',
              'split_transfer': manifest['split_transfer'], 'pilot_started': False}
    atomic_json(out/'verification.json', report)
    (out/'manifest.pending.json').replace(out/'manifest.json')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sources', required=True, help='JSON list of explicit excerpts')
    parser.add_argument('--out-dir', required=True)
    parser.add_argument('--split-from', default='data/ar_manifest.json')
    parser.add_argument('--codebooks', type=int, choices=(4, 8), default=8)
    parser.add_argument('--codec-weights')
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()
    torch.set_num_threads(2)
    report = build_cache(json.loads(Path(args.sources).read_text(encoding='utf-8')), args.out_dir,
                         split_from=args.split_from, n_codebooks=args.codebooks,
                         device=args.device, weights=args.codec_weights)
    print(json.dumps({'out_dir': args.out_dir, 'verified_clips': len(report['clips'])}))


if __name__ == '__main__':
    main()
