"""Resumable EnCodec-32k corpus encoding (corpus v2); never launches training.

The source inventory (recordings, artists and exact-duplicate groups) comes
from an existing EnCodec cache (default: data/encodec_corpus), plus any audio
file under --audio-dir (default: train_data) that the inventory lacks; those get
a stem hashed from their relative path and no artist labels. A recording that
cannot be decoded, or is under 2 s after trimming, is recorded in
songs/<stem>.skip.json and left out instead of stopping the job. Each recording
is decoded, mixed to mono, resampled to 32 kHz and 40 dB edge-trimmed, then:

* capped to its first --max-minutes minutes (default MAX_MINUTES; hour-long loops
  and mixes no longer dominate duration-weighted sampling). --cap-overrides names
  a JSON file {"file name": minutes} giving individual recordings their own cap
  (e.g. loops kept short while the general cap is raised). Changing either only
  re-encodes the recordings whose kept length actually changes;
* raised toward TARGET_LUFS integrated (ITU-R BS.1770) if quieter, by at most
  MAX_GAIN_DB and only as far as the 4x-oversampled true peak stays at or below
  TRUE_PEAK_DBTP. Boost-only: nothing is ever turned down, and no limiter or
  compression is applied;
* encoded in 30-second chunks.

Splits are redrawn 90/5/5 over *song families*: an original and its slowed,
reverb, sped-up, loop or extended uploads share one family, so they can never
land in different splits. Inventory duplicate groups are joined into one family;
any further exact-code duplicates found at assembly (e.g. a newly added copy of
an old song under another name) move to the split of their smallest stem.

Stop with Ctrl+C; rerun the same command to resume (finished recordings are
kept). The trainable manifest.json appears only after every recording is done.

    .venv-ar/Scripts/python.exe -m src.ar.encode --out-dir data/encodec_corpus_v2 --device cuda
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time

import numpy as np
import torch

from .codecs import ENCODEC, codec_geometry, default_codec_weights, EncodecCodec
from .data import CodeStore, atomic_json, atomic_replace, file_hash, fingerprint, prepare_manifest

SAMPLE_RATE = 32000
CHUNK_SECONDS = 30
MAX_MINUTES = 20
TARGET_LUFS = -16.0
TRUE_PEAK_DBTP = -1.0
MAX_GAIN_DB = 30.0
SPLIT_SEED = 42
SETTINGS = {'mono': 'channel_mean', 'sample_rate': SAMPLE_RATE,
            'trim': {'top_db': 40, 'frame_length': 2048, 'hop_length': 512},
            'max_seconds_after_trim': MAX_MINUTES*60,
            'normalization': {'method': 'bs1770_integrated_boost_only', 'target_lufs': TARGET_LUFS,
                              'true_peak_dbtp': TRUE_PEAK_DBTP, 'true_peak_oversample': 4,
                              'max_gain_db': MAX_GAIN_DB, 'limiter': None},
            'chunk_seconds': CHUNK_SECONDS, 'bandwidth_kbps': 2.2, 'precision': 'float32_no_tf32',
            'splits': {'unit': 'title_family_hash_v2', 'ratios': [.9, .05, .05], 'seed': SPLIT_SEED},
            'augmentation': None}

# Upload-variant markers removed when deriving a song family from a file name.
VARIANT_WORDS = (r'slowed|reverb|sped|speed|pitched|nightcore|loop|hour|extended|version|edit|remix|remaster'
                 r'|reprise|8d|bass boosted')


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def family_key(path):
    """Song family of a recording: lower-cased title with artist prefix, bitrate tag
    and upload-variant annotations removed ('Artist - Song (Slowed + Reverb)' -> 'song')."""
    name = Path(str(path).replace('\\', '/')).name.lower()
    name = re.sub(r'\.(aac|opus|mp3|wav|flac|m4a|ogg|webm)$', '', name)
    name = re.sub(r'\(\d+kbit_\w+\)', '', name)
    name = re.sub(rf'[\(\[][^\)\]]*(?:{VARIANT_WORDS})[^\)\]]*[\)\]]', '', name)
    name = re.sub(rf'\b(?:\d+\s*)?(?:{VARIANT_WORDS})\b.*$', '', name)  # unbracketed '... slowed 1 hour loop'
    name = name.split(' - ', 1)[-1]
    key = re.sub(r'[^\w]+', ' ', name).strip()
    return key or Path(str(path).replace('\\', '/')).stem.lower()


def assign_family_splits(sources, linked_stems=(), seed=SPLIT_SEED):
    """stem -> split. Families (equal family keys, unioned with every `linked_stems`
    group, e.g. exact duplicates) are labelled by their smallest family key; the
    seeded hash of that label alone picks train/val/test at 90/5/5. Adding sources
    therefore never moves an existing family: a new upload of a known song joins
    its family's split, and a new song's split depends only on its own title."""
    parent = {s['stem']: s['stem'] for s in sources}
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    def union(a, b):
        a, b = find(a), find(b)
        if a != b:
            parent[max(a, b)] = min(a, b)
    first, keys = {}, {}
    for s in sources:
        key = keys[s['stem']] = family_key(s['path'])
        if key in first:
            union(s['stem'], first[key])
        first.setdefault(key, s['stem'])
    for stems in linked_stems:
        stems = [x for x in stems if x in parent]
        for other in stems[1:]:
            union(stems[0], other)
    label = {}
    for stem, key in keys.items():
        root = find(stem)
        label[root] = min(label.get(root, key), key)
    def split(text):
        bucket = int(hashlib.sha256(f'{seed}:{text}'.encode('utf-8')).hexdigest()[:8], 16) % 1000
        return 'train' if bucket < 900 else 'val' if bucket < 950 else 'test'
    result = {stem: split(label[find(stem)]) for stem in keys}
    if len(label) < 20 or set(result.values()) != {'train', 'val', 'test'}:
        raise ValueError('At least 20 song families covering train, val and test are required')
    return result


def true_peak(waveform, oversample=4, block_seconds=60):
    """Max |x| after oversampling (approximates BS.1770 true peak), computed in blocks."""
    import torchaudio
    block, pad, peak = block_seconds*SAMPLE_RATE, 64, 0.
    for start in range(0, waveform.size(-1), block):
        segment = waveform[:, max(0, start-pad):start+block+pad]
        up = torchaudio.functional.resample(segment, SAMPLE_RATE, SAMPLE_RATE*oversample)
        peak = max(peak, float(up.abs().max()))
    return max(peak, float(waveform.abs().max()))


def normalize_loudness(waveform):
    """-> (waveform, stats). Boost-only: a recording quieter than the target is raised
    toward it, as far as the true-peak ceiling and MAX_GAIN_DB allow; a recording at
    or above the target, or already at the ceiling, is left exactly as it is (never
    turned down). Near-silent/ungated material falls back to raising its peak."""
    import pyloudnorm
    measured = float(pyloudnorm.Meter(SAMPLE_RATE).integrated_loudness(waveform[0].double().numpy()))
    if math.isfinite(measured):
        gain_db = min(TARGET_LUFS - measured, MAX_GAIN_DB)
        method = 'lufs'
    else:
        gain_db = min(-20*math.log10(max(float(waveform.abs().max()), 1e-9)) + TRUE_PEAK_DBTP, MAX_GAIN_DB)
        method = 'peak_fallback'
    if gain_db > 0:
        peak_db = 20*math.log10(max(true_peak(waveform*10**(gain_db/20)), 1e-12))
        if peak_db > TRUE_PEAK_DBTP:
            gain_db -= peak_db - TRUE_PEAK_DBTP
            method += '_peak_limited'
    if gain_db <= 0:
        gain_db, method = 0., method + '_unchanged'
    scaled = waveform*10**(gain_db/20) if gain_db else waveform
    return scaled.contiguous(), {'loudness_lufs_before': round(measured, 2) if math.isfinite(measured) else None,
                                 'gain_db': round(gain_db, 2), 'method': method}


def load_mono(path):
    import soundfile as sf
    import torchaudio
    try:
        values, sr = sf.read(path, dtype='float32', always_2d=True)
        loader = 'soundfile'
    except (RuntimeError, ValueError, sf.LibsndfileError):
        out = subprocess.run(['ffmpeg', '-v', 'error', '-i', str(path), '-f', 'wav', '-acodec', 'pcm_f32le', 'pipe:1'],
                             capture_output=True, check=True, timeout=3600).stdout
        values, sr = sf.read(io.BytesIO(out), dtype='float32', always_2d=True)
        loader = 'ffmpeg_pcm_f32le'
    waveform = torch.from_numpy(values.T.copy()).float().mean(0, keepdim=True)
    return torchaudio.functional.resample(waveform, int(sr), SAMPLE_RATE), int(sr), loader


def preprocess(path, max_seconds=None):
    """Decode a recording -> float32 [1, samples] at 32 kHz: trimmed, capped, loudness-normalized."""
    import librosa
    waveform, sr, loader = load_mono(path)
    if not waveform.numel() or not torch.isfinite(waveform).all():
        raise ValueError(f'Empty or nonfinite recording: {path}')
    _, bounds = librosa.effects.trim(waveform[0].numpy(), **SETTINGS['trim'])
    waveform = waveform[:, int(bounds[0]):int(bounds[1])]
    if waveform.size(-1) < 2*SAMPLE_RATE:
        raise ValueError(f'Recording too short after trimming: {path}')
    trimmed = int(waveform.size(-1))
    waveform = waveform[:, :int((max_seconds or MAX_MINUTES*60)*SAMPLE_RATE)]
    waveform, loudness = normalize_loudness(waveform)
    return waveform, {'path': str(path), 'source_sample_rate': sr, 'loader': loader,
                      'trim_samples': [int(x) for x in bounds], 'trimmed_samples': trimmed,
                      'capped': trimmed > waveform.size(-1), 'samples': int(waveform.size(-1)),
                      'loudness': loudness}


AUDIO_EXTENSIONS = {'.aac', '.opus', '.mp3', '.wav', '.flac', '.m4a', '.ogg', '.webm'}


def path_key(path):
    return os.path.normcase(os.path.abspath(str(path)))


def new_stem(audio_dir, path):
    """Deterministic stem for a recording not in the base inventory (relative path hash)."""
    relative = Path(path).resolve().relative_to(Path(audio_dir).resolve()).as_posix()
    return 'n' + hashlib.sha256(relative.encode('utf-8')).hexdigest()[:15]


def discover_new_sources(audio_dir, known_paths, taken_stems=()):
    """Audio files under audio_dir that are not in the base inventory, sorted by path."""
    known = {path_key(p) for p in known_paths}
    found, stems = [], set(taken_stems)
    for path in sorted(Path(audio_dir).rglob('*')):
        if not path.is_file() or path.suffix.lower() not in AUDIO_EXTENSIONS or path_key(path) in known:
            continue
        stem = new_stem(audio_dir, path)
        if stem in stems:
            raise ValueError(f'Stem collision for {path}')
        stems.add(stem)
        found.append({'stem': stem, 'source_id': stem, 'path': str(path.resolve()), 'artists': [],
                      'origin': 'audio_dir'})
    return found


def read_cap_overrides(path):
    """{"file name": minutes} JSON -> {lower-cased file name: seconds}."""
    if not path:
        return {}
    values = read_json(path)
    if not isinstance(values, dict) or not all(isinstance(v, (int, float)) and v > 0 for v in values.values()):
        raise ValueError(f'{path} must map file names to positive minutes')
    return {str(name).lower(): float(minutes)*60 for name, minutes in values.items()}


def cap_matches(provenance, max_seconds):
    """Whether a finished recording was cut at the cap now requested. Uncapped
    recordings shorter than both caps match either way, so they are never redone."""
    trimmed = provenance.get('trimmed_samples')
    return (max_seconds is None or trimmed is None
            or provenance['samples'] == min(trimmed, int(max_seconds*SAMPLE_RATE)))


def make_plan(base_manifest, weights, device, limit=None, audio_dir='train_data', max_minutes=MAX_MINUTES,
              cap_overrides=None):
    base = CodeStore(base_manifest, verify_hashes=False)
    index = read_json(base.manifest['cache_index'])
    artists = read_json(Path(base.manifest['cache_index']).parent/'artist_map.json')
    sources = []
    for song in index['songs']:
        if song.get('augmentation'):
            continue
        sources.append({'stem': song['stem'], 'source_id': song.get('source_id', song['stem']),
                        'path': song['source']['path'], 'artists': artists.get(song['stem'], []),
                        'origin': 'inventory'})
    if audio_dir:
        sources += discover_new_sources(audio_dir, [s['path'] for s in sources], [s['stem'] for s in sources])
    sources.sort(key=lambda s: s['stem'])
    split_of = assign_family_splits(sources, [g['stems'] for g in base.groups.values()])
    overrides, used = dict(cap_overrides or {}), set()
    for s in sources:
        s['split'] = split_of[s['stem']]
        name = Path(str(s['path']).replace(chr(92), '/')).name.lower()
        s['max_seconds'] = overrides.get(name, max_minutes*60)
        used.add(name)
    unused = sorted(set(overrides) - used)
    if unused:
        print(f'Warning: {len(unused)} cap override(s) match no recording: {unused[:5]}', file=sys.stderr, flush=True)
    if limit:  # bounded smoke subset: keep all three splits represented
        by_split = {k: [s for s in sources if s['split'] == k] for k in ('train', 'val', 'test')}
        train = max(1, limit-4)
        added = [s for s in by_split['train'] if s['origin'] == 'audio_dir'][:train//2]
        old = [s for s in by_split['train'] if s['origin'] != 'audio_dir'][:train-len(added)]
        sources = sorted(old+added, key=lambda s: s['stem']) + by_split['val'][:2] + by_split['test'][:2]
    codec = {**codec_geometry(4, ENCODEC), 'weights_sha256': file_hash(weights),
             'encoding_provenance': 'encodec_source_reencode_v2',
             'encoder_settings': {**SETTINGS, 'max_seconds_after_trim': max_minutes*60},
             'encoder_runtime': {'torch': str(torch.__version__), 'device': device}}
    plan = {'format_version': 2, 'base_manifest_fingerprint': base.fingerprint, 'codec': codec,
            'audio_dir': str(Path(audio_dir).resolve()) if audio_dir else None,
            'limit': limit, 'sources': sources}
    return {**plan, 'fingerprint': fingerprint(plan)}


@contextmanager
def writer_lock(out):
    """OS locks release even after a crash; a leftover lock file is harmless."""
    handle = (Path(out)/'writer.lock').open('a+b')
    handle.seek(0, 2)
    if handle.tell() == 0:
        handle.write(b'0')
        handle.flush()
    handle.seek(0)
    try:
        if os.name == 'nt':
            import msvcrt
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        handle.close()
        raise ValueError('Another encoder is writing this output directory') from exc
    try:
        yield
    finally:
        handle.close()


@contextmanager
def encoder_precision():
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    previous = torch.get_float32_matmul_precision()
    deterministic = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.set_float32_matmul_precision('highest')
        torch.use_deterministic_algorithms(True)
        with torch.backends.cudnn.flags(benchmark=False, deterministic=True, allow_tf32=False):
            yield
    finally:
        torch.set_float32_matmul_precision(previous)
        torch.use_deterministic_algorithms(deterministic, warn_only=warn_only)


def atomic_npy(path, values):
    temporary = path.with_suffix('.tmp')
    with temporary.open('wb') as handle:
        np.save(handle, values, allow_pickle=False)
        handle.flush()
        os.fsync(handle.fileno())
    atomic_replace(temporary, path)


def skip_record(out, stem, source_path=None):
    path = out/'songs'/f'{stem}.skip.json'
    if not path.exists():
        return None
    record = read_json(path)
    return record if source_path is None or path_key(record['path']) == path_key(source_path) else None


def done_record(out, stem, source_path=None, max_seconds=None):
    """Finished output for stem, or None. An output made from a different source
    path (stale after files were moved/renamed), or cut at a different length cap
    than `max_seconds`, is treated as not done."""
    record_path, array_path = out/'songs'/f'{stem}.json', out/'songs'/f'{stem}.npy'
    if not record_path.exists() or not array_path.exists():
        return None
    record = read_json(record_path)
    if source_path is not None and path_key(record['provenance']['path']) != path_key(source_path):
        return None
    if not cap_matches(record['provenance'], max_seconds):
        return None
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


def encoding_identity(plan):
    """Everything that determines a recording's codes, apart from its length cap.
    Sources and split settings are excluded: they only matter at assembly, so they
    may change between runs. The cap is excluded because each finished recording
    is checked against its own cap (done_record) and redone only if that differs."""
    settings = {k: v for k, v in plan['codec'].get('encoder_settings', {}).items()
                if k not in ('splits', 'max_seconds_after_trim')}
    return {'codec': {**plan['codec'], 'encoder_settings': settings},
            'base_manifest_fingerprint': plan.get('base_manifest_fingerprint')}


def reconcile_duplicate_splits(payload_hashes, splits):
    """Exact-code duplicates must share a split (the manifest groups them). A
    duplicate pair whose families were drawn into different splits joins the split of
    its smallest stem; returns the new mapping and the stems that moved."""
    by_hash = {}
    for stem, digest in payload_hashes.items():
        by_hash.setdefault(digest, []).append(stem)
    result, moved = dict(splits), []
    for stems in by_hash.values():
        target = splits[min(stems)]
        for stem in sorted(stems):
            if result[stem] != target:
                result[stem] = target
                moved.append(stem)
    return result, moved


def assemble(out, plan, weights):
    songs, artist_map, splits, hashes, skipped, offset = [], {}, {}, {}, [], 0
    with (out/'cache.bin.tmp').open('wb') as handle:
        for source in plan['sources']:
            record = done_record(out, source['stem'], source['path'], source.get('max_seconds'))
            if record is None:
                skipped.append({'stem': source['stem'], 'path': source['path'],
                                'error': skip_record(out, source['stem'], source['path'])['error']})
                continue
            values = np.load(out/'songs'/f'{source["stem"]}.npy', allow_pickle=False)
            handle.write(values.tobytes())
            songs.append({'stem': source['stem'], 'source_id': source['source_id'], 'offset': offset,
                          'T': int(len(values)), 'source': record['provenance'], 'augmentation': None})
            artist_map[source['stem']] = source['artists']
            splits[source['stem']] = source['split']
            hashes[source['stem']] = hashlib.sha256(np.ascontiguousarray(values).tobytes()).hexdigest()
            offset += len(values)
        handle.flush()
        os.fsync(handle.fileno())
    splits, moved = reconcile_duplicate_splits(hashes, splits)
    atomic_replace(out/'cache.bin.tmp', out/'cache.bin')
    atomic_json(out/'cache.index.json', {'n_q': 4, 'dtype': 'int16', 'frames': offset,
                                         'codec': plan['codec'], 'songs': songs})
    atomic_json(out/'artist_map.json', artist_map)
    manifest = prepare_manifest(out, out/'manifest.json', codec_weights=weights, source_splits=splits)
    capped = sum(s['source'].get('capped', False) for s in songs)
    summary = {'complete': True, 'manifest': str(out/'manifest.json'), 'dataset_fingerprint': manifest['fingerprint'],
               'recordings': len(songs), 'capped_recordings': capped, 'hours': offset/50/3600,
               'splits': {k: len(v) for k, v in manifest['splits'].items()},
               'duplicate_split_moves': moved, 'skipped': skipped, 'training_started': False}
    atomic_json(out/'complete.json', summary)
    return summary


def pending_sources(out, plan):
    return [s for s in plan['sources'] if done_record(out, s['stem'], s['path'], s.get('max_seconds')) is None
            and skip_record(out, s['stem'], s['path']) is None]


def encode_corpus(base_manifest, out_dir, *, device='cpu', limit=None, workers=4, stop_after=None,
                  audio_dir='train_data', max_minutes=MAX_MINUTES, cap_overrides=None):
    weights = default_codec_weights(ENCODEC)
    plan = make_plan(base_manifest, weights, device, limit, audio_dir, max_minutes, cap_overrides)
    out = Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    with writer_lock(out), encoder_precision():
        job = out/'job.json'
        if job.exists():
            previous = read_json(job)
            if encoding_identity(previous) != encoding_identity(plan):
                raise ValueError('Encoder settings, codec weights, device or inventory changed since this job '
                                 'started; use a new --out-dir')
            if previous['fingerprint'] != plan['fingerprint']:
                before = {s['stem'] for s in previous['sources']}
                after = {s['stem'] for s in plan['sources']}
                print(f'Source list changed: {len(after-before)} added, {len(before-after)} removed; '
                      f'finished recordings are reused', flush=True)
                atomic_json(job, plan)
        else:
            atomic_json(job, plan)
        (out/'songs').mkdir(exist_ok=True)
        todo = pending_sources(out, plan)
        print(f'{len(plan["sources"])-len(todo)}/{len(plan["sources"])} recordings already encoded or skipped; '
              f'{len(todo)} to go', flush=True)
        codec = EncodecCodec(plan['codec'], device=device, weights=weights) if todo else None
        started, encoded_seconds = time.perf_counter(), 0.
        # Decoding/resampling/loudness runs ahead in worker threads (FFmpeg releases the GIL).
        with ThreadPoolExecutor(max_workers=workers) as pool:
            pending = {}
            for i, source in enumerate(todo):
                for ahead in todo[i:i+workers*2]:
                    if ahead['stem'] not in pending:
                        pending[ahead['stem']] = pool.submit(preprocess, ahead['path'], ahead.get('max_seconds'))
                try:
                    waveform, provenance = pending.pop(source['stem']).result()
                except Exception as exc:  # unreadable/too-short source: record and continue
                    atomic_json(out/'songs'/f'{source["stem"]}.skip.json',
                                {'path': source['path'], 'error': f'{type(exc).__name__}: {exc}'[:2000],
                                 'job_fingerprint': plan['fingerprint']})
                    print(f'[{i+1}/{len(todo)}] SKIPPED {source["path"]}: {exc}', flush=True)
                    continue
                provenance['source_sha256'] = file_hash(source['path'])
                codes = encode_waveform(codec, waveform)
                array_path = out/'songs'/f'{source["stem"]}.npy'
                atomic_npy(array_path, codes)
                atomic_json(out/'songs'/f'{source["stem"]}.json', {'sha256': file_hash(array_path),
                            'frames': len(codes), 'provenance': provenance, 'job_fingerprint': plan['fingerprint']})
                encoded_seconds += provenance['samples']/SAMPLE_RATE
                elapsed = time.perf_counter()-started
                remaining = (len(todo)-i-1)*elapsed/(i+1)
                gain = provenance['loudness']['gain_db']
                print(f'[{i+1}/{len(todo)}] {source["stem"]} {provenance["samples"]/SAMPLE_RATE/60:.1f} min '
                      f'{gain:+.1f} dB{" capped" if provenance["capped"] else ""} | '
                      f'{encoded_seconds/max(elapsed, 1e-6):.0f}x realtime | ~{remaining/60:.0f} min left', flush=True)
                if stop_after and i+1 >= stop_after:
                    for future in pending.values():
                        future.cancel()
                    return {'complete': False, 'encoded_this_run': i+1, 'resume': 'Rerun the same command'}
        return assemble(out, plan, weights)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--base-manifest', default='data/encodec_corpus/manifest.json',
                        help='Existing EnCodec cache supplying the recording inventory')
    parser.add_argument('--audio-dir', default='train_data',
                        help='Also encode audio files here that the inventory lacks ("" disables)')
    parser.add_argument('--out-dir', required=True)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--limit', type=int, help='Encode a small subset (smoke test); use its own --out-dir')
    parser.add_argument('--workers', type=int, default=4, help='Audio decode threads')
    parser.add_argument('--stop-after', type=int, help='Stop after N recordings this run (resume later)')
    parser.add_argument('--max-minutes', type=float, default=MAX_MINUTES,
                        help='Keep at most this many minutes of each recording; changing it re-encodes only '
                             'recordings whose kept length changes')
    parser.add_argument('--cap-overrides', help='JSON {"file name": minutes}: per-recording caps')
    parser.add_argument('--plan-only', action='store_true', help='Print the split/family summary; encode nothing')
    args = parser.parse_args()
    torch.set_num_threads(4)
    overrides = read_cap_overrides(args.cap_overrides)
    if args.plan_only:
        plan = make_plan(args.base_manifest, default_codec_weights(ENCODEC), args.device, args.limit,
                         args.audio_dir or None, args.max_minutes, overrides)
        todo = pending_sources(Path(args.out_dir).resolve(), plan)
        counts = {k: sum(s['split'] == k for s in plan['sources']) for k in ('train', 'val', 'test')}
        families = len({family_key(s['path']) for s in plan['sources']})
        new = [s for s in plan['sources'] if s.get('origin') == 'audio_dir']
        print(json.dumps({'recordings': len(plan['sources']), 'new_from_audio_dir': len(new),
                          'new_by_split': {k: sum(s['split'] == k for s in new) for k in ('train', 'val', 'test')},
                          'title_families': families, 'splits': counts, 'max_minutes': args.max_minutes,
                          'cap_overrides': sum(s['max_seconds'] != args.max_minutes*60 for s in plan['sources']),
                          'to_encode': len(todo),
                          'fingerprint': plan['fingerprint']}, indent=2))
        return
    try:
        result = encode_corpus(args.base_manifest, args.out_dir, device=args.device, limit=args.limit,
                               workers=args.workers, stop_after=args.stop_after, audio_dir=args.audio_dir or None,
                               max_minutes=args.max_minutes, cap_overrides=overrides)
    except KeyboardInterrupt:
        print('\nStopped. Finished recordings are saved; rerun the same command to resume.', flush=True)
        raise SystemExit(130)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
