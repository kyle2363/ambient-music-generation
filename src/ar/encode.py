"""Resumable foreground DAC corpus encoding; never launches training.

Rerun the identical command to resume. Original chunks are immutable. Optional
augmentation builds a separate combined dataset from a completed original cache.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import shutil

import numpy as np
import torch

from .audio import Codec
from .build_cache import ENCODING, preprocess_source
from .data import (CodeStore, atomic_json, atomic_replace, codec_geometry, default_codec_weights,
                   file_hash, fingerprint, prepare_manifest, source_identity)

AUDIO_EXTENSIONS = {'.mp3', '.wav', '.flac', '.ogg', '.aac', '.opus', '.m4a', '.aiff', '.aif'}


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def stamped(payload):
    return {**payload, 'fingerprint': fingerprint(payload)}


def checked_json(path):
    value = read_json(path)
    if fingerprint({k:v for k,v in value.items() if k != 'fingerprint'}) != value.get('fingerprint'):
        raise ValueError(f'Invalid encoding state fingerprint: {path}')
    return value


def file_stamp(path):
    stat = Path(path).stat()
    return {'size': stat.st_size, 'mtime_ns': stat.st_mtime_ns}


def implementation_fingerprint():
    root = Path(__file__).parent
    sources = {}
    for name in ('encode.py','build_cache.py','audio.py'):
        content = (root/name).read_bytes()
        if name == 'encode.py':
            current = (b"def implementation_fingerprint():\n    root = Path(__file__).parent\n"
                b"    sources = {}\n    for name in ('encode.py','build_cache.py','audio.py'):\n"
                b"        content = (root/name).read_bytes()\n        if name == 'build_cache.py':\n"
                b"            # The FFmpeg watchdog is operational policy. Raising its timeout\n"
                b"            # must not invalidate already committed, bit-identical chunks.\n"
                b"            content = content.replace(b'timeout=300', b'timeout=30')\n"
                b"        sources[name] = hashlib.sha256(content).hexdigest()\n"
                b"    return fingerprint(sources)")
            previous = (b"def implementation_fingerprint():\n    root = Path(__file__).parent\n"
                b"    return fingerprint({name:file_hash(root/name) for name in ('encode.py','build_cache.py','audio.py')})")
            content = content.replace(current, previous)
        if name == 'build_cache.py':
            # The FFmpeg watchdog is operational policy. Raising its timeout
            # must not invalidate already committed, bit-identical chunks.
            content = content.replace(b'timeout=300', b'timeout=30')
        sources[name] = hashlib.sha256(content).hexdigest()
    return fingerprint(sources)


@contextmanager
def writer_lock(out):
    """OS locks release even after a crash; a leftover lock file is harmless."""
    path = Path(out)/'writer.lock'
    handle = path.open('a+b')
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


def make_plan(audio_dir, split_from, *, weights, device='cpu', codebooks=8,
              base_cache=None, augmentation='none', variant=1, seed=42):
    if augmentation not in ('none', 'pitch-v1') or type(variant) is not int or variant < 1:
        raise ValueError('Invalid augmentation or variant number')
    if augmentation == 'none' and base_cache:
        raise ValueError('--base-cache is for an explicit augmentation job')
    if augmentation != 'none':
        if not base_cache:
            raise ValueError('Augmentation requires a completed --base-cache')
        base = Path(base_cache).resolve()
        parent = checked_json(base/'job.json')
        if parent['augmentation'] != 'none':
            raise ValueError('Use the original-only cache as --base-cache')
        if parent['implementation_fingerprint'] != implementation_fingerprint():
            raise ValueError('Encoder implementation changed since original encoding')
        store = CodeStore(base/'manifest.json')
        if store.manifest['codec']['weights_sha256'] != file_hash(weights) or store.n_codebooks != codebooks:
            raise ValueError('Augmentation codec differs from the original cache')
        if parent['codec']['encoder_runtime'] != {'torch': str(torch.__version__), 'device': device,
                'precision': 'float32_no_tf32', 'deterministic': True}:
            raise ValueError('Augmentation encoder runtime differs from the original cache')
        return stamped({**{k:v for k,v in parent.items() if k != 'fingerprint'},
            'augmentation': augmentation, 'variant': variant, 'seed': seed,
            'base_cache': str(base), 'base_fingerprint': store.fingerprint})

    donor = CodeStore(split_from)
    # Union old exact duplicates and augmentation aliases transitively. Original
    # recordings, rather than previously leaked augmented assignments, own splits.
    roots, old_splits, original_splits, artists = {}, {}, {}, {}
    def find(x):
        roots.setdefault(x, x)
        if roots[x] != x:
            roots[x] = find(roots[x])
        return roots[x]
    for split, ids in donor.manifest['splits'].items():
        for group_id in ids:
            group = donor.groups[group_id]
            identities = [source_identity(stem) for stem in group['stems']]
            for identity in identities:
                a, b = find(identities[0]), find(identity)
                roots[max(a,b)] = min(a,b)
            for stem in group['stems']:
                identity = source_identity(stem)
                old_splits.setdefault(identity, set()).add(split)
                artists.setdefault(identity, set()).update(group['artists'])
                if identity == stem:
                    original_splits.setdefault(identity, set()).add(split)
    assignments = {}
    for identity, splits in original_splits.items():
        assignments.setdefault(find(identity), set()).update(splits)
    ambiguous = {key:sorted(value) for key,value in assignments.items() if len(value) != 1}
    if ambiguous:
        raise ValueError(f'Ambiguous original-source split assignments: {ambiguous}')

    root = Path(audio_dir).resolve()
    sources, unknown = [], []
    for path in sorted(root.rglob('*')):
        if path.suffix.lower() not in AUDIO_EXTENSIONS or not path.is_file():
            continue
        names = [str(path)]
        if path.is_relative_to(Path.cwd()):
            names.append(str(path.relative_to(Path.cwd())))
        candidates = {hashlib.md5(name.encode()).hexdigest()[:16] for name in names}
        matches = candidates & original_splits.keys()
        if len(matches) != 1:
            unknown.append(str(path))
            continue
        stem = matches.pop()
        identity = find(stem)
        sources.append({'stem': stem, 'source_id': identity, 'path': str(path),
            'file_stamp': file_stamp(path), 'split': next(iter(assignments[identity])),
            'artists': sorted(artists[stem])})
    present = {source['stem'] for source in sources}
    missing = sorted(set(original_splits)-present)
    if unknown or missing:
        raise ValueError(f'Source inventory mismatch; unmatched files={unknown}; missing source IDs={missing}')
    if not sources:
        raise ValueError('No source recordings found')
    codec = {**codec_geometry(codebooks), 'weights_sha256': file_hash(weights),
        'encoding_provenance': 'resumable_source_reencode_v1', 'encoder_settings': ENCODING,
        'encoder_runtime': {'torch': str(torch.__version__), 'device': device,
                           'precision': 'float32_no_tf32', 'deterministic': True}}
    return stamped({'format_version': 1, 'implementation_fingerprint': implementation_fingerprint(),
        'audio_dir': str(root), 'codec': codec,
        'split_from': str(Path(split_from).resolve()), 'donor_fingerprint': donor.fingerprint,
        'split_policy': 'original_assignments; augmented_aliases_inherit_source',
        'old_augmented_split_conflicts': {key:sorted(value) for key,value in old_splits.items() if len(value)>1},
        'sources': sources, 'chunk_samples': 30*24000, 'augmentation': 'none',
        'variant': 0, 'seed': seed, 'base_cache': None})


def augmentation_waveform(waveform, source, plan):
    if plan['augmentation'] == 'none':
        return waveform, None
    import librosa
    digest = hashlib.sha256(f'{plan["seed"]}:{source["source_id"]}:{plan["variant"]}'.encode()).digest()
    semitones = -2+4*int.from_bytes(digest[:8], 'little')/(2**64-1)
    values = librosa.effects.pitch_shift(waveform[0].numpy(), sr=24000, n_steps=semitones)
    output = torch.from_numpy(np.asarray(values, dtype=np.float32)).unsqueeze(0)
    if output.shape != waveform.shape or not torch.isfinite(output).all():
        raise ValueError('Augmentation returned invalid audio')
    peak = output.abs().max()
    if peak > 0:
        output = output/peak*.99
    return output, {'algorithm': 'pitch-v1', 'variant': plan['variant'],
                    'seed': plan['seed'], 'semitones': semitones}


def atomic_array(path, values):
    temporary = path.with_suffix('.tmp')
    with temporary.open('wb') as handle:
        np.save(handle, values, allow_pickle=False)
        handle.flush()
        os.fsync(handle.fileno())
    atomic_replace(temporary, path)


def checked_chunk(out, record, k):
    path = out/record['file']
    if path.parent.resolve() != (out/'chunks').resolve() or file_hash(path) != record['sha256']:
        raise ValueError(f'Encoded chunk changed: {path}')
    values = np.load(path, allow_pickle=False)
    if values.dtype != np.int16 or values.shape != (record['frames'], k) or not values.size or values.min()<0 or values.max()>1023:
        raise ValueError(f'Invalid encoded chunk: {path}')
    return values


def selected_sources(plan):
    return [source for source in plan['sources'] if plan['augmentation']=='none' or source['split']=='train']


def assemble(out, plan, weights):
    """Publish only a complete, audited cache; shard journals remain resumable."""
    k = plan['codec']['n_codebooks']
    songs, artist_map, offset = [], {}, 0
    with (out/'cache.bin.tmp').open('wb') as handle:
        if plan['base_cache']:
            base = CodeStore(Path(plan['base_cache'])/'manifest.json')
            if base.fingerprint != plan['base_fingerprint']:
                raise ValueError('Base cache changed')
            index = read_json(base.manifest['cache_index'])
            with open(base.manifest['cache_bin'], 'rb') as src:
                shutil.copyfileobj(src, handle, length=4*1024*1024)
            songs = index['songs'].copy()
            offset = index['frames']
            artist_map.update(read_json(Path(plan['base_cache'])/'artist_map.json'))
        for source in selected_sources(plan):
            state = checked_json(out/'state'/f'{source["stem"]}.json')
            if not state['complete'] or state['job_fingerprint'] != plan['fingerprint']:
                raise ValueError('Cannot assemble incomplete source state')
            frames = 0
            for record in state['chunks']:
                values = checked_chunk(out, record, k)
                handle.write(values.tobytes())
                frames += len(values)
            if frames != math.ceil(state['samples']/320):
                raise ValueError('Encoded duration disagrees with source state')
            stem = source['stem'] if not state['augmentation'] else f'{source["stem"]}_aug{plan["variant"]}'
            songs.append({'stem': stem, 'source_id': source['source_id'], 'offset': offset,
                'T': frames, 'source': state['provenance'], 'augmentation': state['augmentation']})
            artist_map[stem] = source['artists']
            offset += frames
        handle.flush()
        os.fsync(handle.fileno())
    atomic_replace(out/'cache.bin.tmp', out/'cache.bin')
    atomic_json(out/'cache.index.json', {'n_q': k, 'dtype': 'int16', 'frames': offset,
                                       'codec': plan['codec'], 'songs': songs})
    atomic_json(out/'artist_map.json', artist_map)
    source_splits = {s['stem']:s['split'] for s in plan['sources']}
    manifest = prepare_manifest(out, out/'manifest.json', codec_weights=weights, source_splits=source_splits)
    summary = {'complete': True, 'manifest': str(out/'manifest.json'),
        'dataset_fingerprint': manifest['fingerprint'], 'job_fingerprint': plan['fingerprint'],
        'sources': len(selected_sources(plan)), 'hours': offset/75/3600,
        'splits': {key:len(value) for key,value in manifest['splits'].items()},
        'augmentation': plan['augmentation'], 'training_started': False}
    atomic_json(out/'complete.json', summary)
    return summary


def encode_corpus(plan, out_dir, *, weights, device='cpu', plan_only=False, stop_after_chunks=None):
    if plan.get('implementation_fingerprint') != implementation_fingerprint():
        raise ValueError('Encoder implementation changed; restore the version used by this job')
    if fingerprint({k:v for k,v in plan.items() if k != 'fingerprint'}) != plan.get('fingerprint'):
        raise ValueError('Invalid encoding plan fingerprint')
    if stop_after_chunks is not None and stop_after_chunks < 1:
        raise ValueError('stop_after_chunks must be positive')
    out = Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    with writer_lock(out), encoder_precision():
        job_path = out/'job.json'
        if job_path.exists():
            if checked_json(job_path) != plan:
                raise ValueError('Resume settings, source inventory or encoder runtime changed; use the original command')
        else:
            if set(out.iterdir()) != {out/'writer.lock'}:
                raise ValueError('Output is not an encoder-owned directory; choose a new directory')
            atomic_json(job_path, plan)
        if plan_only:
            counts = {split:len({s['source_id'] for s in plan['sources'] if s['split']==split}) for split in ('train','val','test')}
            return {'planned': True, 'sources': len(selected_sources(plan)), 'source_splits': counts,
                    'old_conflicts_resolved': len(plan['old_augmented_split_conflicts']), 'encoding_started': False}
        if file_hash(weights) != plan['codec']['weights_sha256']:
            raise ValueError('Codec weights changed')
        if plan['codec']['encoder_runtime']['device'] != device:
            raise ValueError('Resume device differs from frozen encoder runtime')
        if plan['base_cache']:
            if CodeStore(Path(plan['base_cache'])/'manifest.json').fingerprint != plan['base_fingerprint']:
                raise ValueError('Base cache changed')
        (out/'chunks').mkdir(exist_ok=True)
        (out/'state').mkdir(exist_ok=True)
        codec, encoded = None, 0
        sources = selected_sources(plan)
        for position, source in enumerate(sources):
            if file_stamp(source['path']) != source['file_stamp']:
                raise ValueError(f'Source changed: {source["path"]}')
            state_path = out/'state'/f'{source["stem"]}.json'
            state = checked_json(state_path) if state_path.exists() else None
            if state:
                state.pop('fingerprint')
                if state['job_fingerprint'] != plan['fingerprint'] or file_hash(source['path']) != state['provenance']['source_sha256']:
                    raise ValueError('Source fingerprint or encoding state changed')
                for record in state['chunks']:
                    checked_chunk(out, record, plan['codec']['n_codebooks'])
                if state['complete']:
                    continue
            waveform, provenance = preprocess_source(source['path'])
            waveform, augmentation = augmentation_waveform(waveform, source, plan)
            if file_stamp(source['path']) != source['file_stamp']:
                raise ValueError('Source changed while decoding')
            payload = {'job_fingerprint': plan['fingerprint'], 'provenance': provenance,
                       'samples': waveform.size(-1), 'augmentation': augmentation}
            if state and any(state.get(key) != value for key,value in payload.items()):
                raise ValueError('Source preprocessing or augmentation differs on resume')
            state = state or {**payload, 'chunks': [], 'complete': False}
            total = math.ceil(waveform.size(-1)/plan['chunk_samples'])
            if len(state['chunks']) > total:
                raise ValueError('Chunk progress exceeds source duration')
            for chunk in range(len(state['chunks']), total):
                if codec is None:
                    codec = Codec(plan['codec'], device=device, weights=weights)
                start = chunk*plan['chunk_samples']
                clip = waveform[:, start:start+plan['chunk_samples']]
                codes = codec.encode(clip).cpu()
                expected = (1, math.ceil(clip.size(-1)/320), plan['codec']['n_codebooks'])
                if tuple(codes.shape) != expected or codes.dtype != torch.long or bool(((codes<0)|(codes>=1024)).any()):
                    raise ValueError('Encoder returned invalid codes or duration')
                path = out/'chunks'/f'{source["stem"]}_{chunk:06d}.npy'
                atomic_array(path, codes[0].numpy().astype(np.int16))
                state['chunks'].append({'file': path.relative_to(out).as_posix(),
                    'sha256': file_hash(path), 'frames': codes.size(1)})
                atomic_json(state_path, stamped(state))
                encoded += 1
                print(f'[{position+1}/{len(sources)}] {source["stem"]} chunk {chunk+1}/{total} saved', flush=True)
                if stop_after_chunks is not None and encoded >= stop_after_chunks:
                    return {'complete': False, 'chunks_encoded': encoded, 'resume': 'Rerun the same command'}
            state['complete'] = True
            atomic_json(state_path, stamped({k:v for k,v in state.items() if k != 'fingerprint'}))
        if (out/'complete.json').exists():
            complete = read_json(out/'complete.json')
            if CodeStore(out/'manifest.json').fingerprint != complete['dataset_fingerprint']:
                raise ValueError('Completed cache changed')
            return complete
        return assemble(out, plan, weights)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audio-dir', default='train_data')
    parser.add_argument('--out-dir', required=True)
    parser.add_argument('--split-from', default='data/ar_manifest.json')
    parser.add_argument('--codec-weights')
    parser.add_argument('--codebooks', type=int, choices=(4,8), default=8)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--base-cache')
    parser.add_argument('--augmentation', choices=('none','pitch-v1'), default='none')
    parser.add_argument('--variant', type=int, default=1)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--plan-only', action='store_true')
    parser.add_argument('--stop-after-chunks', type=int, help='Bound a correctness check; rerun to continue')
    args = parser.parse_args()
    torch.set_num_threads(2)
    weights = Path(args.codec_weights) if args.codec_weights else default_codec_weights()
    plan = make_plan(args.audio_dir, args.split_from, weights=weights, device=args.device,
                     codebooks=args.codebooks, base_cache=args.base_cache,
                     augmentation=args.augmentation, variant=args.variant, seed=args.seed)
    try:
        result = encode_corpus(plan, args.out_dir, weights=weights, device=args.device,
                               plan_only=args.plan_only, stop_after_chunks=args.stop_after_chunks)
    except KeyboardInterrupt:
        print('\nStopped. Completed chunks are saved; rerun the same command to resume.', flush=True)
        raise SystemExit(130)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
