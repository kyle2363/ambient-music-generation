"""Add new recordings to a completed cache without re-encoding its sources.

Writes a separate resumable dataset. Existing jobs and encoder implementations
remain unchanged, including their strict resumption fingerprints.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import hashlib
import os
from pathlib import Path
import shutil

import torch

from . import encode
from .data import CodeStore, atomic_json, default_codec_weights, file_hash

# This version differs only in repeating already completed copy checks on
# resume. Input assignments and the frozen audio encoder are identical. Full
# plan equality (apart from this operational adapter hash) remains mandatory.
COMPATIBLE_IMPLEMENTATIONS = {'62b1adbc822c15bb566c8ff6d42ad573e181d612da9df4163dd0bd72d184ac16'}

IO_WORKERS = min(24, os.cpu_count() or 1)


def extension_plan(base_dir, audio_dir, *, weights, device='cuda'):
    base = Path(base_dir).resolve()
    parent = encode.checked_json(base/'job.json')
    complete = encode.read_json(base/'complete.json')
    store = CodeStore(base/'manifest.json')
    if not complete['complete'] or complete['dataset_fingerprint'] != store.fingerprint:
        raise ValueError('Base cache is not complete or its fingerprint changed')
    if parent['augmentation'] != 'none' or parent['base_cache']:
        raise ValueError('Extend an original-only cache')
    if parent['implementation_fingerprint'] != encode.implementation_fingerprint():
        raise ValueError('Original encoder implementation changed')
    if parent['codec']['weights_sha256'] != file_hash(weights) or parent['codec']['encoder_runtime']['device'] != device:
        raise ValueError('Use the same codec weights and device as the completed cache')
    root = Path(audio_dir).resolve()
    if str(root) != parent['audio_dir']:
        raise ValueError('Use the original audio directory')
    known = {s['path']:s for s in parent['sources']}
    inventory = {str(p.resolve()):p.resolve() for p in root.rglob('*')
                 if p.is_file() and p.suffix.lower() in encode.AUDIO_EXTENSIONS}
    missing = set(known)-set(inventory)
    changed = [path for path in known if path in inventory and encode.file_stamp(path) != known[path]['file_stamp']]
    if missing or changed:
        raise ValueError(f'Original sources missing or changed: {sorted(missing)}, {changed}')
    hashes = {}
    def read_state(source):
        state = encode.checked_json(base/'state'/f'{source["stem"]}.json')
        if not state['complete'] or state['job_fingerprint'] != parent['fingerprint']:
            raise ValueError('Base source journal is incomplete or belongs to another job')
        return state
    with ThreadPoolExecutor(max_workers=IO_WORKERS) as pool:
        for source, state in zip(parent['sources'], pool.map(read_state, parent['sources'])):
            hashes.setdefault(state['provenance']['source_sha256'], []).append(source)
    additions = []
    stems = {s['stem'] for s in parent['sources']}
    for path_str in sorted(set(inventory)-set(known)):
        path = inventory[path_str]
        stamp = encode.file_stamp(path)
        sha = file_hash(path)
        if encode.file_stamp(path) != stamp:
            raise ValueError('New recording changed during hashing')
        name = str(path.relative_to(Path.cwd())) if path.is_relative_to(Path.cwd()) else str(path)
        stem = hashlib.md5(name.encode()).hexdigest()[:16]
        if stem in stems:
            raise ValueError('New source stem collides with an existing recording')
        stems.add(stem)
        duplicates = hashes.get(sha, [])
        if duplicates:
            if len({s['split'] for s in duplicates}) != 1:
                raise ValueError('Exact duplicate source has ambiguous existing splits')
            identity, split = duplicates[0]['source_id'], duplicates[0]['split']
        else:
            identity = 'source_'+sha
            bucket = int(hashlib.sha256(f'{parent["seed"]}:{sha}'.encode()).hexdigest(), 16)%1000
            split = 'train' if bucket<900 else 'val' if bucket<950 else 'test'
        source = {'stem': stem, 'source_id': identity, 'path': path_str,
            'file_stamp': stamp, 'split': split, 'artists': [], 'content_sha256': sha}
        additions.append(source)
        hashes.setdefault(sha, []).append(source)
    if not additions:
        raise ValueError('No new recordings found')
    return encode.stamped({**{k:v for k,v in parent.items() if k != 'fingerprint'},
        'sources': parent['sources']+additions,
        'extension': {'base_dir': str(base), 'base_dataset_fingerprint': store.fingerprint,
                      'base_job_fingerprint': parent['fingerprint'], 'original_sources': len(known),
                      'new_sources': len(additions), 'implementation': file_hash(__file__)}})


def seed_completed_work(plan, out_dir):
    """Reuse immutable committed arrays via hard links (copy if unavailable)."""
    out = Path(out_dir).resolve()
    base = Path(plan['extension']['base_dir'])
    out.mkdir(parents=True, exist_ok=True)
    with encode.writer_lock(base), encode.writer_lock(out):
        if encode.checked_json(base/'job.json')['fingerprint'] != plan['extension']['base_job_fingerprint']:
            raise ValueError('Base job changed')
        if (out/'job.json').exists():
            if encode.checked_json(out/'job.json') != plan:
                raise ValueError('Extension inventory or settings changed; use the original extension command')
        else:
            if set(out.iterdir()) != {out/'writer.lock'}:
                raise ValueError('Choose a new output directory for the expanded cache')
            atomic_json(out/'job.json', plan)
        (out/'chunks').mkdir(exist_ok=True)
        (out/'state').mkdir(exist_ok=True)
        for source in plan['sources'][:plan['extension']['original_sources']]:
            destination = out/'state'/f'{source["stem"]}.json'
            state = encode.checked_json(base/'state'/f'{source["stem"]}.json')
            cloned = encode.stamped({**{k:v for k,v in state.items() if k != 'fingerprint'},
                                    'job_fingerprint': plan['fingerprint']})
            if destination.exists():
                if encode.checked_json(destination) != cloned:
                    raise ValueError('Reused source journal changed')
                # encode_corpus rechecks every referenced chunk and source hash.
                # Do not repeat the initial base/copy validation on each resume.
                continue
            for record in state['chunks']:
                encode.checked_chunk(base, record, plan['codec']['n_codebooks'])
                target, origin = out/record['file'], base/record['file']
                if not target.exists():
                    try:
                        os.link(origin, target)
                    except OSError:
                        temporary = target.with_suffix('.seed.tmp')
                        shutil.copyfile(origin, temporary)
                        encode.atomic_replace(temporary, target)
                encode.checked_chunk(out, record, plan['codec']['n_codebooks'])
            atomic_json(destination, cloned)


def resume_plan(plan, out_dir):
    path = Path(out_dir)/'job.json'
    if not path.exists():
        return plan
    saved = encode.checked_json(path)
    previous = saved.get('extension', {}).get('implementation')
    if previous in COMPATIBLE_IMPLEMENTATIONS:
        candidate = encode.stamped({**{k:v for k,v in plan.items() if k!='fingerprint'},
            'extension': {**plan['extension'], 'implementation': previous}})
    else:
        candidate = plan
    if candidate != saved:
        raise ValueError('Extension inventory or settings changed; use the original extension command')
    return saved


@contextmanager
def verified_inputs(plan, out_dir):
    """Verify immutable input in parallel, then reuse it without repeated reads.

    Hashes are always checked first. Cached values are invalidated by file-stat
    changes and read-only arrays prevent accidental mutation during assembly.
    The audio encoder and its numerical settings are unchanged.
    """
    out = Path(out_dir).resolve()
    reader, hasher = encode.checked_chunk, encode.file_hash
    chunks, sources = {}, {}
    originals = plan['sources'][:plan['extension']['original_sources']]
    def journal(source):
        state = encode.checked_json(out/'state'/f'{source["stem"]}.json')
        if not state['complete'] or state['job_fingerprint'] != plan['fingerprint']:
            raise ValueError('Reused source journal is invalid')
        return source, state
    with ThreadPoolExecutor(max_workers=IO_WORKERS) as pool:
        states = list(pool.map(journal, originals))
        records = {}
        for source, state in states:
            for record in state['chunks']:
                key = str(out/record['file'])
                if key in records and records[key] != record:
                    raise ValueError('Conflicting chunk records')
                records[key] = record
        needed = sum(r['frames']*plan['codec']['n_codebooks']*2 for r in records.values())
        if needed > 2*1024**3:
            # Preserve bounded RAM on larger corpora; the core reader verifies
            # arrays normally. Source hashing still benefits from parallel work.
            records = {}
        def verify_source(item):
            source, state = item
            stamp = encode.file_stamp(source['path'])
            if stamp != source['file_stamp']:
                raise ValueError(f'Source changed: {source["path"]}')
            actual = hasher(source['path'])
            if actual != state['provenance']['source_sha256'] or encode.file_stamp(source['path']) != stamp:
                raise ValueError('Source fingerprint changed')
            return source['path'], (stamp, actual)
        print(f'Parallel verification: {len(states)} sources, {len(records)} chunks, {IO_WORKERS} workers', flush=True)
        for path, value in pool.map(verify_source, states):
            sources[path] = value
        def verify_chunk(item):
            path, record = item
            stamp = encode.file_stamp(path)
            values = reader(out, record, plan['codec']['n_codebooks'])
            if encode.file_stamp(path) != stamp:
                raise ValueError('Chunk changed during verification')
            values.setflags(write=False)
            return path, (stamp, record, values)
        for i, (path, value) in enumerate(pool.map(verify_chunk, records.items()), 1):
            chunks[path] = value
            if i%5000 == 0:
                print(f'Verified {i}/{len(records)} reused chunks', flush=True)
    def cached_hash(path):
        key = str(Path(path))
        saved = sources.get(key)
        if saved and encode.file_stamp(path) == saved[0]:
            return saved[1]
        return hasher(path)
    def cached_chunk(root, record, k):
        path = str(Path(root)/record['file'])
        saved = chunks.get(path)
        if saved and saved[1] == record and saved[2].shape == (record['frames'],k) and encode.file_stamp(path) == saved[0]:
            return saved[2]
        return reader(root, record, k)
    encode.checked_chunk, encode.file_hash = cached_chunk, cached_hash
    print('Reused input verified; encoding additions', flush=True)
    try:
        yield
    finally:
        encode.checked_chunk, encode.file_hash = reader, hasher


def extend_cache(base_dir, audio_dir, out_dir, *, weights, device='cuda', plan_only=False,
                 stop_after_chunks=None):
    if Path(out_dir).resolve() == Path(base_dir).resolve():
        raise ValueError('Expanded output must be separate from the base cache')
    plan = extension_plan(base_dir, audio_dir, weights=weights, device=device)
    plan = resume_plan(plan, out_dir)
    if plan_only:
        added = plan['sources'][plan['extension']['original_sources']:]
        return {'new_sources': len(added), 'new_splits': {s:sum(x['split']==s for x in added)
                for s in ('train','val','test')}, 'encoding_started': False}
    seed_completed_work(plan, out_dir)
    with verified_inputs(plan, out_dir):
        result = encode.encode_corpus(plan, out_dir, weights=weights, device=device,
                                       stop_after_chunks=stop_after_chunks)
    return {**result, 'added_sources': plan['extension']['new_sources'], 'base_preserved': True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-cache', required=True)
    parser.add_argument('--audio-dir', default='train_data')
    parser.add_argument('--out-dir', required=True)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--codec-weights')
    parser.add_argument('--plan-only', action='store_true')
    parser.add_argument('--stop-after-chunks', type=int)
    args = parser.parse_args()
    torch.set_num_threads(2)
    weights = Path(args.codec_weights) if args.codec_weights else default_codec_weights()
    try:
        result = extend_cache(args.base_cache, args.audio_dir, args.out_dir, weights=weights,
            device=args.device, plan_only=args.plan_only, stop_after_chunks=args.stop_after_chunks)
    except KeyboardInterrupt:
        print('\nStopped. Rerun the same extension command to resume.', flush=True)
        raise SystemExit(130)
    import json
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
