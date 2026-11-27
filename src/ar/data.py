from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import re
import time

import numpy as np
import torch

from .codecs import DAC, codec_geometry, default_codec_weights, validate_codec_metadata  # noqa: F401 (re-exported)

CODEC = codec_geometry(4, DAC)


def file_hash(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(4*1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def source_identity(stem):
    """Legacy augmentation aliases refer to the original source, not a new song."""
    return re.sub(r'(?:_aug\d+)+$', '', stem)


def atomic_replace(temporary, path):
    # Windows antivirus/indexing can briefly deny replacement of a closed file.
    # Retry the atomic operation; never unlink the previous completed state.
    for attempt in range(8):
        try:
            Path(temporary).replace(path)
            return
        except PermissionError as exc:
            if attempt == 7 or getattr(exc, 'winerror', None) not in (5, 32, 33):
                raise
            time.sleep(.025*2**attempt)


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name+'.tmp')
    with temporary.open('w', encoding='utf-8') as handle:
        handle.write(json.dumps(value, indent=2, ensure_ascii=False))
        handle.flush()
        import os
        os.fsync(handle.fileno())
    atomic_replace(temporary, path)


def prepare_manifest(cache_dir, out, *, codec_weights=None, seed=42, split_from=None, source_splits=None):
    if split_from is not None and source_splits is not None:
        raise ValueError('Provide one split assignment source')
    root = Path(cache_dir).resolve()
    bin_path, index_path = root/'cache.bin', root/'cache.index.json'
    meta = json.loads(index_path.read_text(encoding='utf-8'))
    codec = meta.get('codec')
    codec_model = codec.get('model', DAC) if codec else DAC
    weights = Path(codec_weights) if codec_weights else default_codec_weights(codec_model)
    if not weights.is_file():
        raise ValueError('Codec weights are required; provide --codec-weights')
    k = codec_geometry(meta.get('n_q'), codec_model)['n_codebooks']
    vocab = codec_geometry(k, codec_model)['vocab_size']
    if meta.get('dtype', 'int16') != 'int16':
        raise ValueError('Expected int16 code cache')
    if codec is not None:
        if validate_codec_metadata(codec) != k or codec.get('weights_sha256') != file_hash(weights):
            raise ValueError('Cache codec or weights fingerprint disagrees with index')
    elif k == 8:
        raise ValueError('Eight-codebook caches require encoder provenance and codec metadata')
    frames = meta.get('frames')
    if not isinstance(frames, int) or frames < 1 or bin_path.stat().st_size != frames*k*2:
        raise ValueError('Cache byte size does not match index')
    songs = meta.get('songs', [])
    if not songs:
        raise ValueError('Cache has no songs')
    artist_path = root/'artist_map.json'
    artists = json.loads(artist_path.read_text(encoding='utf-8')) if artist_path.exists() else {}
    array = np.memmap(bin_path, dtype=np.int16, mode='r', shape=(frames, k))
    groups = {}
    offset = 0
    for song in songs:
        t = song.get('T')
        stem = song.get('stem')
        if not isinstance(t, int) or t < 1 or song.get('offset') != offset or offset+t > frames:
            raise ValueError('Invalid, overlapping, or noncontiguous cache offsets')
        if not isinstance(stem, str) or not stem:
            raise ValueError('Cache stems must be nonempty strings')
        payload = array[offset:offset+t]
        if payload.min() < 0 or payload.max() >= vocab:
            raise ValueError(f'Invalid codec code in cache song {stem}')
        sha = hashlib.sha256(payload).hexdigest()
        labels = artists.get(stem, [])
        labels = [labels] if isinstance(labels, str) else labels
        if not isinstance(labels, list) or not all(isinstance(x, str) for x in labels):
            raise ValueError('Artist labels must be strings')
        group = groups.setdefault(sha, {'id': sha, 'offset': offset, 'frames': t,
                                        'stems': [], 'artists': [], 'entries': []})
        group['entries'].append({'offset': offset, 'frames': t, 'stem': stem,
            'source_id': song.get('source_id', source_identity(stem)),
            'augmentation': song.get('augmentation')})
        group['stems'].append(stem)
        group['artists'] = sorted(set(group['artists']) | {x for x in labels if x != '__unknown__'})
        offset += t
    if offset != frames:
        raise ValueError('Song frames do not exhaust the cache')
    # The legacy cache also contains differently encoded entries with the same
    # source stem. Union those identities transitively with exact-code duplicates.
    # Keep the earliest cached representative; never put variants in two splits.
    unique_payloads = len(groups)
    parents = {sha: sha for sha in groups}
    def find(sha):
        while parents[sha] != sha:
            parents[sha] = parents[parents[sha]]
            sha = parents[sha]
        return sha
    owners = {}
    for sha, group in groups.items():
        for stem in (entry['source_id'] for entry in group['entries']):
            if stem in owners:
                a, b = find(sha), find(owners[stem])
                parents[max(a, b)] = min(a, b)
            owners[stem] = sha
    components = {}
    for sha, group in groups.items():
        components.setdefault(find(sha), []).append((sha, group))
    merged = {}
    for identity, members in components.items():
        entries = [entry for _, g in members for entry in g['entries']]
        originals = [entry for entry in entries if not entry['augmentation']]
        representative = min(originals or entries, key=lambda e: e['offset'])
        merged[identity] = {'offset': representative['offset'], 'frames': representative['frames'], 'id': identity,
            'stems': sorted({stem for _, g in members for stem in g['stems']}),
            'artists': sorted({artist for _, g in members for artist in g['artists']}),
            'payload_hashes': sorted(sha for sha, _ in members)}
        # Explicit new augmentation entries are train-only alternatives, while
        # evaluation always reads the original representative. Legacy entries
        # without augmentation provenance are grouped but never silently sampled.
        variants = [e for e in entries if e['augmentation']]
        if variants:
            merged[identity]['variants'] = variants
    groups = merged
    ids = sorted(groups)
    random.Random(seed).shuffle(ids)
    n_train, n_val = math.floor(len(ids)*.90), math.floor(len(ids)*.05)
    if split_from is None and source_splits is None and min(n_train, n_val, len(ids)-n_train-n_val) <= 0:
        raise ValueError('At least 20 unique songs are required for the 90/5/5 split')
    splits = {'train': ids[:n_train], 'val': ids[n_train:n_train+n_val],
              'test': ids[n_train+n_val:]}
    transfer = None
    if split_from is not None or source_splits is not None:
        owners = {}
        if source_splits is not None:
            if any(split not in ('train', 'val', 'test') for split in source_splits.values()):
                raise ValueError('Invalid source split assignment')
            owners = {stem: {split} for stem, split in source_splits.items()}
        else:
            previous = CodeStore(split_from)
            for split, group_ids in previous.manifest['splits'].items():
                for group_id in group_ids:
                    for stem in previous.groups[group_id]['stems']:
                        owners.setdefault(stem, set()).add(split)
        splits = {name: [] for name in ('train', 'val', 'test')}
        for group_id in sorted(groups):
            stems = [source_identity(stem) for stem in groups[group_id]['stems']]
            matches = set().union(*(owners.get(stem, set()) for stem in stems))
            if any(stem not in owners for stem in stems) or len(matches) != 1:
                raise ValueError(f'Missing or ambiguous source split match: {stems}')
            splits[matches.pop()].append(group_id)
        if not all(splits.values()):
            raise ValueError('Transferred cache must include train, val and test sources')
        transfer = ({'assignments_fingerprint': fingerprint(source_splits), 'matching': 'frozen_source_identity'}
                    if source_splits is not None else
                    {'manifest_fingerprint': previous.fingerprint, 'matching': 'source_stem',
                     'subset': len(groups) != len(previous.groups)})
    if any(groups[group_id].get('variants') for split in ('val', 'test') for group_id in splits[split]):
        raise ValueError('Augmented variants are allowed only in training sources')
    codec = codec or {**codec_geometry(k), 'weights_sha256': file_hash(weights),
                       'encoding_provenance': 'legacy_import_unverified'}
    payload = {'format_version': 2, 'cache_sha256': file_hash(bin_path),
               'index_sha256': file_hash(index_path), 'dtype': 'int16', 'frames': frames,
               'codec': codec, 'seed': seed, 'groups': sorted(groups.values(), key=lambda x: x['id']),
               'splits': splits, 'deduplication': {'input_entries': len(songs),
                    'unique_encoded_payloads': unique_payloads, 'unique_source_groups': len(groups),
                    'representative': 'earliest_cache_offset'}}
    if transfer is not None:
        payload['split_transfer'] = transfer
    manifest = {**payload, 'fingerprint': fingerprint(payload),
                'cache_bin': str(bin_path), 'cache_index': str(index_path)}
    atomic_json(out, manifest)
    return manifest


def edge_weight(before_seconds, after_seconds, floor, start_seconds, end_seconds, end_floor=None):
    """Acceptance weight of a crop with `before_seconds` of song before it and
    `after_seconds` after it: smoothstep ramps from `floor` at an edge to 1 once
    the crop is `start_seconds`/`end_seconds` away from that edge. `end_floor`
    sets a different floor for the end ramp (default: `floor`)."""
    def ramp(distance, width, low):
        if width <= 0:
            return 1.0
        t = min(1.0, max(0.0, distance/width))
        return low + (1-low)*t*t*(3-2*t)
    return (ramp(before_seconds, start_seconds, floor) *
            ramp(after_seconds, end_seconds, floor if end_floor is None else end_floor))


class CodeStore:
    def __init__(self, manifest_path, *, verify_hashes=True):
        self.path = Path(manifest_path)
        self.manifest = json.loads(self.path.read_text(encoding='utf-8'))
        m = self.manifest
        expected = {k: v for k, v in m.items() if k not in ('fingerprint', 'cache_bin', 'cache_index')}
        if m.get('format_version') != 2 or fingerprint(expected) != m.get('fingerprint'):
            raise ValueError('Manifest version or fingerprint is invalid')
        self.n_codebooks = validate_codec_metadata(m['codec'])
        self.vocab_size = m['codec']['vocab_size']
        self.frame_rate = m['codec']['frame_rate']
        physical_codebooks = self.n_codebooks
        projection = m.get('codebook_projection')
        if projection is not None:
            physical_codebooks = projection['source_n_codebooks']
            if physical_codebooks != 8 or self.n_codebooks != 2:
                raise ValueError('Only the first two streams of a DAC8 cache may be projected')
            original = {**expected, 'codec': {**m['codec'], 'n_codebooks': physical_codebooks}}
            original.pop('codebook_projection')
            if fingerprint(original) != projection['source_fingerprint']:
                raise ValueError('Codebook projection source fingerprint disagrees')
        if Path(m['cache_bin']).stat().st_size != m['frames']*physical_codebooks*2:
            raise ValueError('Cache size changed after preparation')
        if verify_hashes and (file_hash(m['cache_bin']) != m['cache_sha256'] or
                              file_hash(m['cache_index']) != m['index_sha256']):
            raise ValueError('Cache contents changed after preparation')
        self.groups = {g['id']: g for g in m['groups']}
        flattened = [i for split in m['splits'].values() for i in split]
        if set(m['splits']) != {'train', 'val', 'test'} or len(flattened) != len(set(flattened)) or set(flattened) != set(self.groups):
            raise ValueError('Manifest splits must partition the unique songs')
        if any(self.groups[g].get('variants') for split in ('val','test') for g in m['splits'][split]):
            raise ValueError('Augmented variants are allowed only in training sources')
        self.array = np.memmap(m['cache_bin'], dtype=np.int16, mode='r',
                               shape=(m['frames'], physical_codebooks))[:, :self.n_codebooks]

    @property
    def fingerprint(self):
        return self.manifest['fingerprint']

    def crop(self, group_id, start, frames, variant=0):
        group = self.groups[group_id]
        if type(variant) is not int or not 0 <= variant <= len(group.get('variants', [])):
            raise ValueError('Invalid source variant')
        if variant:
            group = group['variants'][variant-1]
        if start < 0 or start >= group['frames'] or frames < 1:
            raise ValueError('Crop descriptor is outside the song')
        n = min(frames, group['frames']-start)
        result = torch.full((frames, self.n_codebooks), self.vocab_size, dtype=torch.long)
        result[:n] = torch.from_numpy(np.array(self.array[group['offset']+start:group['offset']+start+n], dtype=np.int64))
        return result, n

    def batch(self, descriptors, frames):
        clips = [self.crop(d['group'], d['start'], frames, d.get('variant', 0)) for d in descriptors]
        if not clips:
            raise ValueError('An empty batch is invalid')
        return torch.stack([x for x, _ in clips]), torch.tensor([n for _, n in clips], dtype=torch.long)

    def training_descriptors(self, *, seed, microstep, batch_size, frames,
                             fixed_groups=0, fixed_start=750, by_duration=False,
                             edge_floor=1.0, edge_start_seconds=0.0, edge_end_seconds=0.0,
                             exclude_end_seconds=0.0, edge_end_floor=None):
        """by_duration picks a source with probability proportional to its length,
        so every minute of audio is equally likely (default: uniform per source).
        edge_floor < 1 softly down-weights crop starts near the song edges (see
        edge_weight); the source choice is unchanged, only the position within it.
        exclude_end_seconds > 0 is a hard cutoff: no crop reaches the last that
        many seconds of its recording, and recordings too short to hold one full
        crop before the cutoff are never drawn. Edge weighting then measures the
        end distance from the cutoff. Zero reproduces the schedule exactly.
        edge_end_floor gives the end ramp its own floor (None: edge_floor), so a
        hard cutoff can be followed by an S-curve that starts near zero."""
        ids = self.manifest['splits']['train']
        cut = round(exclude_end_seconds*self.frame_rate)
        if cut < 0:
            raise ValueError('exclude_end_seconds cannot be negative')
        if cut and not fixed_groups:
            cache = self.__dict__.setdefault('_eligible', {})
            if (frames, cut) not in cache:
                import itertools
                eligible = [g for g in ids if self.groups[g]['frames'] >= frames+cut]
                if not eligible:
                    raise ValueError('No training recording is long enough for a crop before the end cutoff')
                cache[frames, cut] = (eligible, list(itertools.accumulate(self.groups[g]['frames'] for g in eligible)))
            ids, duration_cdf = cache[frames, cut]
        elif by_duration:
            if not hasattr(self, '_duration_cdf'):
                import itertools
                self._duration_cdf = list(itertools.accumulate(self.groups[g]['frames'] for g in ids))
            duration_cdf = self._duration_cdf
        fixed = sorted(ids)[:fixed_groups] if fixed_groups else None
        if fixed_groups > len(ids):
            raise ValueError('Too many fixed groups requested')
        result = []
        for slot in range(batch_size):
            if fixed:
                group_id = fixed[slot % len(fixed)]
                start = min(fixed_start, max(0, self.groups[group_id]['frames']-frames))
            else:
                digest = hashlib.blake2b(f'{seed}:{microstep}:{slot}'.encode(), digest_size=16).digest()
                rng = random.Random(int.from_bytes(digest, 'little'))
                if by_duration:
                    import bisect
                    position = rng.random()*duration_cdf[-1]
                    group_id = ids[bisect.bisect_right(duration_cdf, position)]
                else:
                    group_id = rng.choice(ids)
                last = max(0, self.groups[group_id]['frames']-frames-cut)
                start = rng.randint(0, last)
                if (edge_floor < 1 or (edge_end_floor is not None and edge_end_floor < 1)) and last > 0:
                    # Rejection sampling with the slot's own RNG: deterministic, and
                    # the accept test never runs when the feature is off.
                    for _ in range(10000):
                        weight = edge_weight(start/self.frame_rate, (last-start)/self.frame_rate,
                                             edge_floor, edge_start_seconds, edge_end_seconds, edge_end_floor)
                        if rng.random() < weight:
                            break
                        start = rng.randint(0, last)
            descriptor = {'group': group_id, 'start': start}
            variants = self.groups[group_id].get('variants', [])
            if variants and not fixed:
                # Separate RNG leaves the original source schedule unchanged.
                variant_rng = random.Random(f'variant:{seed}:{microstep}:{slot}')
                variant = variant_rng.randrange(len(variants)+1)
                if variant:
                    descriptor['variant'] = variant
                    descriptor['start'] = variant_rng.randint(0, max(0, variants[variant-1]['frames']-frames-cut))
            result.append(descriptor)
        return result

    def evaluation_descriptors(self, split, frames):
        if split not in ('val', 'test'):
            raise ValueError('Evaluation split must be val or test')
        return [{'group': g, 'start': int(max(0, self.groups[g]['frames']-frames)*fraction)}
                for g in sorted(self.manifest['splits'][split]) for fraction in (.1, .5, .9)]


def main():
    parser = argparse.ArgumentParser(description='Audit and import a legacy DAC cache without modifying it')
    parser.add_argument('--cache-dir', default='data/encoded_cache')
    parser.add_argument('--out', default='data/ar_manifest.json')
    parser.add_argument('--codec-weights')
    parser.add_argument('--split-from', help='Carry over split membership by source identity')
    args = parser.parse_args()
    m = prepare_manifest(args.cache_dir, args.out, codec_weights=args.codec_weights, split_from=args.split_from)
    print(json.dumps({'manifest': args.out, 'fingerprint': m['fingerprint'],
                      'unique_songs': len(m['groups']),
                      'unique_hours': sum(g['frames'] for g in m['groups'])/m['codec']['frame_rate']/3600,
                      'splits': {k: len(v) for k, v in m['splits'].items()}}, indent=2))


if __name__ == '__main__':
    main()
