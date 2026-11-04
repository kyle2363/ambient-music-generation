from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import random

import numpy as np
import torch

CODEC = {'sample_rate': 24000, 'frame_rate': 75, 'hop_length': 320,
         'n_codebooks': 4, 'vocab_size': 1024, 'model': 'dac_24khz_8kbps_0.0.4'}


def file_hash(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(4*1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name+'.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding='utf-8')
    temporary.replace(path)


def default_codec_weights():
    return Path.home()/'.cache/descript/dac/weights_24khz_8kbps_0.0.4.pth'


def prepare_manifest(cache_dir, out, *, codec_weights=None, seed=42):
    root = Path(cache_dir).resolve()
    bin_path, index_path = root/'cache.bin', root/'cache.index.json'
    weights = Path(codec_weights) if codec_weights else default_codec_weights()
    if not weights.is_file():
        raise ValueError('Cached 24 kHz DAC weights are required; provide --codec-weights')
    meta = json.loads(index_path.read_text(encoding='utf-8'))
    if meta.get('n_q') != 4 or meta.get('dtype', 'int16') != 'int16':
        raise ValueError('Expected four-codebook int16 DAC cache')
    frames = meta.get('frames')
    if not isinstance(frames, int) or frames < 1 or bin_path.stat().st_size != frames*4*2:
        raise ValueError('Cache byte size does not match index')
    songs = meta.get('songs', [])
    if not songs:
        raise ValueError('Cache has no songs')
    artist_path = root/'artist_map.json'
    artists = json.loads(artist_path.read_text(encoding='utf-8')) if artist_path.exists() else {}
    array = np.memmap(bin_path, dtype=np.int16, mode='r', shape=(frames, 4))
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
        if payload.min() < 0 or payload.max() > 1023:
            raise ValueError(f'Invalid DAC code in cache song {stem}')
        sha = hashlib.sha256(payload).hexdigest()
        labels = artists.get(stem, [])
        labels = [labels] if isinstance(labels, str) else labels
        if not isinstance(labels, list) or not all(isinstance(x, str) for x in labels):
            raise ValueError('Artist labels must be strings')
        group = groups.setdefault(sha, {'id': sha, 'offset': offset, 'frames': t,
                                        'stems': [], 'artists': []})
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
        for stem in group['stems']:
            if stem in owners:
                a, b = find(sha), find(owners[stem])
                parents[max(a, b)] = min(a, b)
            owners[stem] = sha
    components = {}
    for sha, group in groups.items():
        components.setdefault(find(sha), []).append((sha, group))
    merged = {}
    for identity, members in components.items():
        representative = min((g for _, g in members), key=lambda g: g['offset'])
        merged[identity] = {**representative, 'id': identity,
            'stems': sorted({stem for _, g in members for stem in g['stems']}),
            'artists': sorted({artist for _, g in members for artist in g['artists']}),
            'payload_hashes': sorted(sha for sha, _ in members)}
    groups = merged
    ids = sorted(groups)
    random.Random(seed).shuffle(ids)
    n_train, n_val = math.floor(len(ids)*.90), math.floor(len(ids)*.05)
    if min(n_train, n_val, len(ids)-n_train-n_val) <= 0:
        raise ValueError('At least 20 unique songs are required for the 90/5/5 split')
    splits = {'train': ids[:n_train], 'val': ids[n_train:n_train+n_val],
              'test': ids[n_train+n_val:]}
    codec = {**CODEC, 'weights_sha256': file_hash(weights),
             'encoding_provenance': 'legacy_import_unverified'}
    payload = {'format_version': 2, 'cache_sha256': file_hash(bin_path),
               'index_sha256': file_hash(index_path), 'dtype': 'int16', 'frames': frames,
               'codec': codec, 'seed': seed, 'groups': sorted(groups.values(), key=lambda x: x['id']),
               'splits': splits, 'deduplication': {'input_entries': len(songs),
                    'unique_encoded_payloads': unique_payloads, 'unique_source_groups': len(groups),
                    'representative': 'earliest_cache_offset'}}
    manifest = {**payload, 'fingerprint': fingerprint(payload),
                'cache_bin': str(bin_path), 'cache_index': str(index_path)}
    atomic_json(out, manifest)
    return manifest


class CodeStore:
    def __init__(self, manifest_path, *, verify_hashes=True):
        self.path = Path(manifest_path)
        self.manifest = json.loads(self.path.read_text(encoding='utf-8'))
        m = self.manifest
        expected = {k: v for k, v in m.items() if k not in ('fingerprint', 'cache_bin', 'cache_index')}
        if m.get('format_version') != 2 or fingerprint(expected) != m.get('fingerprint'):
            raise ValueError('Manifest version or fingerprint is invalid')
        if any(m['codec'].get(k) != v for k, v in CODEC.items()):
            raise ValueError('Manifest codec does not match AR v2')
        if Path(m['cache_bin']).stat().st_size != m['frames']*4*2:
            raise ValueError('Cache size changed after preparation')
        if verify_hashes and (file_hash(m['cache_bin']) != m['cache_sha256'] or
                              file_hash(m['cache_index']) != m['index_sha256']):
            raise ValueError('Cache contents changed after preparation')
        self.groups = {g['id']: g for g in m['groups']}
        flattened = [i for split in m['splits'].values() for i in split]
        if set(m['splits']) != {'train', 'val', 'test'} or len(flattened) != len(set(flattened)) or set(flattened) != set(self.groups):
            raise ValueError('Manifest splits must partition the unique songs')
        self.array = np.memmap(m['cache_bin'], dtype=np.int16, mode='r', shape=(m['frames'], 4))

    @property
    def fingerprint(self):
        return self.manifest['fingerprint']

    def crop(self, group_id, start, frames):
        group = self.groups[group_id]
        if start < 0 or start >= group['frames'] or frames < 1:
            raise ValueError('Crop descriptor is outside the song')
        n = min(frames, group['frames']-start)
        result = torch.full((frames, 4), 1024, dtype=torch.long)
        result[:n] = torch.from_numpy(np.array(self.array[group['offset']+start:group['offset']+start+n], dtype=np.int64))
        return result, n

    def batch(self, descriptors, frames):
        clips = [self.crop(d['group'], d['start'], frames) for d in descriptors]
        if not clips:
            raise ValueError('An empty batch is invalid')
        return torch.stack([x for x, _ in clips]), torch.tensor([n for _, n in clips], dtype=torch.long)

    def training_descriptors(self, *, seed, microstep, batch_size, frames,
                             fixed_groups=0, fixed_start=750):
        ids = self.manifest['splits']['train']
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
                group_id = rng.choice(ids)
                start = rng.randint(0, max(0, self.groups[group_id]['frames']-frames))
            result.append({'group': group_id, 'start': start})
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
    args = parser.parse_args()
    m = prepare_manifest(args.cache_dir, args.out, codec_weights=args.codec_weights)
    print(json.dumps({'manifest': args.out, 'fingerprint': m['fingerprint'],
                      'unique_songs': len(m['groups']),
                      'unique_hours': sum(g['frames'] for g in m['groups'])/75/3600,
                      'splits': {k: len(v) for k, v in m['splits'].items()}}, indent=2))


if __name__ == '__main__':
    main()
