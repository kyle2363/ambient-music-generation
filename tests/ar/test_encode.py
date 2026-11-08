import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from src.ar import encode
from src.ar.data import (CodeStore, atomic_json, codec_geometry, file_hash,
                         fingerprint, prepare_manifest)


@pytest.fixture
def encoding_setup(tmp_path, n_codebooks, monkeypatch):
    audio, cache = tmp_path/'audio', tmp_path/'donor'
    audio.mkdir()
    cache.mkdir()
    songs, payloads = [], []
    for i in range(20):
        path = audio/f'{i:02d}.wav'
        path.write_bytes(bytes([i+1]))
        stem = hashlib.md5(str(path).encode()).hexdigest()[:16]
        songs.append({'stem': stem, 'T': 2, 'offset': i*2})
        payloads.append(np.full((2, n_codebooks), i+1, dtype=np.int16))
    np.concatenate(payloads).tofile(cache/'cache.bin')
    weights = tmp_path/'weights.pth'
    weights.write_bytes(b'fixture frozen DAC weights')
    atomic_json(cache/'cache.index.json', {'n_q': n_codebooks, 'dtype': 'int16',
        'frames': 40, 'songs': songs, 'codec': {**codec_geometry(n_codebooks),
                                              'weights_sha256': file_hash(weights)}})
    manifest = tmp_path/'donor.json'
    prepare_manifest(cache, manifest, codec_weights=weights)
    calls = []

    class FixtureCodec:
        def __init__(self, metadata, **kwargs):
            self.k = metadata['n_codebooks']

        def encode(self, waveform):
            calls.append((int(waveform[0,0]), waveform.size(-1)))
            return torch.full((1, (waveform.size(-1)+319)//320, self.k),
                              int(waveform[0,0]), dtype=torch.long)

    def preprocess(path):
        value = Path(path).read_bytes()[0]
        samples = 31*24000
        return torch.full((1, samples), float(value)), {
            'path': str(path), 'samples': samples, 'source_sha256': file_hash(path)}

    monkeypatch.setattr(encode, 'Codec', FixtureCodec)
    monkeypatch.setattr(encode, 'preprocess_source', preprocess)
    plan = encode.make_plan(audio, manifest, weights=weights, codebooks=n_codebooks)
    return plan, weights, calls, audio, manifest


def test_chunk_resume_is_identical_and_skips_saved_work(encoding_setup, tmp_path):
    plan, weights, calls, _, _ = encoding_setup
    full, split = tmp_path/'full', tmp_path/'split'
    encode.encode_corpus(plan, full, weights=weights)
    assert len(calls) == 40
    first = encode.encode_corpus(plan, split, weights=weights, stop_after_chunks=1)
    assert not first['complete'] and len(calls) == 41
    saved = next((split/'chunks').glob('*.npy'))
    stamp = saved.stat().st_mtime_ns
    assert not (split/'manifest.json').exists()
    encode.encode_corpus(plan, split, weights=weights)
    assert len(calls) == 80  # Exactly 39 remaining chunks, not 40.
    assert saved.stat().st_mtime_ns == stamp
    assert (full/'cache.bin').read_bytes() == (split/'cache.bin').read_bytes()
    assert CodeStore(full/'manifest.json').fingerprint == CodeStore(split/'manifest.json').fingerprint
    encode.encode_corpus(plan, split, weights=weights)
    assert len(calls) == 80  # A completed invocation is idempotent.


def test_crash_after_chunk_write_before_journal_is_recoverable(encoding_setup, tmp_path, monkeypatch):
    plan, weights, calls, _, _ = encoding_setup
    out = tmp_path/'crash'
    real_write = encode.atomic_array
    def crash(path, values):
        real_write(path, values)
        raise KeyboardInterrupt
    monkeypatch.setattr(encode, 'atomic_array', crash)
    with pytest.raises(KeyboardInterrupt):
        encode.encode_corpus(plan, out, weights=weights)
    assert not list((out/'state').glob('*.json'))
    monkeypatch.setattr(encode, 'atomic_array', real_write)
    encode.encode_corpus(plan, out, weights=weights)
    assert CodeStore(out/'manifest.json').array.shape[-1] == plan['codec']['n_codebooks']
    assert len(calls) == 41  # Only the uncommitted chunk was repeated.


def test_corrupt_chunk_and_changed_inputs_fail(encoding_setup, tmp_path):
    plan, weights, _, _, _ = encoding_setup
    out = tmp_path/'changed'
    encode.encode_corpus(plan, out, weights=weights, stop_after_chunks=1)
    wrong = encode.stamped({**{k:v for k,v in plan.items() if k != 'fingerprint'}, 'chunk_samples': 24000})
    with pytest.raises(ValueError, match='Resume settings'):
        encode.encode_corpus(wrong, out, weights=weights)
    chunk = next((out/'chunks').glob('*.npy'))
    chunk.write_bytes(b'corrupt')
    with pytest.raises(ValueError, match='chunk changed'):
        encode.encode_corpus(plan, out, weights=weights)
    fresh = tmp_path/'source-changed'
    encode.encode_corpus(plan, fresh, weights=weights, stop_after_chunks=1)
    Path(plan['sources'][0]['path']).write_bytes(b'changed source')
    with pytest.raises(ValueError, match='Source changed'):
        encode.encode_corpus(plan, fresh, weights=weights)


def test_plan_only_and_single_writer(encoding_setup, tmp_path):
    plan, weights, calls, _, _ = encoding_setup
    out = tmp_path/'plan'
    result = encode.encode_corpus(plan, out, weights=weights, plan_only=True)
    assert not result['encoding_started'] and not calls
    with encode.writer_lock(out):
        with pytest.raises(ValueError, match='Another encoder'):
            encode.encode_corpus(plan, out, weights=weights)


def test_augmentation_later_preserves_base_and_held_out_sources(encoding_setup, tmp_path, monkeypatch):
    plan, weights, calls, audio, donor = encoding_setup
    base = tmp_path/'base'
    encode.encode_corpus(plan, base, weights=weights)
    original = CodeStore(base/'manifest.json')
    original_fingerprint = original.fingerprint
    base_hash = file_hash(base/'cache.bin')
    augmented_sources = []
    def augmentation(waveform, source, plan):
        augmented_sources.append(source['split'])
        return waveform+100, {'algorithm': 'fixture-pitch', 'variant': plan['variant']}
    monkeypatch.setattr(encode, 'augmentation_waveform', augmentation)
    augmented_plan = encode.make_plan(audio, donor, weights=weights, base_cache=base,
        augmentation='pitch-v1', codebooks=plan['codec']['n_codebooks'])
    out = tmp_path/'augmented'
    encode.encode_corpus(augmented_plan, out, weights=weights, stop_after_chunks=1)
    encode.encode_corpus(augmented_plan, out, weights=weights)
    store = CodeStore(out/'manifest.json')
    assert set(augmented_sources) == {'train'}
    assert file_hash(base/'cache.bin') == base_hash
    assert CodeStore(base/'manifest.json').fingerprint == original_fingerprint
    assert store.fingerprint != original_fingerprint
    assert all(not store.groups[g].get('variants') for split in ('val','test') for g in store.manifest['splits'][split])
    descriptors = store.training_descriptors(seed=42, microstep=13, batch_size=100, frames=12)
    assert descriptors == store.training_descriptors(seed=42, microstep=13, batch_size=100, frames=12)
    assert any(d.get('variant') for d in descriptors)
    for d in descriptors:
        codes, _ = store.batch([d], 12)
        assert bool((codes >= 100).all()) == bool(d.get('variant'))
    assert all('variant' not in d for d in store.evaluation_descriptors('val', 12))


def test_old_augmented_split_conflict_uses_original_assignment(encoding_setup):
    plan, weights, _, audio, donor = encoding_setup
    m = json.loads(donor.read_text())
    group = next(g for g in m['groups'] if g['id'] in m['splits']['train'])
    m['groups'].append({**group, 'id': 'legacy_augmented_entry', 'stems': [group['stems'][0]+'_aug1']})
    m['splits']['val'].append('legacy_augmented_entry')
    m['fingerprint'] = fingerprint({k:v for k,v in m.items() if k not in ('fingerprint','cache_bin','cache_index')})
    atomic_json(donor, m)
    new = encode.make_plan(audio, donor, weights=weights, codebooks=plan['codec']['n_codebooks'])
    stem = group['stems'][0]
    assert new['old_augmented_split_conflicts'][stem] == ['train','val']
    assert next(s for s in new['sources'] if s['stem']==stem)['split'] == 'train'


def test_pitch_recipe_is_deterministic_and_preserves_duration():
    waveform = (.2*torch.sin(torch.arange(48000)*2*torch.pi*220/24000)).unsqueeze(0)
    plan = {'augmentation': 'pitch-v1', 'seed': 42, 'variant': 1}
    source = {'source_id': 'fixture-song'}
    a, recipe_a = encode.augmentation_waveform(waveform, source, plan)
    b, recipe_b = encode.augmentation_waveform(waveform, source, plan)
    assert torch.equal(a, b) and recipe_a == recipe_b
    assert a.shape == waveform.shape and torch.isfinite(a).all()
    assert abs(float(a.abs().max())-.99) < 1e-5


def test_windows_atomic_replace_retries_without_deleting_old_state(tmp_path, monkeypatch):
    import src.ar.data as data
    target, temporary = tmp_path/'state.json', tmp_path/'state.tmp'
    target.write_text('old')
    temporary.write_text('new')
    replace = Path.replace
    attempts = []
    def transient_lock(path, destination):
        attempts.append(1)
        if len(attempts) == 1:
            assert target.read_text() == 'old'
            exc = PermissionError('transient Windows file lock')
            exc.winerror = 5
            raise exc
        return replace(path, destination)
    monkeypatch.setattr(Path, 'replace', transient_lock)
    data.atomic_replace(temporary, target)
    assert len(attempts) == 2 and target.read_text() == 'new'
