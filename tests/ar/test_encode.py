"""Corpus v2 preprocessing: song families/splits, duration cap and loudness normalization.
CPU only; no codec weights are loaded."""
import json
import math
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch

from src.ar import encode
from src.ar.encode import SAMPLE_RATE, assign_family_splits, family_key, normalize_loudness, preprocess, true_peak


@pytest.mark.parametrize('name,key', [
    ('C:\\x\\antent - hope to see you again (128kbit_AAC).aac', 'hope to see you again'),
    ('hope to see you again (Slowed + Reverb) (128kbit_AAC).aac', 'hope to see you again'),
    ('antent - hope to see you again (sped up) (128kbit_AAC).aac', 'hope to see you again'),
    ('øneheart x reidenshi - snowfall (slowed) (1 hour loop) (152kbit_Opus).opus', 'snowfall'),
    ('snowfall. (128kbit_AAC).aac', 'snowfall'),
    ('tilekid - you not the same (slowed) 1 hour loop (152kbit_Opus).opus', 'you not the same'),
    ('flawed mangoes - killswitch lullaby (slowed + reverb) (152kbit_Opus).opus', 'killswitch lullaby'),
])
def test_family_key_strips_artist_bitrate_and_variants(name, key):
    assert family_key(name) == key


def test_family_key_never_empty():
    assert family_key('reverb (128kbit_AAC).aac') == 'reverb (128kbit_aac)'


def sources(names):
    return [{'stem': f's{i:03d}', 'path': name} for i, name in enumerate(names)]


def test_variants_and_linked_duplicates_share_a_split():
    names = [f'artist - song {i} (128kbit_AAC).aac' for i in range(60)]
    names += ['song 7 (slowed + reverb) (128kbit_AAC).aac', 'artist - song 7 (1 hour loop) (128kbit_AAC).aac',
              'unrelated upload name (128kbit_AAC).aac']
    src = sources(names)
    linked = [['s061', 's062'], ['s005', 's062']]   # exact duplicates join families transitively
    splits = assign_family_splits(src, linked)
    assert splits['s007'] == splits['s060'] == splits['s061'] == splits['s062'] == splits['s005']
    assert set(splits.values()) == {'train', 'val', 'test'}
    assert assign_family_splits(src, linked) == splits                 # deterministic
    assert assign_family_splits(src, linked, seed=7) != splits         # seed controls the draw
    counts = {k: list(splits.values()).count(k) for k in ('train', 'val', 'test')}
    assert counts['train'] > counts['val'] + counts['test']


def test_too_few_families_fails():
    with pytest.raises(ValueError, match='20 song families'):
        assign_family_splits(sources([f'song {i}' for i in range(10)]))


def tone(seconds, amplitude, freq=440.):
    t = torch.arange(int(seconds*SAMPLE_RATE))/SAMPLE_RATE
    return (amplitude*torch.sin(2*math.pi*freq*t))[None].float()


def lufs(x):
    import pyloudnorm
    return pyloudnorm.Meter(SAMPLE_RATE).integrated_loudness(x[0].double().numpy())


def test_quiet_audio_is_raised_to_target():
    out, stats = normalize_loudness(tone(6, .01))
    assert stats['method'] == 'lufs' and stats['gain_db'] > 20
    assert abs(lufs(out) - encode.TARGET_LUFS) < .2
    assert 20*math.log10(true_peak(out)) <= encode.TRUE_PEAK_DBTP + 1e-3


def test_peaky_quiet_audio_is_raised_only_to_the_true_peak_ceiling():
    x = tone(6, .02)
    x[0, SAMPLE_RATE*3:SAMPLE_RATE*3+40] = .3                         # sparse transient
    out, stats = normalize_loudness(x)
    assert stats['method'] == 'lufs_peak_limited' and stats['gain_db'] > 0
    assert abs(20*math.log10(true_peak(out)) - encode.TRUE_PEAK_DBTP) < 1e-3
    assert lufs(x) < lufs(out) < encode.TARGET_LUFS                    # louder, but short of target
    assert torch.allclose(out/out.abs().max(), x/x.abs().max(), atol=1e-6)   # pure gain, no limiter


@pytest.mark.parametrize('amplitude,spike', [(.5, None), (.02, .95)])
def test_loud_or_already_peaking_audio_is_never_turned_down(amplitude, spike):
    x = tone(6, amplitude)                                             # .5 is louder than -16 LUFS
    if spike:
        x[0, SAMPLE_RATE*3:SAMPLE_RATE*3+40] = spike                   # quiet, but no peak headroom
    out, stats = normalize_loudness(x)
    assert stats['gain_db'] == 0 and stats['method'].endswith('_unchanged')
    assert torch.equal(out, x)


def test_silence_uses_bounded_fallback():
    out, stats = normalize_loudness(torch.full((1, SAMPLE_RATE*3), 1e-7))
    assert stats['method'].startswith('peak_fallback') and stats['gain_db'] <= encode.MAX_GAIN_DB
    assert torch.isfinite(out).all()


def test_preprocess_trims_caps_and_normalizes(tmp_path):
    rate = 44100
    t = np.arange(rate*12)/rate
    audio = (.05*np.sin(2*np.pi*220*t)).astype(np.float32)
    audio = np.concatenate([np.zeros(rate, np.float32), audio, np.zeros(rate*2, np.float32)])
    path = tmp_path/'clip.wav'
    sf.write(path, np.stack([audio, audio], 1), rate)
    waveform, info = preprocess(path, max_seconds=5)
    assert waveform.shape == (1, 5*SAMPLE_RATE)
    assert info['capped'] and info['trimmed_samples'] > 11*SAMPLE_RATE
    assert info['trim_samples'][0] > SAMPLE_RATE*.9                      # leading silence removed
    assert abs(lufs(waveform) - encode.TARGET_LUFS) < .3
    uncapped, info = preprocess(path)
    assert not info['capped'] and uncapped.size(-1) == info['trimmed_samples']


def test_new_files_are_discovered_with_stable_stems(tmp_path):
    root = tmp_path/'train_data'
    (root/'old').mkdir(parents=True)
    (root/'new artist').mkdir()
    (root/'folder.mp3').mkdir()                              # a directory with an audio suffix is ignored
    for name in ('old/a.opus', 'new artist/b.aac', 'new artist/c.MP3', 'new artist/notes.txt', 'tool.py'):
        (root/name).write_bytes(b'x')
    found = encode.discover_new_sources(root, [root/'old'/'a.opus'], taken_stems=['abc'])
    assert [Path(s['path']).name for s in found] == ['b.aac', 'c.MP3']
    assert all(s['origin'] == 'audio_dir' and s['artists'] == [] and s['source_id'] == s['stem'] for s in found)
    again = encode.discover_new_sources(root, [str(root/'old'/'a.opus')])
    assert [s['stem'] for s in again] == [s['stem'] for s in found]          # path-derived, deterministic
    with pytest.raises(ValueError, match='collision'):
        encode.discover_new_sources(root, [], taken_stems=[found[0]['stem']])


def test_new_upload_of_an_old_song_joins_its_family_split():
    names = [f'artist - song {i} (128kbit_AAC).aac' for i in range(60)] + ['song 7 (sped up).mp3']
    splits = assign_family_splits(sources(names))
    assert splits['s060'] == splits['s007']


def test_exact_duplicates_across_splits_are_reconciled():
    splits = {'a': 'val', 'b': 'train', 'c': 'test', 'd': 'train'}
    hashes = {'a': 'h1', 'b': 'h1', 'c': 'h2', 'd': 'h3'}
    fixed, moved = encode.reconcile_duplicate_splits(hashes, splits)
    assert fixed == {'a': 'val', 'b': 'val', 'c': 'test', 'd': 'train'} and moved == ['b']
    assert encode.reconcile_duplicate_splits({'a': 'h', 'b': 'g'}, {'a': 'val', 'b': 'train'})[1] == []


class FakeCodec:
    hop_length = 640

    def __init__(self, *args, **kwargs):
        pass

    def encode(self, batch):
        frames = math.ceil(batch.size(-1)/self.hop_length)
        level = int(batch.abs().mean()*1e4) % 2048           # same audio -> same codes
        return torch.full((batch.size(0), frames, 4), level, dtype=torch.long)


def test_encode_corpus_skips_bad_sources_and_reconciles_duplicates(tmp_path, monkeypatch):
    from src.ar.data import CodeStore, fingerprint
    weights = tmp_path/'weights.safetensors'
    weights.write_bytes(b'fake')
    names = {'s0': 'train', 's1': 'train', 's2': 'train', 's3': 'val', 's4': 'test', 'dup': 'test', 'bad': 'train'}
    srcs = []
    for stem, split in names.items():
        path = tmp_path/f'{stem}.wav'
        path.write_bytes(stem.encode())
        srcs.append({'stem': stem, 'source_id': stem, 'path': str(path), 'artists': [], 'origin': 'inventory',
                     'split': split})
    plan = {'format_version': 2, 'codec': {**encode.codec_geometry(4, encode.ENCODEC), 'weights_sha256': encode.file_hash(weights)},
            'sources': srcs}
    plan['fingerprint'] = fingerprint(plan)
    amplitude = {'s0': .1, 's1': .2, 's2': .3, 's3': .4, 's4': .5, 'dup': .1}   # 'dup' copies s0's audio

    def fake_preprocess(path, max_seconds=None):
        stem = Path(path).stem
        if stem == 'bad':
            raise ValueError('Recording too short after trimming')
        return torch.full((1, 3*SAMPLE_RATE), amplitude[stem]), {'path': str(path), 'samples': 3*SAMPLE_RATE, 'capped': False,
                                                                  'loudness': {'gain_db': 0.}}
    monkeypatch.setattr(encode, 'make_plan', lambda *a, **k: plan)
    monkeypatch.setattr(encode, 'default_codec_weights', lambda *_: weights)
    monkeypatch.setattr(encode, 'EncodecCodec', FakeCodec)
    monkeypatch.setattr(encode, 'preprocess', fake_preprocess)
    out = tmp_path/'corpus'
    first = encode.encode_corpus('unused', out, workers=1, stop_after=2)
    assert first['complete'] is False
    result = encode.encode_corpus('unused', out, workers=1)              # resumes, skips 'bad', assembles
    assert result['complete'] and result['recordings'] == 6
    assert [s['stem'] for s in result['skipped']] == ['bad'] and 'too short' in result['skipped'][0]['error']
    assert result['duplicate_split_moves'] == ['s0']                      # joins 'dup' (smallest stem) in test
    store = CodeStore(out/'manifest.json')
    test_stems = {stem for g in store.manifest['splits']['test'] for stem in store.groups[g]['stems']}
    assert {'s0', 'dup', 's4'} <= test_stems
    del store                                                            # release the cache memmap (Windows)
    import gc; gc.collect()
    assert encode.encode_corpus('unused', out, workers=1)['recordings'] == 6   # rerun: nothing re-encoded


def test_adding_sources_never_moves_existing_families():
    names = [f'artist{i} - song {i} (128kbit_AAC).aac' for i in range(200)]
    before = assign_family_splits(sources(names))
    more = names + [f'someone - new song {i}.mp3' for i in range(150)] + ['song 3 (slowed + reverb).opus']
    after = assign_family_splits(sources(more))
    assert all(after[stem] == split for stem, split in before.items())
    assert after['s350'] == after['s003']                                    # new variant joins its family
    shares = {k: list(after.values()).count(k)/len(after) for k in ('train', 'val', 'test')}
    assert .8 < shares['train'] < .97 and shares['val'] > .01 and shares['test'] > .01


def test_resume_reuses_finished_recordings_after_sources_are_added(tmp_path, monkeypatch, capsys):
    from src.ar.data import fingerprint
    weights = tmp_path/'weights.safetensors'
    weights.write_bytes(b'fake')
    codec = {**encode.codec_geometry(4, encode.ENCODEC), 'weights_sha256': encode.file_hash(weights),
             'encoder_settings': encode.SETTINGS}
    def plan_for(stems):
        srcs = []
        for i, stem in enumerate(stems):
            path = tmp_path/f'{stem}.wav'
            path.write_bytes(stem.encode())
            srcs.append({'stem': stem, 'source_id': stem, 'path': str(path), 'artists': [], 'origin': 'inventory',
                         'split': ['train', 'train', 'val', 'test'][i % 4]})
        plan = {'format_version': 2, 'codec': codec, 'base_manifest_fingerprint': 'b', 'sources': srcs}
        return {**plan, 'fingerprint': fingerprint(plan)}
    calls = []
    def fake_preprocess(path, max_seconds=None):
        calls.append(Path(path).stem)
        return torch.full((1, SAMPLE_RATE), .01*len(calls)), {'path': str(path), 'samples': SAMPLE_RATE,
                                                              'capped': False, 'loudness': {'gain_db': 0.}}
    current = {'plan': plan_for(['a', 'b', 'c', 'd'])}
    monkeypatch.setattr(encode, 'make_plan', lambda *a, **k: current['plan'])
    monkeypatch.setattr(encode, 'default_codec_weights', lambda *_: weights)
    monkeypatch.setattr(encode, 'EncodecCodec', FakeCodec)
    monkeypatch.setattr(encode, 'preprocess', fake_preprocess)
    out = tmp_path/'corpus'
    assert encode.encode_corpus('unused', out, workers=1)['recordings'] == 4
    calls.clear()
    current['plan'] = plan_for(['a', 'b', 'c', 'd', 'e', 'f'])
    import gc; gc.collect()
    result = encode.encode_corpus('unused', out, workers=1)
    assert sorted(calls) == ['e', 'f'] and result['recordings'] == 6
    assert '2 added, 0 removed' in capsys.readouterr().out
    other = dict(current['plan'], codec={**codec, 'weights_sha256': 'different'})
    current['plan'] = {**other, 'fingerprint': fingerprint({k: v for k, v in other.items() if k != 'fingerprint'})}
    with pytest.raises(ValueError, match='Encoder settings'):
        encode.encode_corpus('unused', out, workers=1)


def test_changing_the_cap_reencodes_only_recordings_whose_length_changes(tmp_path, monkeypatch):
    from src.ar.data import fingerprint
    weights = tmp_path/'weights.safetensors'
    weights.write_bytes(b'fake')
    seconds = {'a': 3, 'b': 3, 'c': 8, 'd': 12, 'loop': 12}             # trimmed source lengths
    def plan_for(cap, overrides=None):
        codec = {**encode.codec_geometry(4, encode.ENCODEC), 'weights_sha256': encode.file_hash(weights),
                 'encoder_settings': {**encode.SETTINGS, 'max_seconds_after_trim': cap}}
        srcs = []
        for i, stem in enumerate(seconds):
            path = tmp_path/f'{stem}.wav'
            path.write_bytes(stem.encode())
            srcs.append({'stem': stem, 'source_id': stem, 'path': str(path), 'artists': [], 'origin': 'inventory',
                         'split': ['train', 'train', 'val', 'test', 'train'][i],
                         'max_seconds': (overrides or {}).get(stem, cap)})
        plan = {'format_version': 2, 'codec': codec, 'base_manifest_fingerprint': 'b', 'sources': srcs}
        return {**plan, 'fingerprint': fingerprint(plan)}
    calls = []
    def fake_preprocess(path, max_seconds=None):
        stem = Path(path).stem
        calls.append(stem)
        trimmed = seconds[stem]*SAMPLE_RATE
        samples = min(trimmed, int(max_seconds*SAMPLE_RATE))
        return torch.full((1, samples), .01*(1+list(seconds).index(stem))), {
            'path': str(path), 'trimmed_samples': trimmed, 'samples': samples, 'capped': trimmed > samples,
            'loudness': {'gain_db': 0.}}
    current = {'plan': plan_for(5)}
    monkeypatch.setattr(encode, 'make_plan', lambda *a, **k: current['plan'])
    monkeypatch.setattr(encode, 'default_codec_weights', lambda *_: weights)
    monkeypatch.setattr(encode, 'EncodecCodec', FakeCodec)
    monkeypatch.setattr(encode, 'preprocess', fake_preprocess)
    out = tmp_path/'corpus'
    def run():
        import gc; gc.collect()                                          # release the cache memmap (Windows)
        calls.clear()
        result = encode.encode_corpus('unused', out, workers=1)
        frames = {s['stem']: s['T'] for s in json.loads((out/'cache.index.json').read_text())['songs']}
        return result, sorted(calls), frames
    result, done, frames = run()
    assert len(done) == 5 and result['capped_recordings'] == 3 and frames['d'] == 5*50
    current['plan'] = plan_for(10, {'loop': 5})                          # raise the cap, hold the loop back
    result, done, frames = run()
    assert done == ['c', 'd']                                            # a, b uncapped; loop keeps its cap
    assert frames == {'a': 150, 'b': 150, 'c': 400, 'd': 500, 'loop': 250} and result['capped_recordings'] == 2
    assert run()[1] == []                                                # rerun: nothing to do
    current['plan'] = plan_for(5, {'loop': 5})                           # lowering works the same way
    result, done, frames = run()
    assert done == ['c', 'd'] and frames['c'] == 250


def test_cap_overrides_match_by_file_name(tmp_path):
    path = tmp_path/'caps.json'
    path.write_text(json.dumps({'Some LOOP (1 hour loop).opus': 20}), encoding='utf-8')
    assert encode.read_cap_overrides(path) == {'some loop (1 hour loop).opus': 1200.}
    assert encode.read_cap_overrides(None) == {}
    path.write_text(json.dumps({'x.opus': 0}), encoding='utf-8')
    with pytest.raises(ValueError, match='positive minutes'):
        encode.read_cap_overrides(path)
    record = {'trimmed_samples': 100*SAMPLE_RATE, 'samples': 20*SAMPLE_RATE}
    assert encode.cap_matches(record, 20) and not encode.cap_matches(record, 60)
    assert encode.cap_matches({'trimmed_samples': 9, 'samples': 9}, 20) and encode.cap_matches({'samples': 9}, 20)
