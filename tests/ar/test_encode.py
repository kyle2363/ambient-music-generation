"""Corpus v2 preprocessing: song families/splits, duration cap and loudness normalization.
CPU only; no codec weights are loaded."""
import math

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


def test_peaky_audio_is_turned_down_to_the_true_peak_ceiling_not_limited():
    x = tone(6, .02)
    x[0, SAMPLE_RATE*3:SAMPLE_RATE*3+40] = .9                         # sparse transient
    out, stats = normalize_loudness(x)
    assert stats['method'] == 'lufs_peak_limited'
    assert abs(20*math.log10(true_peak(out)) - encode.TRUE_PEAK_DBTP) < 1e-3
    assert lufs(out) < encode.TARGET_LUFS                              # quieter than target, never compressed
    assert torch.allclose(out/out.abs().max(), x/x.abs().max(), atol=1e-6)   # pure gain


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
