"""Latent corpus encoder: span alignment, boost-only stereo gain, chunked versus
whole encoding, resumable atomic outputs and assembly. A tiny random Oobleck
model stands in for the Stable Audio Open weights; corpus v2 is replaced by a
synthetic plan, so nothing under data/ is read."""
import json

import numpy as np
import pytest
import soundfile as sf
import torch

pytest.importorskip('diffusers')

from src.ld import encode as E
from src.ld.vae import OobleckVAE


@pytest.fixture(scope='module')
def tiny_dir(tmp_path_factory):
    from diffusers import AutoencoderOobleck
    torch.manual_seed(0)
    path = tmp_path_factory.mktemp('tiny_vae')
    AutoencoderOobleck(encoder_hidden_size=8, downsampling_ratios=[2, 4], channel_multiples=[1, 2],
                       decoder_channels=8, decoder_input_channels=4).save_pretrained(path)
    return path


def test_chunked_matches_whole(tiny_dir):
    vae = OobleckVAE(tiny_dir, strict=False)
    torch.manual_seed(1)
    audio = torch.randn(2, 8*700+5)                   # several chunks and a partial hop
    whole = vae.encode(audio)
    chunked = E.encode_chunked(vae, audio, chunk=128, context=32)
    assert chunked.shape == whole.shape == (701, 4)
    assert torch.allclose(chunked, whole, atol=1e-5, rtol=0)


def test_too_little_context_is_detected(tiny_dir):
    """Guards the test above: without context the seams do differ."""
    vae = OobleckVAE(tiny_dir, strict=False)
    torch.manual_seed(1)
    audio = torch.randn(2, 8*700)
    assert not torch.allclose(E.encode_chunked(vae, audio, chunk=128, context=0), vae.encode(audio), atol=1e-5)


def test_cut_span_aligns_with_v2_seconds():
    rate_native, v2_rate = 48000, 32000
    t = torch.arange(rate_native*10)/rate_native
    native = torch.stack([torch.sin(2*np.pi*440*t), torch.sin(2*np.pi*660*t)])
    piece = E.cut_span(native, rate_native, v2_rate, trim_start=64000, v2_samples=96000, rate=44100)
    assert piece.shape == (2, 132300)                 # 3 s at 44.1 kHz, from 2 s
    expected = torch.sin(2*np.pi*440*(2+torch.arange(2000)/44100))
    assert torch.allclose(piece[0, 100:2000], expected[100:2000], atol=2e-3)


def test_cut_span_pads_a_rounding_sample_but_rejects_short_sources():
    native = torch.zeros(2, 32000)
    assert E.cut_span(native, 32000, 32000, 0, 32000, 44100).shape == (2, 44100)
    with pytest.raises(ValueError):
        E.cut_span(native, 32000, 32000, 0, 64000, 44100)


def test_stereo_gain_is_boost_only_and_respects_the_ceiling():
    tone = torch.sin(2*np.pi*441*torch.arange(44100)/44100)
    quiet = torch.stack([.1*tone, -.1*tone])
    assert E.stereo_gain(quiet, 44100, 0.) == 0.
    assert E.stereo_gain(quiet, 44100, -3.) == 0.         # never turned down
    assert E.stereo_gain(quiet, 44100, 6.) == pytest.approx(6., abs=1e-3)
    gain = E.stereo_gain(quiet, 44100, 30.)               # would clip: stops at -1 dBTP
    assert 20*np.log10(.1*10**(gain/20)) == pytest.approx(-1., abs=.05)
    loud = .99*torch.stack([tone, tone])
    assert E.stereo_gain(loud, 44100, 2.) == 0.           # limited, but not below 0 dB


def fake_plan(tmp_path, n=3):
    rng = np.random.default_rng(0)
    sources = []
    for i, split in enumerate(['train', 'val', 'test'][:n]):
        path = tmp_path/f'song{i}.wav'
        sf.write(path, rng.uniform(-.2, .2, size=(44100*2, 2)).astype(np.float32), 44100, subtype='FLOAT')
        sources.append({'group': f'g{i}', 'stem': f's{i}', 'split': split, 'v2_rate': 32000,
                        'provenance': {'path': str(path), 'trim_samples': [3200, 60000], 'samples': 32000,
                                       'loudness': {'gain_db': 2.0}}})
    plan = {'format_version': 1, 'v2_manifest_fingerprint': 'x', 'vae': {'weights_sha256': 'y'},
            'settings': E.SETTINGS, 'runtime': {'device': 'cpu'}, 'limit': None, 'sources': sources}
    return {**plan, 'fingerprint': E.fingerprint(plan)}


def test_encode_resume_and_assemble(tmp_path, tiny_dir, monkeypatch):
    plan = fake_plan(tmp_path)
    monkeypatch.setattr(E, 'make_plan', lambda *a, **k: plan)
    out = tmp_path/'out'
    partial = E.encode_corpus(None, out, vae_dir=tiny_dir, strict=False, stop_after=1)
    assert partial['complete'] is False and not (out/'manifest.json').exists()
    first = (out/'songs'/'s0.npy').stat().st_mtime_ns
    summary = E.encode_corpus(None, out, vae_dir=tiny_dir, strict=False)
    assert summary['complete'] and summary['recordings'] == 3 and summary['training_started'] is False
    assert (out/'songs'/'s0.npy').stat().st_mtime_ns == first   # resumed, not redone
    manifest = json.loads((out/'manifest.json').read_text(encoding='utf-8'))
    assert manifest['splits'] == {'train': ['g0'], 'val': ['g1'], 'test': ['g2']}
    song = manifest['songs'][0]
    assert song['source']['samples'] == 44100 and song['frames'] == 5513   # 1 s span, hop 8
    latents = np.fromfile(out/'latents.bin', dtype=np.float16).reshape(-1, 4)
    assert len(latents) == manifest['frames'] == 3*song['frames']
    train = latents[:song['frames']].astype(np.float64)
    assert np.allclose(manifest['train_stats']['mean'], train.mean(0), atol=1e-5)
    assert manifest['train_stats']['frames'] == song['frames']


def test_changed_settings_need_a_new_out_dir(tmp_path, tiny_dir, monkeypatch):
    plan = fake_plan(tmp_path, n=1)
    monkeypatch.setattr(E, 'make_plan', lambda *a, **k: plan)
    E.encode_corpus(None, tmp_path/'out', vae_dir=tiny_dir, strict=False, stop_after=1)
    changed = {**plan, 'settings': {**plan['settings'], 'chunk_latents': 1}}
    monkeypatch.setattr(E, 'make_plan', lambda *a, **k: changed)
    with pytest.raises(ValueError, match='new --out-dir'):
        E.encode_corpus(None, tmp_path/'out', vae_dir=tiny_dir, strict=False)


def test_unreadable_source_is_skipped_and_reported(tmp_path, tiny_dir, monkeypatch):
    plan = fake_plan(tmp_path, n=2)
    (tmp_path/'song1.wav').write_bytes(b'not audio')
    monkeypatch.setattr(E, 'make_plan', lambda *a, **k: plan)
    summary = E.encode_corpus(None, tmp_path/'out', vae_dir=tiny_dir, strict=False)
    assert summary['recordings'] == 1 and summary['skipped'][0]['group'] == 'g1'


def test_updated_corpus_v2_reuses_finished_recordings(tmp_path, tiny_dir, monkeypatch):
    plan = fake_plan(tmp_path, n=2)
    monkeypatch.setattr(E, 'make_plan', lambda *a, **k: plan)
    out = tmp_path/'out'
    E.encode_corpus(None, out, vae_dir=tiny_dir, strict=False)
    first = (out/'songs'/'s0.npy').stat().st_mtime_ns
    grown = fake_plan(tmp_path, n=3)                      # a file added to corpus v2
    grown = {**grown, 'v2_manifest_fingerprint': 'changed'}
    grown['fingerprint'] = E.fingerprint({k: v for k, v in grown.items() if k != 'fingerprint'})
    monkeypatch.setattr(E, 'make_plan', lambda *a, **k: grown)
    summary = E.encode_corpus(None, out, vae_dir=tiny_dir, strict=False)
    assert summary['recordings'] == 3 and (out/'songs'/'s0.npy').stat().st_mtime_ns == first
    regained = {**grown, 'sources': [dict(s) for s in grown['sources']]}
    regained['sources'][0] = {**regained['sources'][0],
                              'provenance': {**regained['sources'][0]['provenance'], 'loudness': {'gain_db': 4.0}}}
    monkeypatch.setattr(E, 'make_plan', lambda *a, **k: regained)
    E.encode_corpus(None, out, vae_dir=tiny_dir, strict=False)
    assert (out/'songs'/'s0.npy').stat().st_mtime_ns != first  # its v2 gain changed: redone
