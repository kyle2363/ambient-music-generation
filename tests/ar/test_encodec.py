"""EnCodec-32k path: registry, 2048-entry vocabulary, training/sampling and the
codec wrapper. A tiny randomly initialized EnCodec stands in for the real
weights, so no download happens here."""
import json

import numpy as np
import pytest
import torch

from src.ar.checkpoint import load_model, read_checkpoint
from src.ar.codecs import ENCODEC, codec_geometry, duration_frames, validate_codec_metadata
from src.ar.config import ModelConfig, TrainConfig, check_model_codec
from src.ar.data import CodeStore, file_hash, prepare_manifest
from src.ar.sampling import sample_codes
from src.ar.train import train


def encodec_model_config(**kw):
    return ModelConfig(**{'n_codebooks': 4, 'vocab_size': 2048, 'frame_rate': 50, 'd_model': 32,
                          'n_layers': 2, 'n_heads': 4, 'n_kv_heads': 2, 'ff_hidden': 64,
                          'dropout': 0, 'max_seq_len': 128, **kw})


@pytest.fixture
def encodec_manifest(tmp_path):
    cache = tmp_path/'cache'
    cache.mkdir()
    rng = np.random.default_rng(3)
    songs, data, offset = [], [], 0
    for i in range(20):
        values = rng.integers(0, 2048, size=(30+i, 4), dtype=np.int16)
        values[0, 0] = 2047                      # top of the vocabulary must be legal
        data.append(values)
        songs.append({'stem': f'song{i}', 'offset': offset, 'T': len(values)})
        offset += len(values)
    np.concatenate(data).tofile(cache/'cache.bin')
    weights = tmp_path/'model.safetensors'
    weights.write_bytes(b'fixture EnCodec fingerprint')
    (cache/'cache.index.json').write_text(json.dumps({'n_q': 4, 'dtype': 'int16', 'frames': offset, 'songs': songs,
        'codec': {**codec_geometry(4, ENCODEC), 'weights_sha256': file_hash(weights), 'encoding_provenance': 'fixture'}}))
    out = tmp_path/'manifest.json'
    prepare_manifest(cache, out, codec_weights=weights)
    return out


def test_registry_and_config_validation():
    meta = codec_geometry(4, ENCODEC)
    assert (meta['sample_rate'], meta['frame_rate'], meta['vocab_size']) == (32000, 50, 2048)
    assert validate_codec_metadata(meta) == 4
    with pytest.raises(ValueError):
        codec_geometry(8, ENCODEC)
    cfg = encodec_model_config(max_seq_len=2304)
    assert check_model_codec(cfg, meta) == ENCODEC
    with pytest.raises(ValueError, match='disagree'):
        check_model_codec(cfg, codec_geometry(4))
    with pytest.raises(ValueError, match='no supported codec'):
        check_model_codec(encodec_model_config(frame_rate=75))
    # 30 s of EnCodec frames fits the standard 2,304-step context; frame count uses 50 Hz.
    assert duration_frames(30, cfg) == 1500
    TrainConfig(model=cfg, seconds=30)
    # Old DAC configs without frame_rate keep 75 Hz.
    assert ModelConfig().frame_rate == 75


def test_store_pads_with_codec_special(encodec_manifest):
    store = CodeStore(encodec_manifest)
    assert store.vocab_size == 2048 and store.frame_rate == 50
    group = sorted(store.groups)[0]
    codes, n = store.crop(group, 0, store.groups[group]['frames']+5)
    assert n == store.groups[group]['frames'] and bool((codes[n:] == 2048).all())
    assert int(codes[:n].max()) <= 2047


def test_train_resume_sample_with_2048_vocab(encodec_manifest, tmp_path):
    cfg = TrainConfig(model=encodec_model_config(), manifest=str(encodec_manifest), out_dir=str(tmp_path/'run'),
                      seconds=.5, batch_size=2, grad_accum=2, max_steps=4, warmup_steps=1, lr=1e-3,
                      eval_every=2, save_every=2, eval_windows=4, sample_every=0, prompt_seconds=.2)
    first = train(cfg, stop_after=2, finalize=False)
    final = train(cfg, resume=first['checkpoint'], finalize=False)
    assert final['completed']
    payload = read_checkpoint(final['checkpoint'])
    assert payload['codec']['model'] == ENCODEC and payload['model_config']['frame_rate'] == 50
    model, _ = load_model(final['checkpoint'])
    codes = sample_codes(model, 25, seed=1, top_k=0)
    assert codes.shape == (1, 25, 4) and int(codes.max()) < 2048 and int(codes.min()) >= 0
    store = CodeStore(encodec_manifest)
    prompt, _ = store.batch(store.evaluation_descriptors('val', 10)[:1], 10)
    continued = sample_codes(model, 25, prompt=prompt, temperature=0)
    assert torch.equal(continued[:, :10], prompt)
    assert torch.equal(continued, sample_codes(model, 25, prompt=prompt, temperature=0, use_cache=False))


def test_encodec_wrapper_geometry(tmp_path):
    from transformers import EncodecConfig, EncodecModel
    from src.ar.codecs import EncodecCodec
    torch.manual_seed(0)
    config = EncodecConfig(sampling_rate=32000, audio_channels=1, codebook_size=2048, target_bandwidths=[2.2],
                           upsampling_ratios=[8, 5, 4, 4], num_filters=4, hidden_size=16, codebook_dim=16,
                           num_lstm_layers=1, normalize=False, chunk_length_s=None)
    EncodecModel(config).save_pretrained(tmp_path/'tiny')
    weights = tmp_path/'tiny'/'model.safetensors'
    codec = EncodecCodec({**codec_geometry(4, ENCODEC), 'weights_sha256': file_hash(weights)}, weights=weights)
    wave = torch.randn(1, 32000+100)*.1
    codes = codec.encode(wave)
    assert codes.shape == (1, 51, 4) and codes.dtype == torch.long and int(codes.max()) < 2048
    batch = codec.encode(torch.randn(3, 6400)*.1)
    assert batch.shape == (3, 10, 4)
    audio = codec.decode(codes, samples=32000)
    assert audio.shape == (32000,) and torch.isfinite(audio).all()
    with pytest.raises(ValueError, match='Out-of-range'):
        codec.decode(torch.full((1, 5, 4), 2048, dtype=torch.long))
    with pytest.raises(ValueError, match='fingerprint'):
        EncodecCodec({**codec_geometry(4, ENCODEC), 'weights_sha256': '0'*64}, weights=weights)


def test_duration_weighted_sampling_is_deterministic_and_length_biased(encodec_manifest):
    store = CodeStore(encodec_manifest)
    kwargs = dict(seed=7, microstep=3, batch_size=400, frames=10, by_duration=True)
    picks = store.training_descriptors(**kwargs)
    assert picks == CodeStore(encodec_manifest).training_descriptors(**kwargs)
    ids = store.manifest['splits']['train']
    longest, shortest = max(ids, key=lambda g: store.groups[g]['frames']), min(ids, key=lambda g: store.groups[g]['frames'])
    counts = {g: sum(d['group'] == g for d in picks) for g in (longest, shortest)}
    assert counts[longest] > 0 and counts[shortest] > 0
    uniform = store.training_descriptors(**{**kwargs, 'by_duration': False})
    assert uniform != picks


def test_edge_weight_ramps_smoothly_from_floor():
    from src.ar.data import edge_weight
    assert edge_weight(0, 100, .25, 10, 20) == pytest.approx(.25)
    assert edge_weight(100, 0, .25, 10, 20) == pytest.approx(.25)
    assert edge_weight(0, 0, .25, 10, 20) == pytest.approx(.0625)
    assert edge_weight(10, 20, .25, 10, 20) == 1.0 and edge_weight(5, 99, .25, 10, 20) == pytest.approx(.625)
    assert edge_weight(0, 0, .25, 0, 0) == 1.0  # zero-width ramps disable an edge
    middle = [edge_weight(t, 99, .25, 10, 0) for t in (0, 2.5, 5, 7.5, 10)]
    assert middle == sorted(middle)


def test_edge_weighting_moves_crops_inward_without_changing_sources(encodec_manifest):
    store = CodeStore(encodec_manifest)
    kwargs = dict(seed=7, microstep=3, batch_size=2000, frames=10, by_duration=True)
    off = store.training_descriptors(**kwargs)
    assert off == store.training_descriptors(**kwargs, edge_floor=1.0, edge_start_seconds=5, edge_end_seconds=5)
    edges = dict(edge_floor=.1, edge_start_seconds=.3, edge_end_seconds=.3)
    on = store.training_descriptors(**kwargs, **edges)
    assert on == CodeStore(encodec_manifest).training_descriptors(**kwargs, **edges)
    assert [d['group'] for d in on] == [d['group'] for d in off]
    def edge_share(picks):
        last = lambda d: store.groups[d['group']]['frames']-10
        return np.mean([d['start'] < 5 or last(d)-d['start'] < 5 for d in picks])
    assert edge_share(on) < .6*edge_share(off)
    with pytest.raises(ValueError, match='edge_floor'):
        TrainConfig(edge_floor=0.0)


def test_end_cutoff_keeps_every_crop_clear_of_the_track_end(encodec_manifest):
    store = CodeStore(encodec_manifest)
    frames, fps = 10, store.frame_rate
    ids = store.manifest['splits']['train']
    lengths = sorted(store.groups[g]['frames'] for g in ids)
    # A cutoff that leaves some recordings too short and others eligible.
    cut = max(1, (lengths[len(lengths)//2]-frames)//2)
    seconds = cut/fps
    for by_duration in (True, False):
        kwargs = dict(seed=7, microstep=3, batch_size=2000, frames=frames, by_duration=by_duration)
        off = store.training_descriptors(**kwargs)
        assert off == store.training_descriptors(**kwargs, exclude_end_seconds=0.0)
        on = store.training_descriptors(**kwargs, exclude_end_seconds=seconds)
        assert on == CodeStore(encodec_manifest).training_descriptors(**kwargs, exclude_end_seconds=seconds)
        assert all(d['start']+frames+cut <= store.groups[d['group']]['frames'] for d in on)
        assert any(d['start']+frames+cut > store.groups[d['group']]['frames'] for d in off)
        # Edge weighting still applies, measured from the cutoff.
        both = store.training_descriptors(**kwargs, exclude_end_seconds=seconds, edge_floor=.1,
                                          edge_start_seconds=.3, edge_end_seconds=.3)
        assert all(d['start']+frames+cut <= store.groups[d['group']]['frames'] for d in both)
    with pytest.raises(ValueError, match='long enough'):
        store.training_descriptors(seed=7, microstep=3, batch_size=4, frames=frames,
                                   exclude_end_seconds=(lengths[-1]+1)/fps)
    with pytest.raises(ValueError, match='exclude_end_seconds'):
        TrainConfig(exclude_end_seconds=-1.0)
    assert TrainConfig().exclude_end_seconds == 0.0


def test_end_floor_shapes_only_the_end_ramp(encodec_manifest):
    from src.ar.data import edge_weight
    assert edge_weight(0, 100, .25, 10, 20, .05) == pytest.approx(.25)
    assert edge_weight(100, 0, .25, 10, 20, .05) == pytest.approx(.05)
    assert edge_weight(100, 10, .25, 10, 20, .05) == pytest.approx(.525)
    assert edge_weight(100, 20, .25, 10, 20, .05) == 1.0
    assert edge_weight(3, 7, .25, 10, 20, None) == edge_weight(3, 7, .25, 10, 20)
    store = CodeStore(encodec_manifest)
    frames, fps = 10, store.frame_rate
    kwargs = dict(seed=7, microstep=3, batch_size=4000, frames=frames, by_duration=True)
    soft = dict(edge_floor=.5, edge_start_seconds=0.0, edge_end_seconds=.4)
    assert store.training_descriptors(**kwargs, **soft) == store.training_descriptors(**kwargs, **soft, edge_end_floor=.5)
    # Hybrid: hard cutoff, then an S-curve from a low floor measured from the cutoff.
    cut = 3
    near = lambda picks: np.mean([store.groups[d['group']]['frames']-cut-frames-d['start'] < 5 for d in picks])
    plain = store.training_descriptors(**kwargs, exclude_end_seconds=cut/fps)
    hybrid = dict(exclude_end_seconds=cut/fps, edge_end_seconds=.4, edge_end_floor=.02)
    picks = store.training_descriptors(**kwargs, **hybrid)
    assert picks == CodeStore(encodec_manifest).training_descriptors(**kwargs, **hybrid)
    assert all(d['start']+frames+cut <= store.groups[d['group']]['frames'] for d in picks)
    assert [d['group'] for d in picks] == [d['group'] for d in plain]
    assert near(picks) < .6*near(plain)
    for bad in (0.0, 1.5, float('nan')):
        with pytest.raises(ValueError, match='edge_end_floor'):
            TrainConfig(edge_end_floor=bad)
    assert TrainConfig().edge_end_floor is None


def test_routine_sample_prompts_come_from_distinct_mid_song_windows(encodec_manifest):
    from src.ar.train import sample_prompt_descriptors
    store = CodeStore(encodec_manifest)
    windows = store.evaluation_descriptors('val', 10)
    songs = windows[1::3]
    picks = sample_prompt_descriptors(store, 10, len(songs))
    assert len({d['group'] for d in picks}) == len(picks) and all(d in songs for d in picks)
    more = sample_prompt_descriptors(store, 10, len(songs)+2)
    assert len(more) == len(songs)+2 and all(d in windows for d in more) and more[:len(songs)] == songs


def test_length_cap_is_ignored_only_by_evaluation_codec_comparison():
    from src.ar.codecs import same_codec_except_length_cap
    base = {'model': 'encodec_32khz', 'n_codebooks': 4,
            'encoder_settings': {'max_seconds_after_trim': 1200, 'chunk_seconds': 30}}
    longer = {**base, 'encoder_settings': {**base['encoder_settings'], 'max_seconds_after_trim': 3600.0}}
    other = {**base, 'encoder_settings': {**base['encoder_settings'], 'chunk_seconds': 10}}
    assert base != longer and same_codec_except_length_cap(base, longer)
    assert not same_codec_except_length_cap(base, other)
    assert not same_codec_except_length_cap(base, {**base, 'n_codebooks': 8})
