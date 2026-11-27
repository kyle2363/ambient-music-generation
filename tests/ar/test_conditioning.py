from dataclasses import replace
import json
from pathlib import Path

import pytest
import torch

from src.ar.checkpoint import load_model, read_checkpoint
from src.ar.conditioning import (LONG_BUCKET, UNKNOWN_REMAINING, batch_buckets, bucket,
                                 capped_groups, generation_buckets, row_buckets)
from src.ar.config import ModelConfig
from src.ar.data import CodeStore
from src.ar.model import AudioAR
from src.ar.pattern import delayed_pattern
from src.ar.sampling import sample_codes
from src.ar.train import evaluate, train

from .test_data_checkpoint_train import make_config


def test_bucket_boundaries():
    seconds = torch.tensor([0., 4.99, 5., 14.99, 15., 29.99, 30., 59.99, 60., 3600.], dtype=torch.float64)
    assert bucket(seconds).tolist() == [0, 0, 1, 1, 2, 2, 3, 3, 4, 4]


def test_row_buckets_track_positions():
    # 50 Hz, crop starting at 10 s in a 70 s track: elapsed 10 s -> bucket 1, remaining 60 s -> 4.
    elapsed, remaining = row_buckets(500, 3500, 3, 50)
    assert elapsed.tolist() == [1, 1, 1] and remaining.tolist() == [4, 3, 3]
    # Rows past the track end clamp to the last frame instead of going negative.
    elapsed, remaining = row_buckets(3490, 3500, 20, 50)
    assert remaining.min() == 0 and elapsed.max() == 4
    _, remaining = row_buckets(0, 3500, 4, 50, end_known=False)
    assert remaining.tolist() == [UNKNOWN_REMAINING]*4


def test_generation_default_and_ending_ramp():
    e, r = generation_buckets(2, 10, 50)
    assert e.shape == (2, 10) and (e == 4).all() and (r == LONG_BUCKET).all()
    _, r = generation_buckets(1, 1000, 50, end_seconds=20)
    assert r[0, 0] == 2 and r[0, -1] == 0 and bool((r[0, 1:] <= r[0, :-1]).all())


def test_capped_groups_map_to_unknown(manifest_path):
    store = CodeStore(manifest_path)
    assert capped_groups(store) == set()
    gid = sorted(store.groups)[0]
    store._capped_groups = {gid}
    _, remaining = batch_buckets(store, [{'group': gid, 'start': 0}], 5)
    assert (remaining == UNKNOWN_REMAINING).all()


def test_model_requires_buckets_exactly_when_conditioned(tiny_config):
    tokens = torch.zeros(1, 3, tiny_config.n_codebooks, dtype=torch.long)
    plain = AudioAR(tiny_config)
    conditioned = AudioAR(replace(tiny_config, time_conditioning=True))
    zeros = (torch.zeros(1, 3, dtype=torch.long),)*2
    with pytest.raises(ValueError):
        plain(tokens, time_buckets=zeros)
    with pytest.raises(ValueError):
        conditioned(tokens)
    assert conditioned(tokens, time_buckets=zeros).shape[:2] == (1, 3)
    assert not any('elapsed' in k for k in plain.state_dict())


@pytest.mark.parametrize('prompt_frames', [0, 3])
def test_conditioned_cache_equivalence_and_prompt(tiny_config, prompt_frames):
    torch.manual_seed(3)
    model = AudioAR(replace(tiny_config, time_conditioning=True)).eval()
    prompt = torch.randint(0, 1024, (2, prompt_frames, tiny_config.n_codebooks))
    k = tiny_config.n_codebooks
    time = generation_buckets(2, 8+k-1, 1, end_seconds=8)  # 1 Hz so buckets change within the clip
    cached = sample_codes(model, 8, prompt=prompt, temperature=0, time_buckets=time)
    full = sample_codes(model, 8, prompt=prompt, temperature=0, time_buckets=time, use_cache=False)
    assert torch.equal(cached, full)
    assert torch.equal(cached[:, :prompt_frames], prompt)
    # The conditioning reaches the logits.
    other = (torch.zeros_like(time[0]), torch.zeros_like(time[1]))
    tokens, _ = delayed_pattern(cached)
    assert not torch.allclose(model(tokens[:, :-1], time_buckets=time), model(tokens[:, :-1], time_buckets=other))


def test_validation_uses_true_positions(tiny_config, manifest_path, monkeypatch):
    store = CodeStore(manifest_path)
    model = AudioAR(replace(tiny_config, time_conditioning=True))
    seen = []
    import src.ar.conditioning as conditioning
    original = conditioning.batch_buckets
    monkeypatch.setattr(conditioning, 'batch_buckets', lambda s, d, *a, **kw: (seen.extend(d), original(s, d, *a, **kw))[1])
    descriptors = store.evaluation_descriptors('val', 10)[:2]
    evaluate(model, store, descriptors, 10, batch_size=2)
    assert seen == descriptors


def test_conditioned_training_resumes_and_strict_loads(tiny_config, manifest_path, tmp_path):
    cfg = make_config(tiny_config, manifest_path, tmp_path/'run')
    cfg = replace(cfg, model=replace(cfg.model, time_conditioning=True))
    result = train(cfg, stop_after=2, finalize=False)
    final = train(cfg, resume=result['checkpoint'], finalize=False)
    assert final['completed']
    model, payload = load_model(final['checkpoint'])
    assert model.config.time_conditioning and 'elapsed_embedding.weight' in payload['model']
    # A checkpoint whose config predates the field loads as unconditional.
    assert ModelConfig(**{k: v for k, v in payload['model_config'].items() if k != 'time_conditioning'}).time_conditioning is False
