import pytest
import torch
from dataclasses import replace

from src.ar.model import AudioAR
from src.ar.pattern import delayed_pattern
from src.ar.sampling import choose, sample_codes, validate_sampling


@pytest.mark.parametrize('prompt_frames', [0, 1, 3, 7])
def test_prompt_and_cache_equivalence(tiny_config, prompt_frames):
    torch.manual_seed(4)
    model = AudioAR(tiny_config).eval()
    prompt = torch.randint(0, 1024, (1, prompt_frames, tiny_config.n_codebooks))
    cached = sample_codes(model, 7, prompt=prompt, temperature=0, use_cache=True)
    full = sample_codes(model, 7, prompt=prompt, temperature=0, use_cache=False)
    assert torch.equal(cached, full)
    assert torch.equal(cached[:, :prompt_frames], prompt)
    assert cached.min() >= 0 and cached.max() < 1024


def test_exact_delayed_inputs_and_first_code_not_fixed(tiny_config, monkeypatch):
    model = AudioAR(tiny_config).eval()
    reference = torch.randint(0, 1024, (1, 4, tiny_config.n_codebooks))
    reference[:, 0, 0] = 17
    seen = []
    forward = model.forward
    def record(tokens, *args, **kwargs):
        seen.append(tokens.clone())
        return forward(tokens, *args, **kwargs)
    monkeypatch.setattr(model, 'forward', record)
    out = sample_codes(model, 4, prompt=reference, temperature=0)
    assert torch.equal(out, reference)
    expected, _ = delayed_pattern(reference)
    assert torch.equal(torch.cat(seen, dim=1), expected[:, :-1])


def test_seed_and_training_mode_restoration(tiny_config):
    model = AudioAR(tiny_config).train()
    state = torch.get_rng_state().clone()
    a = sample_codes(model, 7, seed=6)
    b = sample_codes(model, 7, seed=6)
    assert torch.equal(a, b)
    assert model.training
    assert torch.equal(state, torch.get_rng_state())


@pytest.mark.parametrize('temperature,top_k,top_p', [(-1, 0, 1), (float('nan'), 0, 1), (1, -1, 1), (1, 1025, 1), (1, 0, 0), (1, 0, 1.1)])
def test_invalid_sampling(temperature, top_k, top_p):
    with pytest.raises(ValueError):
        validate_sampling(temperature, top_k, top_p)


def test_nucleus_keeps_crossing_token():
    generator = torch.Generator().manual_seed(42)
    # p=.7 requires both the .6 and .3 tokens, not only .6.
    logits = torch.tensor([[.6, .3, .1]]).log().expand(1000, -1)
    out = choose(logits, 1, 0, .7, generator)
    assert set(out.tolist()) == {0, 1}


def test_invalid_prompt_and_frames(tiny_config):
    model = AudioAR(tiny_config)
    with pytest.raises(ValueError):
        sample_codes(model, 0)
    with pytest.raises(ValueError):
        sample_codes(model, 4, prompt=torch.ones(1, 5, 4, dtype=torch.long))
    with pytest.raises(ValueError):
        sample_codes(model, 4, prompt=torch.full((1, 2, 4), 1024, dtype=torch.long))


def test_two_second_prompt_delayed_boundary(tiny_config):
    model = AudioAR(replace(tiny_config, max_seq_len=200)).eval()
    prompt = torch.randint(0, 1024, (1, 150, tiny_config.n_codebooks))
    cached = sample_codes(model, 154, prompt=prompt, temperature=0)
    full = sample_codes(model, 154, prompt=prompt, temperature=0, use_cache=False)
    assert torch.equal(cached, full)
    assert torch.equal(cached[:, :150], prompt)


def test_per_codebook_temperature(tiny_config):
    from src.ar.sampling import temperatures
    k = tiny_config.n_codebooks
    model = AudioAR(tiny_config).eval()
    # All-zero per-codebook temperatures equal scalar greedy decoding.
    assert torch.equal(sample_codes(model, 5, temperature=[0.]*k), sample_codes(model, 5, temperature=0))
    assert temperatures(0.5, k) == [0.5]*k
    with pytest.raises(ValueError):
        temperatures([1.]*(k+1), k)
    with pytest.raises(ValueError):
        sample_codes(model, 5, temperature=[1.]*(k-1)+[-1.])


def test_harness_memorisation_runs():
    import numpy as np
    from bench.ar_v4_harness import longest_shared_run, window_hashes
    train = np.arange(500) % 97
    index = np.unique(window_hashes(train, 10))
    copied = np.concatenate([np.full(5, 1000), train[100:140], np.full(5, 1001)])
    assert longest_shared_run(copied, index, 10)[0] == 40
    assert longest_shared_run(np.full(30, 1000), index, 10) == (0, 0)
    assert window_hashes(np.arange(5), 10).size == 0
    held = np.zeros(60, dtype=np.int64)
    held_index = np.unique(window_hashes(held, 10))
    assert longest_shared_run(held, held_index, 10)[0] == 60
    assert longest_shared_run(held, held_index, 10, min_distinct=2) == (0, 0)
