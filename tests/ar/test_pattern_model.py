from dataclasses import replace

import pytest
import torch

from src.ar.config import ModelConfig
from src.ar.model import AudioAR
from src.ar.pattern import delayed_pattern, masked_metrics, revert_pattern
from src.ar.train import predict_batch


@pytest.mark.parametrize('frames,codebooks', [(1, 1), (1, 4), (7, 1), (7, 4), (1, 8), (7, 8)])
def test_pattern_roundtrip_and_counts(frames, codebooks):
    codes = torch.randint(0, 1024, (2, frames, codebooks))
    sequence, valid = delayed_pattern(codes)
    assert torch.equal(revert_pattern(sequence, frames), codes)
    assert valid.sum() == codes.numel()
    assert (sequence[:, 0] == 1024).all()
    assert (sequence[~valid] == 1024).all()
    for k in range(codebooks):
        assert torch.equal(sequence[:, 1+k:1+k+frames, k], codes[..., k])


def test_unequal_lengths_ignore_arbitrary_padding():
    codes = torch.randint(0, 1024, (2, 8, 4))
    codes[0, 3:] = -999
    seq, valid = delayed_pattern(codes, torch.tensor([3, 8]))
    assert valid.sum() == (3+8)*4
    assert (seq[~valid] == 1024).all()


def test_masked_targets_cannot_change_loss():
    codes = torch.randint(0, 1024, (2, 8, 4))
    seq, valid = delayed_pattern(codes, torch.tensor([3, 8]))
    logits = torch.randn(2, 11, 4, 1024, requires_grad=True)
    y, mask = seq[:, 1:], valid[:, 1:]
    loss = masked_metrics(logits, y, mask)[0]
    changed = y.clone().masked_fill(~mask, -100000)
    assert torch.equal(loss, masked_metrics(logits, changed, mask)[0])
    loss.backward()
    assert (logits.grad[~mask] == 0).all()
    with pytest.raises(ValueError, match='valid target'):
        masked_metrics(logits, y, torch.zeros_like(mask))


@pytest.mark.parametrize('lengths', [torch.tensor([0]), torch.tensor([9])])
def test_invalid_training_lengths(lengths):
    with pytest.raises(ValueError):
        delayed_pattern(torch.ones(1, 8, 4, dtype=torch.long), lengths)


def test_causal_and_cached_chunks(tiny_config):
    torch.manual_seed(1)
    model = AudioAR(tiny_config).eval()
    x = torch.randint(0, 1025, (2, 12, tiny_config.n_codebooks))
    with torch.no_grad():
        full = model(x)
        changed = x.clone()
        changed[:, 6:] = torch.randint(0, 1025, changed[:, 6:].shape)
        torch.testing.assert_close(full[:, :6], model(changed)[:, :6], rtol=1e-5, atol=1e-6)
        for chunks in ([1]*12, [3, 5, 4]):
            position, cache, parts = 0, None, []
            for size in chunks:
                logits, cache = model(x[:, position:position+size], cache, use_cache=True)
                parts.append(logits)
                position += size
            cached = torch.cat(parts, 1)
            torch.testing.assert_close(full, cached, rtol=1e-4, atol=1e-5)
            assert torch.equal(full.argmax(-1), cached.argmax(-1))
            assert cache.position == x.size(1)


def test_training_validation_same_predictor(tiny_config):
    model = AudioAR(tiny_config).eval()
    codes = torch.randint(0, 1024, (2, 8, tiny_config.n_codebooks))
    lengths = torch.tensor([4, 8])
    seq, mask = delayed_pattern(codes, lengths)
    expected = masked_metrics(model(seq[:, :-1]), seq[:, 1:], mask[:, 1:])
    actual = predict_batch(model, codes, lengths)
    for a, b in zip(actual, expected):
        assert torch.equal(a, b)


def test_codebooks_have_distinct_embeddings(tiny_config):
    model = AudioAR(tiny_config).eval()
    x = torch.arange(tiny_config.n_codebooks).view(1, 1, -1)
    assert not torch.equal(model(x), model(x.flip(-1)))


def test_context_and_invalid_geometry(tiny_config):
    model = AudioAR(replace(tiny_config, max_seq_len=4))
    with pytest.raises(ValueError, match='context'):
        model(torch.ones(1, 5, tiny_config.n_codebooks, dtype=torch.long))
    with pytest.raises(ValueError):
        ModelConfig(d_model=31)
    with pytest.raises(ValueError):
        ModelConfig(n_kv_heads=3)


def test_bfloat16_autocast_keeps_loss_and_gradients_finite(tiny_config):
    model = AudioAR(tiny_config)
    codes = torch.randint(0, 1024, (2, 8, tiny_config.n_codebooks))
    with torch.autocast('cpu', dtype=torch.bfloat16):
        loss, _, _, _ = predict_batch(model, codes, torch.tensor([5, 8]))
    assert loss.dtype == torch.float32 and torch.isfinite(loss)
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
