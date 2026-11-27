"""Latent diffusion: store, model, flow loss, sampler and trainer on a synthetic
latent corpus. CPU only; no VAE and no data/ files."""
from dataclasses import replace
import json
import subprocess
import sys

import numpy as np
import pytest
import torch

from src.ar.data import fingerprint
from src.ld.data import LatentStore
from src.ld.flow import flow_loss, prefix_mask, sample
from src.ld.model import LatentDiT, LDModelConfig
from src.ld import train as T

TINY = LDModelConfig(latent_dim=4, d_model=32, n_layers=2, n_heads=4, ff_hidden=64)


def make_store(tmp_path, lengths=(300, 200, 120, 90), splits=('train', 'train', 'val', 'test')):
    rng = np.random.default_rng(0)
    songs, offset, parts = [], 0, []
    for i, (n, split) in enumerate(zip(lengths, splits)):
        values = (rng.standard_normal((n, 4))*2+1).astype(np.float16)
        parts.append(values)
        songs.append({'group': f'g{i}', 'stem': f's{i}', 'split': split, 'offset': offset, 'frames': n})
        offset += n
    np.concatenate(parts).tofile(tmp_path/'latents.bin')
    train = np.concatenate([p for p, s in zip(parts, splits) if s == 'train']).astype(np.float64)
    body = {'format_version': 1, 'kind': 'sao_vae_latents', 'dtype': 'float16', 'frames': offset,
            'sample_rate': 44100, 'hop_length': 2048, 'latent_dim': 4, 'frame_rate': 44100/2048,
            'train_stats': {'frames': len(train), 'mean': train.mean(0).tolist(), 'std': train.std(0).tolist()},
            'splits': {k: [s['group'] for s in songs if s['split'] == k] for k in ('train', 'val', 'test')},
            'songs': songs}
    (tmp_path/'manifest.json').write_text(json.dumps({**body, 'fingerprint': fingerprint(body)}), encoding='utf-8')
    return tmp_path/'manifest.json'


def test_store_scales_and_batches_deterministically(tmp_path):
    store = LatentStore(make_store(tmp_path))
    a, b = store.train_batch(8, 64, 1, 5), store.train_batch(8, 64, 1, 5)
    assert a.shape == (8, 64, 4) and torch.equal(a, b)
    assert not torch.equal(a, store.train_batch(8, 64, 1, 6))
    whole = torch.cat([store.window(g, 0, store.songs[g]['frames']) for g in store.splits['train']])
    assert whole.mean(0).abs().max() < 1e-2 and (whole.std(0)-1).abs().max() < 1e-2
    assert store.eval_windows('val', 64, 5) == [('g2', 28)]
    assert store.eval_windows('test', 100, 5) == []           # too short: excluded


def test_store_rejects_a_changed_manifest(tmp_path):
    path = make_store(tmp_path)
    m = json.loads(path.read_text(encoding='utf-8'))
    m['frames'] += 1
    path.write_text(json.dumps(m), encoding='utf-8')
    with pytest.raises(ValueError):
        LatentStore(path)


def test_model_is_bidirectional_and_zero_initialised():
    torch.manual_seed(0)
    model = LatentDiT(TINY)
    x, t = torch.randn(1, 16, 4), torch.rand(1, 16)
    assert torch.equal(model(x, t), torch.zeros(1, 16, 4))   # zero head at init
    torch.nn.init.normal_(model.head.weight)
    y = model(x, t)
    x2 = x.clone()
    x2[0, -1] += 1
    assert not torch.allclose(model(x2, t)[0, 0], y[0, 0])  # early positions see later ones


def test_loss_ignores_prefix_positions():
    torch.manual_seed(0)
    model = LatentDiT(TINY)
    torch.nn.init.normal_(model.head.weight, std=.1)
    x0 = torch.randn(2, 16, 4)
    prefix = torch.zeros(2, 16, dtype=torch.bool)
    prefix[:, :6] = True
    changed = x0.clone()
    changed[:, :6] += 5                                       # changes the prefix only
    g = lambda: torch.Generator().manual_seed(1)
    a = flow_loss(model, x0, g(), prefix=prefix, t=torch.tensor([.5, .5]))
    b = flow_loss(model, changed, g(), prefix=prefix, t=torch.tensor([.5, .5]))
    assert a != b                                             # the prefix is context ...
    prefix_all = torch.ones_like(prefix)
    prefix_all[:, -1] = False
    assert torch.isfinite(flow_loss(model, x0, g(), prefix=prefix_all))
    lengths = prefix_mask(1000, 100, torch.Generator().manual_seed(0)).sum(1)
    assert (lengths == 0).float().mean().item() == pytest.approx(.5, abs=.06) and lengths.max() <= 50


def test_sampler_keeps_the_prefix_exactly():
    torch.manual_seed(0)
    model = LatentDiT(TINY)
    torch.nn.init.normal_(model.head.weight)
    prefix = torch.randn(2, 5, 4)
    x = sample(model, 12, batch=2, steps=4, prefix=prefix, generator=torch.Generator().manual_seed(0))
    assert x.shape == (2, 12, 4) and torch.equal(x[:, :5], prefix)
    assert torch.isfinite(x).all()


def test_sample_long_keeps_each_context_and_length():
    from src.ld.flow import sample_long
    torch.manual_seed(0)
    model = LatentDiT(TINY)
    torch.nn.init.normal_(model.head.weight)
    calls = []
    original = model.forward
    def spy(x, t):
        calls.append((x.detach().clone(), t))
        return original(x, t)
    model.forward = spy
    x = sample_long(model, 12, 30, context=4, steps=2, generator=torch.Generator().manual_seed(0))
    assert x.shape == (1, 30, 4) and torch.isfinite(x).all()
    # windows: 12 new, then +8, +8, +8 (36 >= 30) -> four windows of two steps each
    assert len(calls) == 8
    assert torch.equal(calls[2][0][:, :4], x[:, 8:12]) and (calls[2][1][:, :4] == 0).all()
    assert torch.equal(calls[4][0][:, :4], x[:, 16:20])
    with pytest.raises(ValueError):
        sample_long(model, 12, 30, context=12)


def test_decode_chunked_matches_whole_for_a_local_decoder():
    from src.ld.generate import decode_chunked
    class Fake:
        hop_length = 3
        def decode(self, latents):              # each latent -> hop samples of its first channel
            return latents[:, :1].T.repeat_interleave(3, 1).repeat(2, 1)
    latents = torch.randn(1100, 4)
    whole = Fake().decode(latents)
    assert torch.equal(decode_chunked(Fake(), latents), whole)


def config(tmp_path, store=None, **kw):
    values = dict(model=TINY, manifest=str(store or make_store(tmp_path)), out_dir=str(tmp_path/'run'), frames=32,
                  batch_size=4, max_steps=40, warmup_steps=5, eval_every=10, save_every=5, snapshot_every=20,
                  eval_windows=4, bf16=False, lr=3e-3)
    values.update(kw)
    return T.LDTrainConfig(**values)


def test_resume_is_exact(tmp_path):
    cfg = config(tmp_path)
    T.train(cfg, stop_after=20)
    straight = T.load_checkpoint(tmp_path/'run'/'last.pt')
    other = config(tmp_path, out_dir=str(tmp_path/'run2'))
    T.train(other, stop_after=10)
    T.train(other, resume=tmp_path/'run2'/'last.pt', stop_after=10)
    resumed = T.load_checkpoint(tmp_path/'run2'/'last.pt')
    assert resumed['step'] == straight['step'] == 20
    for key in ('model', 'ema'):
        for name, value in straight[key].items():
            assert torch.allclose(value, resumed[key][name], atol=1e-6), name


def test_resume_rejects_a_changed_config(tmp_path):
    T.train(config(tmp_path), stop_after=5)
    with pytest.raises(ValueError, match='original training configuration'):
        T.train(config(tmp_path, lr=1e-3), resume=tmp_path/'run'/'last.pt', stop_after=5)
    with pytest.raises(ValueError, match='already has a checkpoint'):
        T.train(config(tmp_path), stop_after=5)


def test_generation_rejects_a_replaced_corpus(tmp_path, monkeypatch):
    from src.ld.generate import main
    cfg = config(tmp_path)
    T.train(cfg, stop_after=0)
    make_store(tmp_path, lengths=(301, 200, 120, 90))
    out = tmp_path/'samples'
    monkeypatch.setattr(sys, 'argv', ['generate', '--device', 'cpu', '--checkpoint',
                                     str(tmp_path/'run'/'last.pt'), '--out', str(out)])
    with pytest.raises(ValueError, match='corpus differs'):
        main()
    assert not out.exists()


def test_memorises_one_window(tmp_path):
    """Fits a single window: its loss falls well below the untrained value."""
    store = make_store(tmp_path, lengths=(32, 64, 40), splits=('train', 'val', 'test'))
    cfg = config(tmp_path, store, max_steps=300, warmup_steps=10, eval_every=1000, save_every=1000, snapshot_every=1000,
                 prefix_probability=0.)
    T.train(cfg)
    x0 = LatentStore(cfg.manifest).window('g0', 0, 32)[None]
    def loss(model):
        return sum(flow_loss(model, x0, torch.Generator().manual_seed(k), t=torch.tensor([level])).item()
                   for k in range(4) for level in (.3, .5, .7))
    torch.manual_seed(cfg.seed)
    before = loss(LatentDiT(TINY))
    trained, _, _ = T.model_from_checkpoint(tmp_path/'run'/'last.pt', weights='model')
    assert loss(trained) < .6*before


def test_trainer_does_not_import_diffusers():
    code = 'import sys, src.ld.train, src.ld.data, src.ld.flow, src.ld.model; print("diffusers" in sys.modules)'
    assert subprocess.run([sys.executable, '-c', code], capture_output=True, text=True,
                          check=True).stdout.strip() == 'False'


def test_warm_start_loads_weights_into_a_longer_window(tmp_path):
    T.train(config(tmp_path), stop_after=10)
    source = T.load_checkpoint(tmp_path/'run'/'last.pt')
    longer = config(tmp_path, out_dir=str(tmp_path/'long'), frames=64, init_from=str(tmp_path/'run'/'last.pt'))
    T.train(longer, stop_after=0)
    warm = T.load_checkpoint(tmp_path/'long'/'last.pt')
    assert warm['step'] == 0
    for key in ('model', 'ema'):
        for name, value in source[key].items():
            assert torch.equal(value, warm[key][name]), name
    info = json.loads((tmp_path/'long'/'init_from.json').read_text(encoding='utf-8'))
    assert info['step'] == 10 and len(info['sha256']) == 64
    T.train(longer, resume=tmp_path/'long'/'last.pt', stop_after=3)
    assert T.load_checkpoint(tmp_path/'long'/'last.pt')['step'] == 3
    other = LDModelConfig(latent_dim=4, d_model=32, n_layers=3, n_heads=4, ff_hidden=64)
    with pytest.raises(ValueError, match='different model configuration'):
        T.train(config(tmp_path, out_dir=str(tmp_path/'bad'), model=other, init_from=str(tmp_path/'run'/'last.pt')),
                stop_after=1)


def test_resume_accepts_a_checkpoint_saved_before_init_from_existed(tmp_path):
    T.train(config(tmp_path), stop_after=5)
    path = tmp_path/'run'/'last.pt'
    payload = torch.load(path, weights_only=True)
    del payload['train_config']['init_from']
    del payload['train_config']['expand_depth_on_init']
    torch.save(payload, path)
    T.train(config(tmp_path), resume=path, stop_after=2)
    assert T.load_checkpoint(path)['step'] == 7


def test_depth_expansion_preserves_predictions_and_learns(tmp_path):
    base = config(tmp_path)
    T.train(base, stop_after=5)
    source = tmp_path/'run'/'last.pt'
    deep = replace(base, out_dir=str(tmp_path/'deep'), model=replace(TINY, n_layers=4),
                   init_from=str(source), expand_depth_on_init=True)
    T.train(deep, stop_after=0)
    checkpoint = tmp_path/'deep'/'last.pt'
    x, t = torch.randn(2, 16, 4), torch.rand(2, 16)
    with torch.no_grad():
        for weights in ('model', 'ema'):
            original, _, _ = T.model_from_checkpoint(source, weights=weights)
            expanded, warm, _ = T.model_from_checkpoint(checkpoint, weights=weights)
            assert torch.equal(original(x, t), expanded(x, t))
    assert warm['step'] == 0 and not warm['optimizer']['state']
    T.train(deep, resume=checkpoint, stop_after=1)
    resumed = T.load_checkpoint(checkpoint)
    assert resumed['step'] == 1
    for index in range(TINY.n_layers, deep.model.n_layers):
        for projection in ('out', 'down'):
            key = f'blocks.{index}.{projection}.weight'
            assert torch.count_nonzero(resumed['model'][key]) > 0
    with pytest.raises(ValueError, match='otherwise identical'):
        T.train(replace(deep, out_dir=str(tmp_path/'bad'), model=replace(deep.model, n_heads=2)), stop_after=0)


def test_recomputed_rope_gives_identical_outputs_and_gradients():
    import src.ld.model as LM
    torch.manual_seed(0)
    model = LatentDiT(TINY)
    torch.nn.init.normal_(model.head.weight)
    x, t = torch.randn(2, 16, 4), torch.rand(2, 16)
    def run():
        model.zero_grad()
        out = model(x, t)
        out.square().sum().backward()
        return out.detach(), [p.grad.clone() for p in model.parameters()]
    a, ga = run()
    original = LM.rope
    LM.rope = lambda v, theta: LM.rotate(v, 0, theta)
    try:
        b, gb = run()
    finally:
        LM.rope = original
    assert torch.equal(a, b) and all(torch.equal(u, v) for u, v in zip(ga, gb))
