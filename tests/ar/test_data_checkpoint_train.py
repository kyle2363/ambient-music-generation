from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys

import pytest
import torch

from src.ar.checkpoint import load_model, read_checkpoint, save_checkpoint
from src.ar.config import TrainConfig
from src.ar.data import CodeStore
from src.ar.model import AudioAR
from src.ar.train import evaluate, learning_rate, train


def test_dedup_grouped_split_and_stable_crops(manifest_path):
    store = CodeStore(manifest_path)
    assert len(store.groups) == 20
    duplicate = next(g for g in store.groups.values() if 'duplicate' in g['stems'])
    assert duplicate['artists'] == ['A', 'B', 'C']
    assert store.manifest['deduplication']['unique_encoded_payloads'] == 21
    assert any(len(g['payload_hashes']) == 2 for g in store.groups.values())
    split_sets = [set(x) for x in store.manifest['splits'].values()]
    assert not any(a & b for i, a in enumerate(split_sets) for b in split_sets[i+1:])
    kwargs = dict(seed=42, microstep=13, batch_size=4, frames=32)
    assert store.training_descriptors(**kwargs) == CodeStore(manifest_path).training_descriptors(**kwargs)
    assert store.evaluation_descriptors('val', 32) == store.evaluation_descriptors('val', 32)
    codes, lengths = store.batch([{'group': duplicate['id'], 'start': 0}], 32)
    assert lengths.tolist() == [20]
    assert (codes[:, 20:] == 1024).all()


def test_detects_modified_cache(manifest_path):
    store = CodeStore(manifest_path)
    path = Path(store.manifest['cache_bin'])
    with path.open('r+b') as f:
        f.write(b'\0\0')
    with pytest.raises(ValueError, match='contents changed'):
        CodeStore(manifest_path)


def test_weights_only_fresh_interpreter_and_strict_loading(tiny_config, manifest_path, tmp_path):
    store = CodeStore(manifest_path)
    model = AudioAR(tiny_config).eval()
    checkpoint = tmp_path/'model.pt'
    save_checkpoint(checkpoint, model, codec=store.manifest['codec'], dataset_fingerprint=store.fingerprint,
                    train_config={})
    loaded, _ = load_model(checkpoint)
    tokens = torch.ones(1, 3, 4, dtype=torch.long)
    assert torch.equal(model(tokens), loaded(tokens))
    result = subprocess.run([sys.executable, '-B', '-c',
        'import torch,sys; p=torch.load(sys.argv[1],weights_only=True); assert p["format_version"]==2', str(checkpoint)],
        capture_output=True, text=True, timeout=40)
    assert result.returncode == 0, result.stderr
    with pytest.raises(ValueError, match='different dataset'):
        load_model(checkpoint, dataset_fingerprint='wrong')
    payload = read_checkpoint(checkpoint)
    del payload['model']['heads.0.weight']
    torch.save(payload, checkpoint)
    with pytest.raises(RuntimeError, match='Missing key'):
        load_model(checkpoint)
    torch.save({'model': {}}, checkpoint)
    with pytest.raises(ValueError, match='legacy'):
        load_model(checkpoint)


def make_config(tiny_config, manifest_path, out):
    return TrainConfig(model=replace(tiny_config, d_model=16, n_layers=1, ff_hidden=32, dropout=.1),
        manifest=str(manifest_path), out_dir=str(out), seconds=.2, batch_size=2, grad_accum=2,
        max_steps=4, warmup_steps=1, eval_every=2, save_every=2, eval_windows=1, bf16=False,
        sample_every=0, sample_count=0, prompt_sample_count=0, prompt_seconds=0)


def test_real_trainer_resume_matches_uninterrupted(tiny_config, manifest_path, tmp_path):
    cfg = make_config(tiny_config, manifest_path, tmp_path/'continuous')
    train(cfg, finalize=False)
    split = replace(cfg, out_dir=str(tmp_path/'split'))
    first = train(split, stop_after=2, finalize=False)
    assert not first['completed'] and first['step'] == 2
    final = train(replace(split, sample_count=1), resume=first['checkpoint'], finalize=False)
    assert final['completed'] and final['microstep'] == 8
    a, b = read_checkpoint(Path(cfg.out_dir)/'last.pt'), read_checkpoint(final['checkpoint'])
    for name in a['model']:
        assert torch.equal(a['model'][name], b['model'][name]), name
    assert a['valid_tokens'] == b['valid_tokens']
    records = [json.loads(x) for x in (Path(split.out_dir)/'metrics.jsonl').read_text().splitlines()]
    assert [r['step'] for r in records if r['kind'] == 'train'] == [1, 2, 3, 4]
    with pytest.raises(ValueError, match='original training configuration'):
        train(replace(split, lr=.001), resume=final['checkpoint'], finalize=False)


def test_schedule_floor_and_warmup(tiny_config, manifest_path, tmp_path):
    cfg = replace(make_config(tiny_config, manifest_path, tmp_path/'run'), max_steps=10, warmup_steps=2)
    assert learning_rate(0, cfg) == cfg.lr/2
    assert learning_rate(1, cfg) == cfg.lr
    assert learning_rate(9, cfg) == cfg.min_lr
    assert learning_rate(100, cfg) == cfg.min_lr


def test_full_validation_final_selection(tiny_config, manifest_path, tmp_path):
    cfg = make_config(tiny_config, manifest_path, tmp_path/'finalize')
    train(cfg)
    selection = json.loads((Path(cfg.out_dir)/'selection.json').read_text())
    assert not selection['test_evaluated']
    assert selection['listening_review_required']
    assert selection['selected']['full_validation']['windows'] == 3


def test_explicit_extension(tiny_config, manifest_path, tmp_path):
    cfg = make_config(tiny_config, manifest_path, tmp_path/'extension')
    first = train(cfg, stop_after=2, finalize=False)
    result = train(cfg, resume=first['checkpoint'], extend_steps=4, finalize=False)
    assert result['step'] == 6 and result['microstep'] == 12
    saved = read_checkpoint(result['checkpoint'])
    assert saved['train_config']['max_steps'] == 6
