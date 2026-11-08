from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import torch

from src.ar.config import ModelConfig, TrainConfig
from src.ar.data import CodeStore, atomic_json, codec_geometry, file_hash, fingerprint, prepare_manifest
from src.ar.model import AudioAR
from src.ar.pattern import delayed_pattern
from src.ar.project_codebooks import project
from src.ar.sampling import sample_codes
from src.ar_guided.guide import RECIPE, aligned, control, extract, fit, normalize
from src.ar_guided.listen import blind_order, write_blind
from src.ar_guided.model import BoundGuide, GuidedAR
from src.ar_guided.train import Bank, drop_training_guide, load, train


def test_guide_tracks_known_pitch_energy_and_has_no_bin_leakage():
    t = torch.arange(6000)/24000
    waveform = torch.cat([.1*torch.sin(2*torch.pi*440*t), .3*torch.sin(2*torch.pi*523.251*t)])
    raw = extract(waveform)
    assert raw[0, :12].argmax() == 9  # A
    assert raw[1, :12].argmax() == 0  # C
    assert float(raw[1, 12]-raw[0, 12]) == pytest.approx(20*np.log10(3), abs=.02)
    changed = waveform.clone()
    changed[6000:] = 0
    assert torch.equal(extract(changed)[0], raw[0])
    stats = fit(raw[:1])
    assert stats['energy_mean'] == pytest.approx(float(raw[0, 12]))
    assert torch.isfinite(normalize(extract(torch.zeros(6000)), stats)).all()


def test_delayed_guide_alignment_at_prompt_boundary_and_structural_slots():
    guide = torch.arange(32)[None, :, None].expand(1, 32, 14).float()+1
    features = aligned(guide, 149, 3, 2).reshape(1, 3, 2, 14)
    # At input row 150 book 0 predicts frame 150, book 1 still predicts prompt frame149.
    assert features[0, 1, 0, 0] == 9
    assert features[0, 1, 1, 0] == 8
    start = aligned(guide, 0, 1, 2).reshape(1, 1, 2, 14)
    assert (start[:, :, 1] == 0).all()
    end = aligned(guide, 600, 1, 2).reshape(1, 1, 2, 14)
    assert (end[:, :, 0] == 0).all()
    assert (end[:, :, 1] == 32).all()


def test_controls_preserve_prompt_and_joint_tail_values():
    guide = torch.randn(2, 32, 14)
    shuffled = control(guide, 'shuffled', 42)
    assert torch.equal(shuffled[:, :8], guide[:, :8])
    assert not torch.equal(shuffled[:, 8:], guide[:, 8:])
    # Every joint pitch/energy observation stays intact.
    for i in range(8, 32):
        assert any(torch.equal(shuffled[:, i], guide[:, j]) for j in range(8, 32))
    none = control(guide, 'none')
    assert torch.equal(none[:, :8], guide[:, :8])
    assert (none[:, 8:] == 0).all()
    assert torch.equal(guide, control(guide, 'correct'))
    modes = set()
    for step in range(50):
        x = drop_training_guide(torch.ones(4, 32, 14), seed=42, microstep=step)
        assert torch.equal(x, drop_training_guide(torch.ones(4, 32, 14), seed=42, microstep=step))
        for item in x:
            modes.add((bool(item[:8].any()), bool(item[8:].any())))
    assert modes == {(True, True), (True, False), (False, False)}


def test_guided_cache_causality_greedy_and_prompt(tiny_config):
    torch.manual_seed(8)
    model = GuidedAR(tiny_config).eval()
    guide = torch.randn(2, 3, 14)
    codes = torch.randint(0, 1024, (2, 12, tiny_config.n_codebooks))
    seq, _ = delayed_pattern(codes)
    with torch.no_grad():
        full = model(seq[:, :-1], guide=guide)
        parts, cache = [], None
        for start, end in ((0, 3), (3, 7), (7, seq.size(1)-1)):
            part, cache = model(seq[:, start:end], cache, use_cache=True, guide=guide)
            parts.append(part)
        torch.testing.assert_close(full, torch.cat(parts, 1), atol=1e-5, rtol=1e-4)
        changed = seq.clone()
        changed[:, 8:] = 1
        torch.testing.assert_close(full[:, :8], model(changed[:, :-1], guide=guide)[:, :8])
        different_guide = guide.clone()
        different_guide[:, 1:] += 10
        torch.testing.assert_close(full, model(seq[:, :-1], guide=different_guide))  # frames < first 250ms
        null = torch.zeros_like(guide)
        assert torch.equal(model(seq[:, :-1]), model(seq[:, :-1], guide=null))
    for condition in ('correct', 'shuffled', 'none'):
        bound = BoundGuide(model, control(guide, condition, prompt_bins=1))
        prompt = codes[:, :5]
        a = sample_codes(bound, 12, prompt=prompt, temperature=0, use_cache=True)
        b = sample_codes(bound, 12, prompt=prompt, temperature=0, use_cache=False)
        assert torch.equal(a, b)
        assert torch.equal(a[:, :5], prompt)
        assert int(a.max()) < 1024


def make_bank(tmp_path):
    cache = tmp_path/'cache'
    cache.mkdir()
    codes = np.random.default_rng(3).integers(0, 1024, (20*600, 8), dtype=np.int16)
    codes.tofile(cache/'cache.bin')
    weights = tmp_path/'weights'
    weights.write_bytes(b'fixture')
    atomic_json(cache/'cache.index.json', {'n_q': 8, 'dtype': 'int16', 'frames': 20*600,
        'songs': [{'stem': f'song{i}', 'offset': i*600, 'T': 600} for i in range(20)],
        'codec': {**codec_geometry(8), 'weights_sha256': file_hash(weights), 'encoding_provenance': 'fixture'}})
    source_path = tmp_path/'source.json'
    prepare_manifest(cache, source_path, codec_weights=weights)
    view = tmp_path/'view.json'
    project(source_path, view)
    source, store = CodeStore(source_path), CodeStore(view)
    rows = [{'split': split, 'group': group, 'start': 0} for split in ('train', 'val')
            for group in source.manifest['splits'][split]]
    plan = {'source_fingerprint': source.fingerprint, 'codec': source.manifest['codec'], 'recipe': RECIPE, 'rows': rows}
    plan['fingerprint'] = fingerprint(plan)
    directory = tmp_path/'bank'
    (directory/'items').mkdir(parents=True)
    hashes = {}
    for row in rows:
        path = directory/'items'/f'{fingerprint(row)}.pt'
        raw = torch.zeros(32, 13)
        raw[:, :12] = 1/12
        raw[:, 12] = torch.linspace(-25, -10, 32)
        torch.save({'descriptor': row, 'plan': plan['fingerprint'], 'raw': raw}, path)
        hashes[fingerprint(row)] = file_hash(path)
    meta = {'plan': plan, 'stats': {'energy_mean': -17.5, 'energy_std': 5.}, 'item_hashes': hashes}
    meta['fingerprint'] = fingerprint(meta)
    atomic_json(directory/'bank.json', meta)
    return store, directory


def test_guided_real_trainer_exact_resume_safe_load_and_bank_integrity(tmp_path):
    store, directory = make_bank(tmp_path)
    cfg = TrainConfig(model=ModelConfig(n_codebooks=2, d_model=16, n_layers=1, n_heads=2,
        n_kv_heads=1, ff_hidden=32, max_seq_len=608, dropout=.1),
        manifest=str(store.path), out_dir=str(tmp_path/'continuous'), seconds=8, prompt_seconds=2,
        batch_size=1, grad_accum=2, max_steps=2, warmup_steps=0, eval_every=2, save_every=1,
        eval_windows=1, bf16=False, sample_every=0)
    train(cfg, directory, stop_after=2)
    split = replace(cfg, out_dir=str(tmp_path/'split'))
    train(split, directory, stop_after=1)
    train(split, directory, resume=Path(split.out_dir)/'last.pt', stop_after=1)
    bank = Bank(directory, store)
    _, a = load(Path(cfg.out_dir)/'last.pt', bank=bank, store=store)
    _, b = load(Path(split.out_dir)/'last.pt', bank=bank, store=store)
    assert a['microstep'] == b['microstep'] == 4
    assert a['valid_tokens'] == b['valid_tokens']
    for key in a['model']:
        assert torch.equal(a['model'][key], b['model'][key]), key
    subprocess.run([sys.executable, '-c',
        'from src.ar_guided.train import load; import sys; m,p=load(sys.argv[1]); assert p["step"]==2',
        str(Path(cfg.out_dir)/'last.pt')], check=True)
    from src.ar.checkpoint import load_model
    with pytest.raises(ValueError):
        load_model(Path(cfg.out_dir)/'last.pt')
    item = next((directory/'items').glob('*.pt'))
    item.write_bytes(b'corrupt')
    with pytest.raises(ValueError, match='hash'):
        Bank(directory, store)


def test_blind_design_has_all_paired_conditions_without_revealing_labels():
    order = blind_order(7, (42, 137), 123)
    assert order == blind_order(7, (42, 137), 123)
    assert len(order) == 56
    for clip in range(7):
        for seed in (42, 137):
            assert {r['condition'] for r in order if r['clip'] == clip and r['seed'] == seed} == {'correct', 'shuffled', 'none', 'baseline'}


def test_blind_files_reel_key_and_exact_scoring_boundary(tmp_path):
    import soundfile as sf
    generated = {}
    for seed in (42, 137):
        for i, condition in enumerate(('correct', 'shuffled', 'none', 'baseline')):
            # Distinguishable prompt/tail values make a wrong scoring cut observable.
            generated[0, seed, condition] = torch.cat((torch.full((48000,), .01), torch.full((144000,), .1*(i+1))))
    entries = write_blind(tmp_path, generated, 1, 12)
    assert len(entries) == 8
    for entry in entries:
        tail, sr = sf.read(tmp_path/'blind'/f'{entry["id"]}_tail.wav', dtype='float32')
        full, _ = sf.read(tmp_path/'blind'/f'{entry["id"]}_full.wav', dtype='float32')
        assert sr == 24000 and len(tail) == 144000 and len(full) == 192000
        np.testing.assert_array_equal(tail, full[48000:])
    reel, _ = sf.read(tmp_path/'blind'/'reel.wav')
    assert len(reel) == 8*(144000+12000)
    assert len(json.loads((tmp_path/'answer_key.json').read_text())['entries']) == 8
    assert all(condition not in (tmp_path/'blind'/'scores.csv').read_text() for condition in ('correct', 'shuffled', 'none', 'baseline'))

def test_expanded_plan_preserves_validation_and_source_sequence(tmp_path):
    from src.ar_guided.prepare import expanded_plan, coverage
    store, directory = make_bank(tmp_path)
    old = json.loads((directory/'bank.json').read_text())
    # The planning interface uses the original DAC8 source fingerprint.
    source = CodeStore(tmp_path/'source.json')
    for group in source.groups:
        source.groups[group]['frames'] = 6000
    plan = expanded_plan(source, old)
    assert plan == expanded_plan(source, old)
    assert [r for r in plan['rows'] if r['split'] == 'val'] == [r for r in old['plan']['rows'] if r['split'] == 'val']
    assert all(r in plan['rows'] for r in old['plan']['rows'])
    assert coverage(plan)['distinct_hours'] <= coverage(plan)['nominal_hours']
    bank = Bank(directory, store)
    expanded = Bank(directory, store)
    expanded.crops_by_group = {g: [dict(r, start=i) for i in range(1+slot%8)]
                              for slot,(g, rows) in enumerate(bank.crops_by_group.items()) for r in rows}
    for microstep in range(20):
        a = bank.descriptors(42, microstep, 4)
        b = expanded.descriptors(42, microstep, 4)
        assert [r['group'] for r in a] == [r['group'] for r in b]
        assert b == expanded.descriptors(42, microstep, 4)
    for group in source.groups:
        source.groups[group]['frames'] = 600
    short = expanded_plan(source, old)
    assert short['rows'] == old['plan']['rows']

def test_expanded_preparation_atomic_resume_and_fixed_statistics(tmp_path, monkeypatch):
    from src.ar_guided import prepare as prep
    store, directory = make_bank(tmp_path)
    class FakeCodec:
        def __init__(self, *args, **kwargs): pass
        def decode(self, codes, samples): return torch.zeros(samples)
    monkeypatch.setattr(prep, 'Codec', FakeCodec)
    output = tmp_path/'expanded'
    source = tmp_path/'source.json'
    measured = prep.prepare(source, None, output, frozen_bank=directory, measure_items=2)
    assert measured['measured_items'] == 2
    assert not (output/'bank.json').exists()
    # Simulate interruption after tensor replace but before commit checksum.
    next((output/'items').glob('*.sha256')).unlink()
    prep.prepare(source, None, output, frozen_bank=directory)
    bank = Bank(output, store)
    assert bank.metadata['stats'] == json.loads((directory/'bank.json').read_text())['stats']
    assert bank.val_rows == Bank(directory, store).val_rows
    next((output/'items').glob('*.pt')).write_bytes(b'corrupt')
    with pytest.raises(ValueError, match='hash'):
        prep.prepare(source, None, output, frozen_bank=directory)

def test_preparation_batch_decoder_matches_single_and_exact_length():
    from types import SimpleNamespace
    from src.ar.audio import Codec
    from src.ar_guided.prepare import decode_batch
    class Quantizer:
        def from_codes(self, codes):
            return codes.float().sum(1, keepdim=True), None, None
    class Decoder:
        quantizer = Quantizer()
        decoder_rates = [2, 4, 5, 8]
        def decode(self, z): return z.repeat_interleave(320, dim=-1)[..., :-8]
    codec = Codec.__new__(Codec)
    codec.model, codec.device, codec.n_codebooks = Decoder(), 'cpu', 8
    codes = torch.randint(0, 1024, (3, 10, 8))
    actual = decode_batch(codec, codes, samples=3200)
    assert actual.shape == (3, 3200)
    for i in range(3):
        assert torch.equal(actual[i], codec.decode(codes[i:i+1], samples=3200))
    with pytest.raises(ValueError, match='Out-of-range'):
        decode_batch(codec, torch.full_like(codes, 1024), samples=3200)
