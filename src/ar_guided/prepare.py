"""Explicit foreground crop-bank preparation, or bounded CPU reference audit."""
import argparse
import json
from pathlib import Path
import random
import shutil
import time
import os
import math

import torch

from src.ar.audio import Codec, write_wav
from src.ar.data import CodeStore, atomic_json, file_hash, fingerprint
from .guide import RECIPE, extract, fit


def make_plan(store, panel):
    if store.fingerprint != panel['datasets']['8']['fingerprint']:
        raise ValueError('Frozen familiar panel source changed')
    rows = []
    for split in ('train', 'val'):
        for group in sorted(store.manifest['splits'][split]):
            length = store.groups[group]['frames']
            if length < 600:
                continue
            rows.append({'split': split, 'group': group, 'start': (length-600)//2})
    familiar = [dict(c['8']) for c in panel['clips']]
    for d in familiar:
        if d['group'] not in store.manifest['splits']['val']:
            raise ValueError('Familiar panel must be held out')
        if not any(r['group'] == d['group'] and r['start'] == d['start'] for r in rows):
            rows.append({'split': 'val', **d})
    excluded = {d['group'] for d in familiar}
    candidates = [r for r in rows if r['split'] == 'val' and r['group'] not in excluded]
    candidates = random.Random(20261105).sample(candidates, min(12, len(candidates)))
    return {'format': 'slow_guide_plan_v1', 'source_fingerprint': store.fingerprint,
            'codec': store.manifest['codec'], 'recipe': RECIPE, 'frames': 600,
            'rows': rows, 'familiar': familiar, 'candidates': candidates,
            'test_accessed': False}


def expanded_plan(store, bank, crops=8, seed=20261106):
    """Retain all frozen descriptors; only add training positions."""
    if not 1 <= crops <= 8:
        raise ValueError('Expected one to eight crops')
    old = bank['plan']
    if old['source_fingerprint'] != store.fingerprint or old['recipe'] != RECIPE:
        raise ValueError('Frozen bank source or recipe differs')
    rows = []
    for row in old['rows']:
        rows.append(dict(row))
        if row['split'] != 'train':
            continue
        maximum = store.groups[row['group']]['frames'] - 600
        if maximum < 0:
            raise ValueError('Frozen crop exceeds source')
        # One seeded position in each dispersed stratum, plus the frozen center.
        rng = random.Random(f'crop-plan:{seed}:{row["group"]}')
        candidates = [round((i+rng.random())*maximum/max(1, crops-1))
                      for i in range(crops-1)]
        starts = {row['start']}
        for start in candidates:
            if start not in starts:
                rows.append({**row, 'start': start})
                starts.add(start)
    plan = {**old, 'format': 'slow_guide_plan_v2', 'rows': rows,
            'preparation_seed': seed, 'max_crops': crops,
            'frozen_bank': bank['fingerprint'], 'frozen_plan': old['fingerprint']}
    plan.pop('fingerprint', None)
    return plan


def coverage(plan):
    groups = {}
    for row in plan['rows']:
        if row['split'] == 'train':
            groups.setdefault(row['group'], []).append((row['start'], row['start']+600))
    total = 0
    for intervals in groups.values():
        end = -1
        for start, stop in sorted(intervals):
            total += max(0, stop-max(start, end))
            end = max(end, stop)
    count = sum(map(len, groups.values()))
    return {'training_sources': len(groups), 'training_crops': count,
            'nominal_hours': count*8/3600, 'distinct_hours': total/75/3600}


@torch.inference_mode()
def decode_batch(codec, codes, samples=192000):
    """Same continuous boundary extension as Codec.decode, batched on GPU."""
    if codes.ndim != 3 or codes.shape[-1] != codec.n_codebooks or codes.dtype != torch.long:
        raise ValueError('Invalid batched DAC codes')
    if bool(((codes < 0) | (codes >= 1024)).any()):
        raise ValueError('Out-of-range DAC code')
    if not 0 < samples <= codes.size(1)*320:
        raise ValueError('Invalid decode length')
    z, _, _ = codec.model.quantizer.from_codes(codes.transpose(1, 2).to(codec.device))
    length = codes.size(1)
    for stride in codec.model.decoder_rates:
        length = length*stride-(stride % 2)
    if length < samples:
        z = torch.nn.functional.pad(z, (0, math.ceil((samples-length)/320)), mode='replicate')
    audio = codec.model.decode(z)[:, 0].float().cpu()
    if audio.size(1) < samples or not torch.isfinite(audio).all():
        raise ValueError('Invalid DAC output')
    return audio[:, :samples]


def change_score(raw):
    tail = raw[8:]
    energy_range = float(tail[:, 12].max()-tail[:, 12].min())
    pitch_motion = float((tail[1:, :12]-tail[:-1, :12]).abs().sum(-1).mean())
    boundary_energy = float(raw[8:12, 12].mean()-raw[4:8, 12].mean())
    return {'energy_range_db': energy_range, 'pitch_motion_l1': pitch_motion,
            'boundary_energy_change_db': boundary_energy,
            'selection_score': energy_range/6 + pitch_motion}


def sonify(raw):
    """Auditable pitch-class/envelope sketch, not an audio reconstruction."""
    time = torch.arange(6000)/24000
    frequency = 261.625565 * 2**(torch.arange(12)/12)
    tones = torch.sin(2*torch.pi*frequency[:, None]*time)
    pieces = []
    fade = torch.ones(6000)
    fade[:240] = torch.linspace(0, 1, 240)
    fade[-240:] = torch.linspace(1, 0, 240)
    for row in raw:
        chord = (row[:12, None]*tones).sum(0)*fade
        chord *= (10**(row[12]/20))/chord.square().mean().sqrt().clamp_min(1e-8)
        pieces.append(chord)
    return torch.cat(pieces)


@torch.inference_mode()
def prepare(manifest, panel_path, out_dir, *, device='cpu', preview=False, frozen_bank=None, crops=8, seed=20261106, measure_items=None, batch_size=1, cpu_threads=None):
    if batch_size < 1 or (cpu_threads is not None and cpu_threads < 1):
        raise ValueError('Invalid preparation resources')
    torch.set_num_threads(cpu_threads or min(4, os.cpu_count() or 1))
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    store = CodeStore(manifest)
    if store.n_codebooks != 8:
        raise ValueError('Guide source must be the original DAC8 corpus')
    frozen = None
    if frozen_bank:
        # Validate metadata and all item hashes against the original source view.
        frozen = json.loads((Path(frozen_bank)/'bank.json').read_text())
        if fingerprint({k: v for k, v in frozen.items() if k != 'fingerprint'}) != frozen['fingerprint']:
            raise ValueError('Frozen bank fingerprint differs')
        for row in frozen['plan']['rows']:
            item_path = Path(frozen_bank)/'items'/f'{fingerprint(row)}.pt'
            if file_hash(item_path) != frozen['item_hashes'][fingerprint(row)]:
                raise ValueError('Frozen item hash differs')
        if out.resolve() == Path(frozen_bank).resolve():
            raise ValueError('Expanded preparation requires a fresh directory')
    plan = expanded_plan(store, frozen, crops, seed) if frozen else make_plan(store, json.loads(Path(panel_path).read_text()))
    if frozen:
        plan['preparation_implementation'] = {name: file_hash(path) for name, path in {
            'prepare': Path(__file__), 'guide': Path(__file__).with_name('guide.py'),
            'audio': Path(__file__).parents[1]/'ar'/'audio.py'}.items()}
    plan['fingerprint'] = fingerprint(plan)
    plan_path = out/'plan.json'
    if plan_path.exists() and json.loads(plan_path.read_text()) != plan:
        raise ValueError('Existing plan differs')
    atomic_json(plan_path, plan)
    selected = ([{'split': 'val', **d} for d in plan['familiar']] + plan['candidates']) if preview else plan['rows']
    if frozen:
        listening = Path(frozen_bank)/'listening.json'
        if listening.exists():
            shutil.copyfile(listening, out/'listening.json')
    if measure_items is not None:
        if measure_items < 1:
            raise ValueError('Measurement needs positive item count')
        selected = selected[:measure_items]
    started = time.monotonic()
    codec = Codec(store.manifest['codec'], device=device)
    if str(device).startswith('cuda') and selected:
        # Include lazy CUDA/kernel initialization in startup, not per-crop rate.
        warm_codes, _ = store.batch([selected[0]], 600)
        decode_batch(codec, warm_codes, 192000)
    loaded = time.monotonic()
    extraction_seconds = 0.0
    extracted = 0
    pending_audio = {}
    reusable = frozen['item_hashes'] if frozen else {}
    for i, row in enumerate(selected):
        key = fingerprint(row)
        path = out/'items'/f'{key}.pt'
        checksum = path.with_suffix('.sha256')
        if frozen and path.exists() and not checksum.exists():
            path.unlink()  # Uncommitted extraction; retry from the immutable cache.
        if path.exists():
            if frozen and checksum.read_text() != file_hash(path):
                raise ValueError('Prepared item hash differs or commit incomplete')
            saved = torch.load(path, weights_only=True)
            if saved['plan'] != plan['fingerprint'] or saved['descriptor'] != row or saved['raw'].shape != (32, 13) or not torch.isfinite(saved['raw']).all():
                raise ValueError('Guide item provenance differs')
            if preview and not (out/'audit'/f'{key}_reference.wav').exists():
                codes, _ = store.batch([row], 600)
                write_wav(out/'audit'/f'{key}_reference.wav', codec.decode(codes.to(device), samples=192000))
                write_wav(out/'audit'/f'{key}_guide.wav', sonify(saved['raw']))
        else:
            if key in reusable:
                original = torch.load(Path(frozen_bank)/'items'/f'{key}.pt', weights_only=True)
                if original['descriptor'] != row or original['plan'] != frozen['plan']['fingerprint'] or original['raw'].shape != (32, 13) or not torch.isfinite(original['raw']).all():
                    raise ValueError('Malformed frozen guide item')
                raw = original['raw']
            else:
                raw = None
            if raw is None and key not in pending_audio:
                pending = [r for r in selected[i:i+batch_size] if fingerprint(r) not in reusable and not (out/'items'/f'{fingerprint(r)}.pt').exists()]
                codes, lengths = store.batch(pending, 600)
                if not bool((lengths == 600).all()):
                    raise ValueError('Guide bank needs full eight-second crops')
                begin = time.monotonic()
                audio_batch = decode_batch(codec, codes, 192000) if batch_size > 1 else codec.decode(codes.to(device), samples=192000)[None]
                pending_audio.update({fingerprint(r): audio_batch[j] for j, r in enumerate(pending)})
                extraction_seconds += time.monotonic()-begin
            if raw is None:
                audio = pending_audio.pop(key)
                begin = time.monotonic()
                raw = extract(audio)
                extraction_seconds += time.monotonic()-begin
                extracted += 1
            saved = {'plan': plan['fingerprint'], 'descriptor': row, 'raw': raw}
            path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(saved, path.with_suffix('.tmp'))
            path.with_suffix('.tmp').replace(path)
            if frozen:
                checksum.with_suffix('.sha256.tmp').write_text(file_hash(path))
                checksum.with_suffix('.sha256.tmp').replace(checksum)
            if preview:
                write_wav(out/'audit'/f'{key}_reference.wav', audio)
                write_wav(out/'audit'/f'{key}_guide.wav', sonify(raw))
        if (i+1) % 25 == 0:
            print(f'Prepared {i+1}/{len(selected)} crops', flush=True)
    if measure_items is not None:
        seconds = time.monotonic()-started
        report = {'measured_items': len(selected), 'seconds': seconds,
                  'codec_load_seconds': loaded-started, 'extracted_items': extracted,
                  'steady_seconds_per_crop': extraction_seconds/max(1, extracted),
                  'batch_size': batch_size, 'cpu_threads': torch.get_num_threads(), 'device': device,
                  'reusable_items': len(reusable),
                  'estimated_full_seconds': (loaded-started)+extraction_seconds/max(1, extracted)*(len(plan['rows'])-len(reusable)),
                  **coverage(plan)}
        atomic_json(out/'throughput.json', report)
        return report
    if preview:
        candidates = []
        for row in plan['candidates']:
            raw = torch.load(out/'items'/f'{fingerprint(row)}.pt', weights_only=True)['raw']
            candidates.append({'descriptor': row, **change_score(raw)})
        chosen = sorted(candidates, key=lambda r: (-r['selection_score'], fingerprint(r['descriptor'])))[:4]
        listening = [{'split': 'val', **d} for d in plan['familiar']] + [r['descriptor'] for r in chosen]
        frozen = {'plan': plan['fingerprint'], 'rows': listening, 'candidate_diagnostics': candidates,
                  'selection': 'three familiar plus four highest raw-reference movement scores among 12 seeded validation candidates; before generation',
                  'audible_verification': 'reference and guide sketches exported; human listening pending'}
        frozen['fingerprint'] = fingerprint(frozen)
        if (out/'listening.json').exists() and json.loads((out/'listening.json').read_text()) != frozen:
            raise ValueError('Frozen listening selection differs')
        atomic_json(out/'listening.json', frozen)
        audit = []
        for i, row in enumerate(listening):
            key = fingerprint(row)
            for kind in ('reference', 'guide'):
                shutil.copyfile(out/'audit'/f'{key}_{kind}.wav', out/'audit'/f'clip_{i}_{kind}.wav')
            raw = torch.load(out/'items'/f'{key}.pt', weights_only=True)['raw']
            audit.append({'clip': i, 'descriptor': row, 'familiar': i < 3,
                          **change_score(raw), 'observations': raw.tolist()})
        atomic_json(out/'audit'/'report.json', {'recipe': RECIPE, 'clips': audit,
                    'interpretation': 'Measured feature movement. Audibility and sketch usefulness need human listening; these are not generated continuations.'})
        return frozen
    raw_train = None if frozen else torch.stack([torch.load(out/'items'/f'{fingerprint(r)}.pt', weights_only=True)['raw']
                             for r in plan['rows'] if r['split'] == 'train'])
    bank = {'plan': plan, 'stats': frozen['stats'] if frozen else fit(raw_train), 'item_hashes': {
        fingerprint(r): file_hash(out/'items'/f'{fingerprint(r)}.pt') for r in plan['rows']}}
    if frozen:
        bank['statistics_provenance'] = {'bank': frozen['fingerprint'], 'stats': frozen['stats'],
                                         'training_source_fingerprint': frozen['plan']['source_fingerprint']}
        bank['coverage'] = coverage(plan)
    bank['fingerprint'] = fingerprint(bank)
    atomic_json(out/'bank.json', bank)
    return {'bank': bank['fingerprint'], 'crops': len(plan['rows']), 'stats': bank['stats']}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', default='data/dac8_corpus_expanded/manifest.json')
    p.add_argument('--panel', default='configs/ar_dac8_listening.json')
    p.add_argument('--out-dir', default='data/ar_guide_bank')
    p.add_argument('--device', default='cpu')
    p.add_argument('--preview', action='store_true', help='Only 15 reference excerpts, no training or fitted statistics')
    p.add_argument('--frozen-bank')
    p.add_argument('--crops', type=int, default=8)
    p.add_argument('--seed', type=int, default=20261106)
    p.add_argument('--measure-items', type=int)
    p.add_argument('--batch-size', type=int, default=1)
    p.add_argument('--cpu-threads', type=int)
    a = p.parse_args()
    result = prepare(a.manifest, a.panel, a.out_dir, device=a.device, preview=a.preview, frozen_bank=a.frozen_bank, crops=a.crops, seed=a.seed, measure_items=a.measure_items, batch_size=a.batch_size, cpu_threads=a.cpu_threads)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
