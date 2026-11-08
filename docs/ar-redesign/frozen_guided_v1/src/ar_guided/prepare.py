"""Explicit foreground crop-bank preparation, or bounded CPU reference audit."""
import argparse
import json
from pathlib import Path
import random
import shutil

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
def prepare(manifest, panel_path, out_dir, *, device='cpu', preview=False):
    torch.set_num_threads(2)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    store = CodeStore(manifest)
    if store.n_codebooks != 8:
        raise ValueError('Guide source must be the original DAC8 corpus')
    plan = make_plan(store, json.loads(Path(panel_path).read_text()))
    plan['fingerprint'] = fingerprint(plan)
    plan_path = out/'plan.json'
    if plan_path.exists() and json.loads(plan_path.read_text()) != plan:
        raise ValueError('Existing plan differs')
    atomic_json(plan_path, plan)
    selected = ([{'split': 'val', **d} for d in plan['familiar']] + plan['candidates']) if preview else plan['rows']
    codec = Codec(store.manifest['codec'], device=device)
    for i, row in enumerate(selected):
        key = fingerprint(row)
        path = out/'items'/f'{key}.pt'
        if path.exists():
            saved = torch.load(path, weights_only=True)
            if saved['plan'] != plan['fingerprint'] or saved['descriptor'] != row or saved['raw'].shape != (32, 13) or not torch.isfinite(saved['raw']).all():
                raise ValueError('Guide item provenance differs')
            if preview and not (out/'audit'/f'{key}_reference.wav').exists():
                codes, _ = store.batch([row], 600)
                write_wav(out/'audit'/f'{key}_reference.wav', codec.decode(codes.to(device), samples=192000))
                write_wav(out/'audit'/f'{key}_guide.wav', sonify(saved['raw']))
        else:
            codes, lengths = store.batch([row], 600)
            if int(lengths[0]) != 600:
                raise ValueError('Guide bank needs full eight-second crops')
            audio = codec.decode(codes.to(device), samples=192000)
            raw = extract(audio)
            saved = {'plan': plan['fingerprint'], 'descriptor': row, 'raw': raw}
            path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(saved, path.with_suffix('.tmp'))
            path.with_suffix('.tmp').replace(path)
            if preview:
                write_wav(out/'audit'/f'{key}_reference.wav', audio)
                write_wav(out/'audit'/f'{key}_guide.wav', sonify(raw))
        if (i+1) % 25 == 0:
            print(f'Prepared {i+1}/{len(selected)} crops', flush=True)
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
    raw_train = torch.stack([torch.load(out/'items'/f'{fingerprint(r)}.pt', weights_only=True)['raw']
                             for r in plan['rows'] if r['split'] == 'train'])
    bank = {'plan': plan, 'stats': fit(raw_train), 'item_hashes': {
        fingerprint(r): file_hash(out/'items'/f'{fingerprint(r)}.pt') for r in plan['rows']}}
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
    a = p.parse_args()
    result = prepare(a.manifest, a.panel, a.out_dir, device=a.device, preview=a.preview)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
