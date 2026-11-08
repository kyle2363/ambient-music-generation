"""Explicit paired blind exports. No training and no test-set access."""
import argparse
import json
from pathlib import Path
import random

import torch

from src.ar.audio import Codec, write_wav
from src.ar.checkpoint import load_model
from src.ar.data import CodeStore, atomic_json, file_hash, fingerprint
from src.ar.sampling import sample_codes
from .guide import control, extract
from .model import BoundGuide
from .train import Bank, load

SAMPLING = {'temperature': 1.15, 'top_k': 250, 'top_p': 1.0}


def diagnostics(audio, target):
    raw = extract(audio)[8:]
    target = target[8:]
    similarity = torch.nn.functional.cosine_similarity(raw[:, :12], target[:, :12], dim=-1)
    return {'rms_mae_db': float((raw[:, 12]-target[:, 12]).abs().mean()),
            'pitch_cosine': float(similarity.mean())}


def blind_order(clips, seeds, blind_seed):
    rng = random.Random(blind_seed)
    result = []
    for clip in range(clips):
        for seed in seeds:
            conditions = ['correct', 'shuffled', 'none', 'baseline']
            rng.shuffle(conditions)
            result.extend({'clip': clip, 'seed': seed, 'condition': c} for c in conditions)
    return result


def write_blind(out, generated, clips, blind_seed):
    out = Path(out)
    entries, reel, cursor = [], [], 0.0
    score_rows = ['id,clip,seed,pulse_0_2,pitch_movement_0_2,swell_0_2,boundary_carries_0_2,overall_musical_0_4,notes']
    for i, item in enumerate(blind_order(clips, (42, 137), blind_seed)):
        clip, seed, condition = item['clip'], item['seed'], item['condition']
        audio = generated[clip, seed, condition]
        if audio.shape != (192000,) or not torch.isfinite(audio).all():
            raise ValueError('Blind export requires finite eight-second mono audio')
        label = f'{i+1:03d}'
        write_wav(out/'blind'/f'{label}_full.wav', audio)
        write_wav(out/'blind'/f'{label}_tail.wav', audio[48000:])
        reel.extend([audio[48000:], torch.zeros(12000)])
        entries.append({'id': label, **item, 'reel_start_seconds': cursor})
        score_rows.append(f'{label},{clip},{seed},,,,,,')
        cursor += 6.5
    write_wav(out/'blind'/'reel.wav', torch.cat(reel))
    (out/'blind'/'scores.csv').write_text('\n'.join(score_rows)+'\n')
    cues = ['id,clip,seed,reel_start_seconds']
    index = ['# Blind continuation panel', '',
             'Score the six generated seconds first. Use the full files to hear the two-second prompt boundary. '
             'Each consecutive group of four uses the same clip and seed. Conditions are in the separate answer key.', '',
             '[Complete tail reel](reel.wav) · [Scores](scores.csv) · [Instructions](instructions.txt)', '',
             '| ID | Clip | Seed | Reel start (seconds) | Six-second tail | Prompt plus continuation |',
             '| --- | --- | --- | --- | --- | --- |']
    for entry in entries:
        label = entry['id']
        cues.append(f'{label},{entry["clip"]},{entry["seed"]},{entry["reel_start_seconds"]:.1f}')
        index.append(f'| {label} | {entry["clip"]} | {entry["seed"]} | {entry["reel_start_seconds"]:.1f} | '
                     f'[Listen]({label}_tail.wav) | [Listen]({label}_full.wav) |')
    (out/'blind'/'cues.csv').write_text('\n'.join(cues)+'\n')
    (out/'blind'/'index.md').write_text('\n'.join(index)+'\n', encoding='utf-8')
    atomic_json(out/'answer_key.json', {'entries': entries, 'blind_seed': blind_seed})
    return entries


@torch.inference_mode()
def export(checkpoint, bank_dir, out_dir, *, device='cpu', baseline='runs/ar_pilot_prefix2/last.pt', blind_seed=827193):
    torch.set_num_threads(2)
    out = Path(out_dir)
    if out.exists():
        raise ValueError('Choose a fresh output directory to preserve blinding')
    # Read config safely, then validate both data and bank before loading model.
    saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
    store = CodeStore(saved['train_config']['manifest'])
    bank = Bank(bank_dir, store)
    model, saved = load(checkpoint, device=device, bank=bank, store=store)
    frozen = json.loads((Path(bank_dir)/'listening.json').read_text())
    if frozen['plan'] != bank.metadata['plan'].get('frozen_plan', bank.metadata['plan']['fingerprint']) or fingerprint({k: v for k, v in frozen.items() if k != 'fingerprint'}) != frozen['fingerprint']:
        raise ValueError('Frozen panel differs')
    baseline_model, old = load_model(baseline, device=device, dataset_fingerprint=store.fingerprint)
    if old['codec'] != saved['codec'] or baseline_model.config.n_codebooks != 2 or old['step'] != 5000:
        raise ValueError('Expected the preserved two-book pilot at 5000')
    rows = frozen['rows']
    if any(r['split'] != 'val' or r['group'] not in store.manifest['splits']['val'] or fingerprint(r) not in bank.guides for r in rows):
        raise ValueError('Listening panel must be prepared validation crops')
    codec = Codec(saved['codec'], device=device)
    source_store = CodeStore('data/dac8_corpus_expanded/manifest.json')
    if source_store.fingerprint != bank.metadata['plan']['source_fingerprint']:
        raise ValueError('Guide source changed')
    source_codec = Codec(source_store.manifest['codec'], device=device)
    generated, measures = {}, []
    for clip, row in enumerate(rows):
        ref, lengths = store.batch([row], 600)
        if int(lengths[0]) != 600:
            raise ValueError('Truncated listening reference')
        ref = ref.to(device)
        guide = bank.batch([row], device)
        reference = codec.decode(ref)
        source_codes, _ = source_store.batch([row], 600)
        source_audio = source_codec.decode(source_codes.to(device))
        raw_target = extract(source_audio)
        write_wav(out/'references'/f'clip_{clip}_prefix2.wav', reference)
        write_wav(out/'references'/f'clip_{clip}_dac8.wav', source_audio)
        for seed in (42, 137):
            for condition in ('correct', 'shuffled', 'none', 'baseline'):
                predictor = baseline_model if condition == 'baseline' else BoundGuide(model, control(guide, condition, seed=seed))
                codes = sample_codes(predictor, 600, prompt=ref[:, :150], seed=seed, **SAMPLING)
                if not torch.equal(codes[:, :150], ref[:, :150]):
                    raise ValueError('Prompt coordinate changed')
                audio = codec.decode(codes, samples=192000)
                generated[clip, seed, condition] = audio
                metrics = diagnostics(audio, raw_target)
                # Two-book reconstruction is the feature fidelity ceiling for this target.
                row_metrics = {'clip': clip, 'seed': seed, 'condition': condition,
                               'against_correct_reference': metrics}
                if condition in ('correct', 'shuffled'):
                    raw_with_presence = torch.cat((raw_target, torch.ones(32, 1)), -1)[None]
                    supplied = control(raw_with_presence, condition, seed=seed)[0, :, :13]
                    row_metrics['against_supplied_guide'] = diagnostics(audio, supplied)
                measures.append(row_metrics)
        measures.append({'clip': clip, 'condition': 'real_prefix2',
                         'against_correct_reference': diagnostics(reference, raw_target)})
    entries = write_blind(out, generated, len(rows), blind_seed)
    (out/'blind'/'instructions.txt').write_text(
        'Score only the six-second tails at a fixed playback volume. Full files include the same real two-second prompt.\n'
        'Pulse, pitch movement, swell, boundary: 0 absent, 1 uncertain, 2 clear. Overall musical continuation: 0-4.\n'
        'Compare each clip/seed quartet before opening the separate answer key. No loudness normalization was applied.\n'
        'Win rule: correct exceeds BOTH shuffled and none by at least 1 overall point (mean over seeds) on at least 4 of 7 clips,\n'
        'including at least 2 of the 4 additional validation clips, with a recognizable boundary-carrying event.\n'
        'A feature-match improvement alone does not pass. Baseline is context, not the causal control.\n')
    atomic_json(out/'diagnostics.json', {'sampling': SAMPLING, 'seeds': [42, 137],
        'checkpoint_sha256': file_hash(checkpoint), 'baseline_sha256': file_hash(baseline),
        'bank': bank.metadata['fingerprint'], 'panel': frozen['fingerprint'], 'descriptors': rows,
        'metrics': measures, 'scored_seconds': 6, 'test_accessed': False,
        'listening_decision': 'pending', 'feature_metrics_are_not_musical_quality': True})
    return {'out': str(out), 'blind_entries': len(entries), 'listening_decision': 'pending'}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--bank', default='data/ar_guide_bank')
    p.add_argument('--out-dir', required=True)
    p.add_argument('--baseline', default='runs/ar_pilot_prefix2/last.pt')
    p.add_argument('--device', default='cpu')
    p.add_argument('--blind-seed', type=int, default=827193)
    a = p.parse_args()
    print(export(a.checkpoint, a.bank, a.out_dir, device=a.device, baseline=a.baseline, blind_seed=a.blind_seed))


if __name__ == '__main__':
    main()
