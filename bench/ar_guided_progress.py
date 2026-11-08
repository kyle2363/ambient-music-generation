"""Blind paired listening comparison of correct-guide exports at two checkpoints."""
import argparse
import json
from pathlib import Path
import random

import numpy as np
import soundfile as sf


def compare(earlier, later, out, *, blind_seed=20500511, paired_arms=False):
    earlier, later, out = map(Path, (earlier, later, out))
    if out.exists():
        raise ValueError('Choose a fresh progress-comparison directory')
    directories = {'2000': earlier, '5000': later}
    reports = {label: json.loads((directory/'diagnostics.json').read_text()) for label, directory in directories.items()}
    first = reports['2000']
    for report in reports.values():
        for name in (('panel', 'descriptors', 'seeds', 'sampling') if paired_arms else ('bank', 'panel', 'descriptors', 'seeds', 'sampling')):
            if report[name] != first[name]:
                raise ValueError(f'Progress comparison must preserve {name}')
    keys = {label: json.loads((directory/'answer_key.json').read_text())['entries'] for label, directory in directories.items()}
    rng = random.Random(blind_seed)
    first_checkpoints = ['2000']*7 + ['5000']*7
    rng.shuffle(first_checkpoints)
    entries, reel = [], []
    index = ['# Blind training-progress pairs', '',
             'Both samples in a pair use the correct guide, the same real prompt, seed and sampling settings. '
             'Only the checkpoint differs. The separate answer key identifies update counts. '
             'Compare the generated six seconds, then use the full files to hear the prompt boundary.', '',
             '| Pair | Clip | Seed | Playback order | Two-tail reel | A with prompt | B with prompt |',
             '| --- | --- | --- | --- | --- | --- | --- |']
    scores = ['pair,clip,seed,preferred_A_B_tie,A_musical_0_4,B_musical_0_4,boundary_event_A_B_both_neither,A_harshness_0_4,B_harshness_0_4,notes']
    (out/'blind').mkdir(parents=True)
    pair_number = 0
    for clip in range(7):
        for seed in (42, 137):
            pair_number += 1
            pair = f'{pair_number:02d}'
            first_checkpoint = first_checkpoints[pair_number-1]
            labels = [first_checkpoint, '5000' if first_checkpoint == '2000' else '2000']
            pieces = []
            for letter, label in zip(('A', 'B'), labels):
                matching = [row for row in keys[label] if row['clip'] == clip and row['seed'] == seed and row['condition'] == 'correct']
                if len(matching) != 1:
                    raise ValueError('Missing correct-guide sample')
                source = directories[label]/'blind'/f'{matching[0]["id"]}_full.wav'
                audio, sr = sf.read(source, dtype='float32')
                if sr != 24000 or audio.shape != (192000,) or not np.isfinite(audio).all():
                    raise ValueError('Malformed paired audio')
                sf.write(out/'blind'/f'{pair}_{letter}_full.wav', audio, sr, subtype='FLOAT')
                sf.write(out/'blind'/f'{pair}_{letter}_tail.wav', audio[48000:], sr, subtype='FLOAT')
                pieces.extend((audio[48000:], np.zeros(12000, dtype=np.float32)))
                entries.append({'pair': pair, 'letter': letter, 'clip': clip, 'seed': seed,
                                'arm': ('control' if label == '2000' else 'candidate') if paired_arms else None, 'checkpoint_updates': None if paired_arms else int(label), 'original_blind_id': matching[0]['id']})
            sf.write(out/'blind'/f'{pair}_pair.wav', np.concatenate(pieces), 24000, subtype='FLOAT')
            reel.extend(pieces)
            scores.append(f'{pair},{clip},{seed},,,,,,,')
            index.append(f'| {pair} | {clip} | {seed} | A then B | [Listen]({pair}_pair.wav) | '
                         f'[Listen]({pair}_A_full.wav) | [Listen]({pair}_B_full.wav) |')
    index += ['', 'For each pair, `NN_A_full.wav` and `NN_B_full.wav` include the same real two-second prompt. '
              'The `_tail.wav` files contain only generated seconds. '
              'Use scores.csv before opening ../answer_key.json. A closer pitch or volume match alone is not a musical win.']
    sf.write(out/'blind'/'reel.wav', np.concatenate(reel), 24000, subtype='FLOAT')
    (out/'blind'/'index.md').write_text('\n'.join(index)+'\n', encoding='utf-8')
    (out/'blind'/'scores.csv').write_text('\n'.join(scores)+'\n')
    (out/'answer_key.json').write_text(json.dumps({'entries': entries, 'blind_seed': blind_seed}, indent=2)+'\n')
    (out/'provenance.json').write_text(json.dumps({'bank': first['bank'], 'panel': first['panel'],
        'seeds': first['seeds'], 'sampling': first['sampling'],
        'checkpoint_hashes': {label: report['checkpoint_sha256'] for label, report in reports.items()},
        'banks': {label: report['bank'] for label, report in reports.items()},
        'condition': 'correct guide; paired training arms' if paired_arms else 'correct guide in both; only checkpoint changes',
        'pairs': 14, 'reel_seconds': 182, 'first_checkpoint_counterbalanced': True,
        'listening_decision': 'pending user'}, indent=2)+'\n')
    return {'pairs': 14, 'out': str(out)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--earlier', default='runs/ar_guided/listening_2000')
    p.add_argument('--later', default='runs/ar_guided/listening_5000')
    p.add_argument('--out-dir', default='runs/ar_guided/progress_2000_5000')
    p.add_argument('--paired-arms', action='store_true', help='Allow distinct banks while requiring the identical frozen listening panel')
    a = p.parse_args()
    print(compare(a.earlier, a.later, a.out_dir, paired_arms=a.paired_arms))


if __name__ == '__main__':
    main()
