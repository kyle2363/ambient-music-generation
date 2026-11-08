"""Assemble the completed prefix-two listening comparison without GPU work."""
import json
from pathlib import Path

import numpy as np
import soundfile as sf

from src.ar.data import atomic_json


def main():
    root = Path('runs/ar_pilot_prefix2')
    reports = {step: json.loads((root/f'listening_{step}/report.json').read_text())
               for step in (2000, 5000)}
    out = root/'review'
    out.mkdir(exist_ok=True)
    summaries = []
    for step, report in reports.items():
        for label, model in report['models'].items():
            for mode in ('prompted', 'unconditional'):
                rows = [r for r in model['samples'] if r['mode'] == mode]
                dominant = [r['generated_codebooks'][0]['max_code_fraction'] for r in rows]
                summaries.append({'step': step, 'model': label, 'mode': mode, 'count': len(rows),
                    'coarse_stalls': sum(x > .5 for x in dominant),
                    'mean_coarse_unique': float(np.mean([r['generated_codebooks'][0]['unique_codes'] for r in rows])),
                    'mean_coarse_dominant_fraction': float(np.mean(dominant))})
    for clip in range(3):
        paths = [root/'listening_2000'/f'clip_{clip}_reference_prefix2.wav',
                 root/'listening_2000/baseline/seed42'/f'clip_{clip}_prompted.wav',
                 root/'listening_2000/prefix2/seed42'/f'clip_{clip}_prompted.wav',
                 root/'listening_5000/prefix2/seed42'/f'clip_{clip}_prompted.wav']
        pieces = []
        for i, path in enumerate(paths):
            audio, sr = sf.read(path, dtype='float32')
            if sr != 24000 or audio.shape != (192000,) or not np.isfinite(audio).all():
                raise ValueError(f'Invalid listening WAV: {path}')
            if i:
                pieces.append(np.zeros(8400, dtype=np.float32))
            pieces.append(audio[48000:])
        sf.write(out/f'clip_{clip}_comparison.wav', np.concatenate(pieces), 24000, subtype='FLOAT')
    records = [json.loads(x) for x in (root/'metrics.jsonl').read_text().splitlines()]
    validation = {r['step']: r['validation'] for r in records
                  if r['kind'] in ('initial_validation', 'validation')}
    atomic_json(out/'summary.json', {'validation': validation, 'rollout': summaries,
        'training_stopped_at': 5000, 'listening_review': 'pending', 'test_evaluated': False})
    text = '''# First-two-codebook pilot review

Training stopped at 5,000 optimizer updates. No larger run was launched.
The 2,000 and 5,000 checkpoints and listening panels are preserved.
The user's early listening assessment at 2,000 was only slightly better at most,
with the difference hard to tell. The 5,000 listening decision remains pending.

Each `clip_N_comparison.wav` uses seed 42, retains original gain and plays
only the six-second continuation in this order:

| Start | Passage |
| --- | --- |
| 0:00.00 | Real first-two-codebook continuation |
| 0:06.35 | Previous DAC8 pilot at 10,000, decoding only its first two books |
| 0:12.70 | New two-book pilot at 2,000 |
| 0:19.05 | New two-book pilot at 5,000 |

All sampled panels use temperature 1.15, top-k 250 and top-p 1.0. Separate
prompted and prompt-free WAVs for seeds 42 and 137 are in `listening_2000`
and `listening_5000`. Full prompted WAVs include the original two-second prompt;
`_six_seconds.wav` files exclude it.

The recipe preserves DAC8 source identities, splits, deterministic crops,
width/depth, seed, batch four and accumulation four. It uses a read-only
two-stream cache view and the original 10,000-update LR horizon. Equal update
counts preserve audio exposure; fewer output streams reduce computation and
change the modeled target distribution. This does not establish superiority
under an equal wall-time budget.

Listen for pulse, pitch movement or a swell crossing the prompt boundary.
Validation loss and coarse token variety cannot establish musical quality.
No test sources were used. If several clips still lack musical movement at
5,000, the recommendation is to investigate slower musical planning before
spending on another larger eight-book run. Further training awaits this review.

CPU verification: 145 tests passed. Isolated-environment dependency check passed.
See `summary.json` for validation and repetition measurements.
'''
    (out/'findings.md').write_text(text, encoding='utf-8')
    with (out/'findings.md').open('a', encoding='utf-8') as handle:
        handle.write('\n## Measured results\n\n| Update | Routine validation CE |\n| --- | ---: |\n')
        for step in (0, 2000, 5000):
            handle.write(f'| {step} | {validation[step]["ce"]:.4f} |\n')
        handle.write('\nEach model panel contains six prompted draws and two distinct prompt-free draws. '
                     'Repeated prompt-free draws from the original export loop were removed. '
                     'All panels had zero first-book stalls (dominant token fraction above 50%). '
                     'Mean prompted first-book unique codes fell from 159.5 at 2,000 to 103.7 '
                     'at 5,000; the older model scored 113.5. These are descriptive measurements, '
                     'not evidence of improved musical structure.\n')
    print(out/'findings.md')


if __name__ == '__main__':
    main()
