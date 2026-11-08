"""Resume an existing frozen encoding plan, ignoring unplanned recordings."""
import argparse
import json
from pathlib import Path

import torch

from .data import CodeStore, default_codec_weights
from .encode import AUDIO_EXTENSIONS, checked_json, encode_corpus, file_stamp


def validate_plan(out_dir):
    plan = checked_json(Path(out_dir)/'job.json')
    donor = CodeStore(plan['split_from'])
    if donor.fingerprint != plan['donor_fingerprint']:
        raise ValueError('Original split manifest changed')
    planned = {s['path'] for s in plan['sources']}
    for source in plan['sources']:
        if not Path(source['path']).is_file() or file_stamp(source['path']) != source['file_stamp']:
            raise ValueError(f'Planned source is missing or changed: {source["path"]}')
    extras = sorted(str(p.resolve()) for p in Path(plan['audio_dir']).rglob('*')
                    if p.is_file() and p.suffix.lower() in AUDIO_EXTENSIONS
                    and str(p.resolve()) not in planned)
    return plan, extras


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out-dir', required=True)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--codec-weights')
    parser.add_argument('--plan-only', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(2)
    plan, extras = validate_plan(args.out_dir)
    print(f'Using {len(plan["sources"])} planned recordings; skipping {len(extras)} unplanned recordings.', flush=True)
    weights = Path(args.codec_weights) if args.codec_weights else default_codec_weights()
    try:
        result = encode_corpus(plan, args.out_dir, weights=weights,
                               device=args.device, plan_only=args.plan_only)
    except KeyboardInterrupt:
        print('\nStopped. Rerun the same command to resume saved chunks.', flush=True)
        raise SystemExit(130)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
