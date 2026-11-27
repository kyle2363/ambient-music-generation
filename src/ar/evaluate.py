from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch

from .checkpoint import load_model
from .codecs import same_codec_except_length_cap
from .data import CodeStore, atomic_json, file_hash
from .train import evaluate, train_unigram


def main():
    parser = argparse.ArgumentParser(description='Evaluate a frozen AR checkpoint. Test split access is explicit.')
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--manifest', default='data/encodec_corpus_v2/manifest.json')
    parser.add_argument('--out', required=True)
    parser.add_argument('--split', choices=('val', 'test'), default='val')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--other-dataset', action='store_true',
                        help='Evaluate-only: score a checkpoint trained on a different dataset fingerprint '
                             '(validation split only). Codec, model-config and strict weight checks stay on.')
    args = parser.parse_args()
    if args.other_dataset and args.split != 'val':
        parser.error('--other-dataset is limited to the validation split')
    store = CodeStore(args.manifest)
    model, payload = load_model(args.checkpoint, device=args.device,
                                dataset_fingerprint=None if args.other_dataset else store.fingerprint)
    if payload['codec'] != store.manifest['codec'] and not (
            args.other_dataset and same_codec_except_length_cap(payload['codec'], store.manifest['codec'])):
        raise ValueError('Checkpoint codec metadata differs from the manifest codec')
    frames = math.ceil(payload['train_config']['seconds']*store.frame_rate)
    result = evaluate(model, store, store.evaluation_descriptors(args.split, frames), frames,
                      batch_size=args.batch_size, unigram=train_unigram(store))
    report = {'checkpoint_sha256': file_hash(args.checkpoint), 'split': args.split,
              'dataset_fingerprint': store.fingerprint,
              'checkpoint_dataset_fingerprint': payload['dataset_fingerprint'],
              'other_dataset_override': args.other_dataset, 'metrics': result,
              'listening_assessment': 'not performed by this command'}
    atomic_json(args.out, report)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
