from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch

from .checkpoint import load_model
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
    args = parser.parse_args()
    store = CodeStore(args.manifest)
    model, payload = load_model(args.checkpoint, device=args.device, dataset_fingerprint=store.fingerprint)
    frames = math.ceil(payload['train_config']['seconds']*store.frame_rate)
    result = evaluate(model, store, store.evaluation_descriptors(args.split, frames), frames,
                      batch_size=args.batch_size, unigram=train_unigram(store))
    report = {'checkpoint_sha256': file_hash(args.checkpoint), 'split': args.split,
              'dataset_fingerprint': store.fingerprint, 'metrics': result,
              'listening_assessment': 'not performed by this command'}
    atomic_json(args.out, report)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
