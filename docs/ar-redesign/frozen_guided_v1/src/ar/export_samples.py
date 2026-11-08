"""Explicit listening export, separate from routine checkpoint monitoring."""
import argparse
from dataclasses import replace
import torch
from .checkpoint import load_model
from .config import TrainConfig
from .data import CodeStore
from .train import export_samples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--out-dir', required=True)
    parser.add_argument('--count', type=int, default=4, help='Number of each sample type')
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()
    if not 1 <= args.count <= 20:
        raise ValueError('count must be between 1 and 20')
    torch.set_num_threads(2)
    model, payload = load_model(args.checkpoint, device=args.device)
    config = TrainConfig(**{**payload['train_config'], 'model': model.config})
    config = replace(config, out_dir=args.out_dir, sample_count=args.count, prompt_sample_count=args.count)
    store = CodeStore(config.manifest)
    if store.fingerprint != payload['dataset_fingerprint']:
        raise ValueError('Dataset differs from the checkpoint')
    export_samples(model, store, config, payload['step'], args.device)


if __name__ == '__main__':
    main()
