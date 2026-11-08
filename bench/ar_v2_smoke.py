"""Two tiny, time-bounded real-data memorization checks; never starts pilot/base."""
from dataclasses import replace
import argparse
import json
import math
from pathlib import Path
import time

import torch

from src.ar.checkpoint import load_model
from src.ar.config import TrainConfig
from src.ar.data import CodeStore, atomic_json
from src.ar.pattern import delayed_pattern, masked_metrics
from src.ar.sampling import sample_codes
from src.ar.train import train


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', default='data/encodec_corpus/manifest.json')
    parser.add_argument('--out-dir', default='runs/ar_checks')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--seconds-per-seed', type=float, default=45)
    args = parser.parse_args()
    if not 0 < args.seconds_per_seed <= 45:
        raise ValueError('This check is capped at 45 training seconds per seed')
    torch.set_num_threads(2)
    store = CodeStore(args.manifest)
    template = TrainConfig.load('configs/ar_overfit.json')
    frames = math.ceil(template.seconds*template.model.frame_rate)   # four seconds at the codec frame rate
    results = []
    for seed in (42, 43):
        cfg = replace(template, manifest=args.manifest, seed=seed,
                      out_dir=str(Path(args.out_dir)/f'seed_{seed}'))
        result = train(cfg, device=args.device, max_wall_seconds=args.seconds_per_seed, finalize=False)
        model, checkpoint = load_model(result['checkpoint'], device=args.device)
        descriptor = store.training_descriptors(seed=seed, microstep=0, batch_size=1, frames=frames,
                                                fixed_groups=template.fixed_train_groups, fixed_start=template.fixed_start_frame)
        reference, lengths = store.batch(descriptor, frames)
        reference, lengths = reference.to(args.device), lengths.to(args.device)
        sequence, valid = delayed_pattern(reference, lengths, model.config.vocab_size)
        with torch.inference_mode():
            ce = float(masked_metrics(model(sequence[:, :-1]), sequence[:, 1:], valid[:, 1:])[0])
            generated = sample_codes(model, frames, temperature=0, seed=seed)
            accuracy = float((generated == reference).float().mean())
            first, cache = model(sequence[:, :frames//3], use_cache=True)
            second, cache = model(sequence[:, frames//3:-1], cache, use_cache=True)
            full = model(sequence[:, :-1])
            cached = torch.cat((first, second), 1)
        record = {'seed': seed, 'steps': result['step'], 'training_ce': ce,
                  'free_generation_token_accuracy': accuracy,
                  'cache_argmax_equal': bool(torch.equal(full.argmax(-1), cached.argmax(-1))),
                  'cache_max_logit_difference': float((full-cached).abs().max()),
                  'passed': ce < .02 and accuracy >= .999,
                  'source_fingerprint': checkpoint['source_fingerprint'], 'descriptor': descriptor}
        results.append(record)
        print(json.dumps(record), flush=True)
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    report = {'purpose': 'Memorization/correctness only; not general music quality', 'runs': results,
              'pilot_started': False, 'full_training_started': False}
    atomic_json(Path(args.out_dir)/'report.json', report)
    if not all(x['passed'] for x in results):
        raise SystemExit('Memorization gate did not pass within the bounded test; inspect report before any longer run')


if __name__ == '__main__':
    main()
