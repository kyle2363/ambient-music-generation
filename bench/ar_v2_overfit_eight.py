"""Manual eight-clip gate. Coordinate computer availability before running.

Does not start the corpus pilot or main run. All updates are foreground work.
"""
import argparse
import math
from dataclasses import replace
import json
from pathlib import Path
import time

import torch

from src.ar.checkpoint import load_model
from src.ar.config import TrainConfig
from src.ar.data import CodeStore, atomic_json
from src.ar.sampling import sample_codes
from src.ar.train import train


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/ar_overfit_eight.json')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--max-wall-seconds', type=float, default=180)
    parser.add_argument('--export-audio', action='store_true')
    parser.add_argument('--check-resume', action='store_true', help='Split the bounded training budget around a checkpoint reload')
    args = parser.parse_args()
    torch.set_num_threads(2)
    config = TrainConfig.load(args.config)
    if not 0 < args.max_wall_seconds <= 180:
        raise ValueError('Eight-clip checks are capped at 180 training seconds')
    if config.fixed_train_groups != 8 or config.batch_size != 8 or config.seconds != 4 or config.max_steps > 3000:
        raise ValueError('This gate requires eight fixed four-second clips and at most 3000 updates')
    if config.model.d_model > 128 or config.model.n_layers > 4 or config.sample_every:
        raise ValueError('This gate requires a tiny model (width <=128, layers <=4) and no routine exports')
    started = time.perf_counter()
    result = train(config, device=args.device,
                   max_wall_seconds=args.max_wall_seconds/(2 if args.check_resume else 1),
                   stop_after=max(1, config.max_steps//2) if args.check_resume else None, finalize=False)
    first_step = result['step']
    resumed = False
    remaining = args.max_wall_seconds-(time.perf_counter()-started)
    if args.check_resume and not result['completed'] and remaining > 0:
        result = train(config, device=args.device, resume=result['checkpoint'],
                       max_wall_seconds=remaining, finalize=False)
        resumed = True
    store = CodeStore(config.manifest)
    frames = math.ceil(config.seconds*config.model.frame_rate)     # four seconds at the codec frame rate
    half = frames//2
    descriptor = store.training_descriptors(seed=config.seed, microstep=0, batch_size=8,
        frames=frames, fixed_groups=8, fixed_start=config.fixed_start_frame)
    reference, lengths = store.batch(descriptor, frames)
    if not (lengths == frames).all():
        raise ValueError('The fixed eight-clip gate requires complete four-second excerpts')
    model, checkpoint = load_model(result['checkpoint'], device=args.device)
    prompt = reference[:, :half].to(args.device)
    generated = sample_codes(model, frames, prompt=prompt, temperature=0, seed=config.seed)
    accuracy = (generated[:, half:].cpu() == reference[:, half:]).float().mean((1, 2)).tolist()
    preserved = bool(torch.equal(generated[:, :half].cpu(), reference[:, :half]))
    report = {'steps': result['step'], 'continuation_accuracy_per_clip': accuracy,
              'n_codebooks': config.model.n_codebooks,
              'resumed': resumed, 'first_checkpoint_step': first_step,
              'per_codebook_continuation_accuracy': (generated[:, half:].cpu() == reference[:, half:]).float().mean((0, 1)).tolist(),
              'training_metrics': checkpoint['metrics'],
              'prompt_preserved': preserved,
              'passed': preserved and min(accuracy) >= .99 and (resumed or not args.check_resume),
              'descriptors': descriptor,
              'source_fingerprint': checkpoint['source_fingerprint'],
              'pilot_started': False, 'full_training_started': False}
    if args.export_audio:
        from src.ar.audio import Codec, write_wav
        codec = Codec(store.manifest['codec'], device=args.device)
        for i in range(8):
            for label, codes in (('reference', reference), ('generated', generated)):
                audio = codec.decode(codes[i:i+1], samples=96000)
                write_wav(Path(config.out_dir)/f'{label}_{i:02d}.wav', audio)
    atomic_json(Path(config.out_dir)/'gate_report.json', report)
    print(json.dumps(report, indent=2))
    if not report['passed']:
        raise SystemExit('Eight-clip gate failed or did not converge within budget; do not start the pilot')


if __name__ == '__main__':
    main()
