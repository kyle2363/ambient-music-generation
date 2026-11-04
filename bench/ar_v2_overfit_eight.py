"""Manual eight-clip gate. Coordinate computer availability before running.

Does not start the corpus pilot or main run. All updates are foreground work.
"""
import argparse
from dataclasses import replace
import json
from pathlib import Path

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
    args = parser.parse_args()
    torch.set_num_threads(2)
    config = TrainConfig.load(args.config)
    if config.fixed_train_groups != 8 or config.batch_size != 8 or config.seconds != 4 or config.max_steps > 3000:
        raise ValueError('This gate requires eight fixed four-second clips and at most 3000 updates')
    result = train(config, device=args.device, max_wall_seconds=args.max_wall_seconds, finalize=False)
    store = CodeStore(config.manifest)
    descriptor = store.training_descriptors(seed=config.seed, microstep=0, batch_size=8,
        frames=300, fixed_groups=8, fixed_start=config.fixed_start_frame)
    reference, lengths = store.batch(descriptor, 300)
    if not (lengths == 300).all():
        raise ValueError('The fixed eight-clip gate requires complete four-second excerpts')
    model, checkpoint = load_model(result['checkpoint'], device=args.device)
    prompt = reference[:, :150].to(args.device)
    generated = sample_codes(model, 300, prompt=prompt, temperature=0, seed=config.seed)
    accuracy = (generated[:, 150:].cpu() == reference[:, 150:]).float().mean((1, 2)).tolist()
    report = {'steps': result['step'], 'continuation_accuracy_per_clip': accuracy,
              'prompt_preserved': bool(torch.equal(generated[:, :150].cpu(), reference[:, :150])),
              'passed': min(accuracy) >= .99, 'descriptors': descriptor,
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
