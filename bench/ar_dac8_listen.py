"""Export the frozen three-source DAC-4/DAC-8 listening panel. No training."""
import argparse
from pathlib import Path
import torch
from src.ar.audio import Codec, code_summary, write_wav
from src.ar.checkpoint import load_model
from src.ar.data import CodeStore, atomic_json
from src.ar.encode import read_json
from src.ar.sampling import sample_codes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--panel', default='configs/ar_dac8_listening.json')
    parser.add_argument('--out-dir', required=True)
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()
    torch.set_num_threads(2)
    panel = read_json(args.panel)
    model, saved = load_model(args.checkpoint, device=args.device)
    entry = panel['datasets'][str(model.config.n_codebooks)]
    store = CodeStore(entry['manifest'])
    if store.fingerprint != entry['fingerprint'] or store.fingerprint != saved['dataset_fingerprint']:
        raise ValueError('Listening panel/checkpoint dataset mismatch')
    codec = Codec(saved['codec'], device=args.device)
    out = Path(args.out_dir)
    reports = []
    for i, clip in enumerate(panel['clips']):
        descriptor = clip[str(model.config.n_codebooks)]
        if descriptor['group'] not in store.manifest['splits']['val']:
            raise ValueError('Listening source is not validation data')
        reference, lengths = store.batch([descriptor], 600)
        if int(lengths[0]) != 600:
            raise ValueError('Listening excerpt must contain eight seconds')
        reference = reference.to(args.device)
        codes = sample_codes(model, 600, prompt=reference[:, :150],
                             seed=panel['seed'], **panel['sampling'])
        if not torch.equal(codes[:, :150], reference[:, :150]):
            raise ValueError('Prompt preservation failed')
        audio = codec.decode(codes, samples=192000)
        real = codec.decode(reference, samples=192000)
        write_wav(out/f'clip_{i}_generated_six_seconds.wav', audio[48000:])
        write_wav(out/f'clip_{i}_reference.wav', real)
        write_wav(out/f'clip_{i}_prompt.wav', real[:48000])
        reports.append({'source_stem': clip['source_stem'], 'descriptor': descriptor,
                        'generated_codebooks': code_summary(codes[:, 150:])})
    atomic_json(out/'report.json', {'checkpoint': args.checkpoint, 'step': saved['step'],
        'seed': panel['seed'], 'sampling': panel['sampling'], 'clips': reports,
        'scored_seconds': 6, 'listening_review': 'pending',
        'old_validation_leakage_caveat': True})
    print(f'Exported three matched prompts to {out}')


if __name__ == '__main__':
    main()
