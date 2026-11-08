"""Matched validation listening panel: two-book pilot versus frozen DAC8 pilot."""
import argparse
import copy
import json
from pathlib import Path

import torch

from src.ar.audio import Codec, audio_summary, code_summary, write_wav
from src.ar.checkpoint import load_model
from src.ar.data import CodeStore, atomic_json
from src.ar.sampling import sample_codes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--baseline', default='runs/ar_pilot_dac8/last.pt')
    parser.add_argument('--panel', default='configs/ar_dac8_listening.json')
    parser.add_argument('--out-dir', required=True)
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()
    torch.set_num_threads(2)
    panel = json.loads(Path(args.panel).read_text())
    store = CodeStore(panel['datasets']['8']['manifest'])
    if store.fingerprint != panel['datasets']['8']['fingerprint']:
        raise ValueError('Frozen panel fingerprint changed')
    references = []
    for clip in panel['clips']:
        descriptor = clip['8']
        if descriptor['group'] not in store.manifest['splits']['val']:
            raise ValueError('Listening source must be validation')
        codes, lengths = store.batch([descriptor], 600)
        if int(lengths[0]) != 600:
            raise ValueError('Panel requires eight seconds')
        references.append(codes.to(args.device))
    codec = Codec(store.manifest['codec'], device=args.device)
    prefix_codec = copy.copy(codec)
    prefix_codec.n_codebooks = 2
    out = Path(args.out_dir)
    report = {'sampling': {'temperature': 1.15, 'top_k': 250, 'top_p': 1.0},
              'seeds': [42, 137], 'scored_seconds': 6, 'decoded_codebooks': 2,
              'listening_review': 'pending', 'test_evaluated': False, 'models': {}}
    for i, codes in enumerate(references):
        write_wav(out/f'clip_{i}_reference_prefix2.wav', codec.decode(codes, n_codebooks=2))
    for label, path, k in [('baseline', args.baseline, 8), ('prefix2', args.checkpoint, 2)]:
        model, saved = load_model(path, device=args.device)
        if model.config.n_codebooks != k:
            raise ValueError('Unexpected model codebook count')
        if saved['codec'] != {**store.manifest['codec'], 'n_codebooks': k}:
            raise ValueError('Checkpoint codec differs from the source corpus')
        expected = store.fingerprint if k == 8 else CodeStore(saved['train_config']['manifest']).fingerprint
        if saved['dataset_fingerprint'] != expected:
            raise ValueError('Checkpoint dataset mismatch')
        if k == 2:
            view = CodeStore(saved['train_config']['manifest'])
            if view.manifest['codebook_projection']['source_fingerprint'] != store.fingerprint:
                raise ValueError('Prefix model does not use the panel source data')
        rows = []
        for seed in report['seeds']:
            for i, ref in enumerate(references):
                for mode in ('prompted', 'unconditional'):
                    if mode == 'unconditional' and i != 0:
                        continue  # No prompt: a fixed seed is the same draw for every clip.
                    prompt = ref[:, :150, :k] if mode == 'prompted' else None
                    codes = sample_codes(model, 600, prompt=prompt, seed=seed, **report['sampling'])
                    if prompt is not None and not torch.equal(codes[:, :150], prompt):
                        raise ValueError('Prompt changed')
                    # Decode only the two predicted books, with the matching codec geometry.
                    decoder = codec if k == 8 else prefix_codec
                    audio = decoder.decode(codes, n_codebooks=2)
                    name = f'{label}/seed{seed}/clip_{i}_{mode}.wav'
                    write_wav(out/name, audio)
                    write_wav(out/name.replace('.wav', '_six_seconds.wav'), audio[48000:])
                    rows.append({'file': name, 'seed': seed, 'clip': i, 'mode': mode,
                                 'audio': audio_summary(audio[48000:]),
                                 'generated_codebooks': code_summary(codes[:, 150:, :2])})
        report['models'][label] = {'checkpoint': str(Path(path).resolve()), 'step': saved['step'], 'samples': rows}
        atomic_json(out/'report.json', report)
        del model
    print(f'Exported matched comparison to {out}', flush=True)


if __name__ == '__main__':
    # Reuse the same frozen DAC decoder for either input geometry.
    main()
