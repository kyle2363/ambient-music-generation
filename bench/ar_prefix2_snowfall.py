"""Export a user-requested Snowfall listening example (training source)."""
import copy
from pathlib import Path

import torch

from src.ar.audio import Codec, write_wav
from src.ar.checkpoint import load_model
from src.ar.data import CodeStore, atomic_json
from src.ar.sampling import sample_codes


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    device = 'cuda'
    store = CodeStore('data/dac8_corpus_expanded/manifest.json')
    group = next(g for g in store.groups.values() if '0b045af8008adc33' in g['stems'])
    split = next(s for s, ids in store.manifest['splits'].items() if group['id'] in ids)
    descriptor = {'group': group['id'], 'start': 2250}
    reference, lengths = store.batch([descriptor], 600)
    assert int(lengths[0]) == 600
    reference = reference.to(device)
    codec = Codec(store.manifest['codec'], device=device)
    prefix_codec = copy.copy(codec)
    prefix_codec.n_codebooks = 2
    out = Path('runs/ar_pilot_prefix2/snowfall')
    write_wav(out/'reference_dac8.wav', codec.decode(reference))
    real = codec.decode(reference, n_codebooks=2)
    write_wav(out/'reference_prefix2.wav', real)
    report = {'source': 'oneheart x reidenshi - snowfall (original, not slowed)',
              'source_stem': '0b045af8008adc33', 'split': split,
              'held_out': False, 'descriptor': descriptor, 'start_seconds_after_trim': 30,
              'prompt_seconds': 2, 'generated_seconds': 6,
              'sampling': {'temperature': 1.15, 'top_k': 250, 'top_p': 1.0},
              'seeds': [42, 137], 'decoded_codebooks': 2, 'models': {}}
    pieces = {seed: [real[48000:]] for seed in report['seeds']}
    for label, path, k in [
        ('older', 'runs/ar_pilot_dac8/last.pt', 8),
        ('step2000', 'runs/ar_pilot_prefix2/step_002000.pt', 2),
        ('step5000', 'runs/ar_pilot_prefix2/step_005000.pt', 2),
    ]:
        model, saved = load_model(path, device=device)
        expected = (store.fingerprint if k == 8 else
                    CodeStore(saved['train_config']['manifest']).fingerprint)
        if saved['dataset_fingerprint'] != expected or model.config.n_codebooks != k:
            raise ValueError('Checkpoint dataset or geometry mismatch')
        if saved['codec'] != {**store.manifest['codec'], 'n_codebooks': k}:
            raise ValueError('Codec mismatch')
        for seed in report['seeds']:
            prompt = reference[:, :150, :k]
            codes = sample_codes(model, 600, prompt=prompt, seed=seed, **report['sampling'])
            assert torch.equal(codes[:, :150], prompt)
            audio = (codec if k == 8 else prefix_codec).decode(codes, n_codebooks=2)
            write_wav(out/f'{label}_seed{seed}_full.wav', audio)
            write_wav(out/f'{label}_seed{seed}_continuation.wav', audio[48000:])
            pieces[seed].extend([torch.zeros(8400), audio[48000:]])
        report['models'][label] = {'checkpoint': path, 'step': saved['step']}
        del model
    for seed, segments in pieces.items():
        write_wav(out/f'snowfall_comparison_seed{seed}.wav', torch.cat(segments))
    atomic_json(out/'report.json', report)
    print(f'Exported Snowfall comparisons to {out}', flush=True)


if __name__ == '__main__':
    main()
