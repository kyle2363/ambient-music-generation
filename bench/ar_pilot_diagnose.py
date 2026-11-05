"""Short inference-only comparison. Does not train or modify checkpoints."""
import argparse
from pathlib import Path
import torch
from src.ar.audio import Codec, audio_summary, code_summary, write_wav
from src.ar.checkpoint import load_model
from src.ar.data import CodeStore, atomic_json
from src.ar.pattern import delayed_pattern, revert_pattern
from src.ar.sampling import sample_codes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', default='runs/ar_pilot/best.pt')
    parser.add_argument('--out', required=True)
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()
    torch.set_num_threads(2)
    store = CodeStore('data/ar_manifest.json')
    model, payload = load_model(args.checkpoint, device=args.device, dataset_fingerprint=store.fingerprint)
    codec = Codec(payload['codec'], device=args.device)
    descriptors = store.evaluation_descriptors('val', 300)[::3][:2]
    reference, _ = store.batch(descriptors, 300)
    reference = reference.to(args.device)
    modes = {'reference': reference}
    with torch.inference_mode():
        sequence, _ = delayed_pattern(reference)
        logits = model(sequence[:, :-1])
        prediction = torch.cat((sequence[:, :1], logits.argmax(-1)), 1)
        modes['teacher_argmax'] = revert_pattern(prediction, 300)
        for name, temp, k, p in [('greedy', 0, 250, 1), ('sampled', 1, 250, 1), ('cool', .7, 50, .9)]:
            modes[name] = sample_codes(model, 300, prompt=reference[:, :150],
                                      temperature=temp, top_k=k, top_p=p, seed=42)
    report = {'checkpoint_step': payload['step'], 'descriptors': descriptors,
              'note': 'Audio contains only the two-second continuation. Teacher argmax uses real history at every step and is not free generation.',
              'modes': {}}
    for name, codes in modes.items():
        tail = codes[:, 150:]
        entry = {'accuracy_vs_reference_per_head': (tail == reference[:, 150:]).float().mean((0, 1)).tolist(),
                 'codebooks': code_summary(tail), 'audio': []}
        for i in range(2):
            for count in range(1, 5):
                wav = codec.decode(codes[i:i+1], samples=96000, n_codebooks=count)[48000:]
                filename = f'clip{i}_{name}_cb{count}.wav'
                write_wav(Path(args.out)/filename, wav)
                entry['audio'].append({'file': filename, **audio_summary(wav)})
        report['modes'][name] = entry
    atomic_json(Path(args.out)/'report.json', report)
    for name, entry in report['modes'].items():
        print(name, 'accuracy', entry['accuracy_vs_reference_per_head'],
              'repeat', [round(x['adjacent_repeat_fraction'], 3) for x in entry['codebooks']], flush=True)


if __name__ == '__main__':
    main()
