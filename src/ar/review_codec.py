"""Export a short, bounded codec review set. No language-model training."""
import argparse
import json
from pathlib import Path

import torch

from .audio import Codec, audio_summary, code_summary, write_wav
from .data import CodeStore, atomic_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', default='data/ar_manifest.json')
    parser.add_argument('--out-dir', default='runs/codec_review')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--count', type=int, default=5)
    parser.add_argument('--seconds', type=float, default=4)
    args = parser.parse_args()
    if not 1 <= args.count <= 10 or not 0 < args.seconds <= 10:
        raise ValueError('Codec review is limited to 1..10 excerpts of at most ten seconds')
    torch.set_num_threads(2)
    store = CodeStore(args.manifest)
    codec = Codec(store.manifest['codec'], device=args.device)
    ids = sorted(store.manifest['splits']['train'])
    frames = round(args.seconds*75)
    report = []
    for i in range(args.count):
        group_id = ids[i*len(ids)//args.count]
        start = min(750, max(0, store.groups[group_id]['frames']-frames))
        codes, lengths = store.batch([{'group': group_id, 'start': start}], frames)
        n = int(lengths[0])
        codes = codes[:, :n]
        wav = codec.decode(codes, samples=n*320)
        filename = f'codec_{i+1:02d}.wav'
        write_wav(Path(args.out_dir)/filename, wav)
        report.append({'file': filename, 'group': group_id, 'start_frame': start,
                       'artists': store.groups[group_id]['artists'],
                       'audio': audio_summary(wav), 'codebooks': code_summary(codes)})
    value = {'dataset_fingerprint': store.fingerprint, 'codec': store.manifest['codec'],
             'listening_review': 'pending', 'clips': report}
    atomic_json(Path(args.out_dir)/'report.json', value)
    print(json.dumps({'out_dir': args.out_dir, 'clips': len(report), 'listening_review': 'pending'}))


if __name__ == '__main__':
    main()
