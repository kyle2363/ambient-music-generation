"""Compare controlled DAC8 continuations on the frozen validation listening panel."""
import argparse
import json
import os
from pathlib import Path
import threading
import time

import numpy as np
import torch

from src.ar.audio import Codec, code_summary, write_wav
from src.ar.checkpoint import load_model
from src.ar.data import CodeStore, atomic_json
from src.ar.pattern import delayed_pattern
from src.ar.sampling import sample_codes


@torch.inference_mode()
def controlled_sample(model, reference, seed, forced_heads, temperature, top_k):
    # Make the usual sampler draw even for forced coordinates, keeping RNG aligned.
    # All ordinary logits and all cache updates still come from the trained model.
    pattern, _ = delayed_pattern(reference)

    def force_delayed_coordinates(module, inputs, output):
        logits, cache = output
        row = cache.position
        for head in forced_heads:
            frame = row - 1 - head
            if 150 <= frame < reference.size(1):
                scores = logits[:, -1, head]
                scores.fill_(-torch.inf)
                scores.scatter_(1, pattern[:, row, head:head + 1], 0)

    hook = model.register_forward_hook(force_delayed_coordinates) if forced_heads else None
    try:
        codes = sample_codes(model, reference.size(1), prompt=reference[:, :150],
                             seed=seed, temperature=temperature, top_k=top_k)
    finally:
        if hook:
            hook.remove()
    assert torch.equal(codes[:, :150], reference[:, :150])
    for head in forced_heads:
        assert torch.equal(codes[:, :, head], reference[:, :, head])
    return codes


def features(audio):
    # 250 ms envelope bins; chroma uses 2048-sample Hann windows at 24 kHz.
    x = audio.numpy().astype(np.float64)
    envelope = 10 * np.log10(np.maximum(np.mean(x.reshape(-1, 6000)**2, axis=1), 1e-12))
    windows = np.lib.stride_tricks.sliding_window_view(x, 2048)[::512]
    power = np.abs(np.fft.rfft(windows * np.hanning(2048)))**2
    hz = np.fft.rfftfreq(2048, 1 / 24000)
    use = (hz >= 110) & (hz <= 2200)
    pitch_class = np.round(69 + 12 * np.log2(hz[use] / 440)).astype(int) % 12
    chroma = np.stack([power[:, use][:, pitch_class == i].sum(axis=1)
                       for i in range(12)], axis=1)
    chroma /= np.maximum(np.linalg.norm(chroma, axis=1, keepdims=True), 1e-12)
    return envelope, chroma


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--modes', nargs='+', default=['free', 'real1', 'real2', 'real4', 'cool'])
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--seconds-limit', type=int, default=235)
    args = parser.parse_args()
    watchdog = threading.Timer(args.seconds_limit, os._exit, args=(124,))
    watchdog.daemon = True
    watchdog.start()
    start = time.monotonic()
    torch.set_num_threads(2)
    panel = json.loads(Path('configs/ar_dac8_listening.json').read_text())
    store = CodeStore(panel['datasets']['8']['manifest'])
    assert store.fingerprint == panel['datasets']['8']['fingerprint']
    checkpoint = Path('runs/ar_pilot_dac8/last.pt')
    model, payload = load_model(checkpoint, device=args.device, dataset_fingerprint=store.fingerprint)
    codec = Codec(payload['codec'], device=args.device)
    rows = []
    args.out.mkdir(parents=True, exist_ok=True)
    refs = []
    for clip in panel['clips']:
        desc = clip['8']
        assert desc['group'] in store.manifest['splits']['val']
        ref, lengths = store.batch([desc], 600)
        assert lengths.item() == 600
        ref = ref.to(args.device)
        reference_audio = codec.decode(ref)[48000:]
        refs.append((ref, features(reference_audio)))
    modes = {'free': ((), 1, 250), 'real1': ((0,), 1, 250), 'real2': (range(2), 1, 250),
             'real4': (range(4), 1, 250), 'real8': (range(8), 1, 250),
             'cool': ((), .8, 250), 'warm': ((), 1.15, 250)}
    for mode in args.modes:
        prefix_count = int(mode.removeprefix('prefix')) if mode.startswith('prefix') else None
        heads, temperature, top_k = ((), 1, 250) if prefix_count else modes[mode]
        for i, (ref, (ref_env, ref_chroma)) in enumerate(refs):
            codes = ref if prefix_count else controlled_sample(model, ref, args.seed, heads,
                                                               temperature, top_k)
            audio = codec.decode(codes, n_codebooks=prefix_count)[48000:]
            envelope, chroma = features(audio)
            filename = f'clip_{i}_{mode}_seed{args.seed}.wav'
            write_wav(args.out / filename, audio)
            row = dict(clip=i, mode=mode, seed=args.seed, forced_heads=list(heads),
                       temperature=temperature, top_k=top_k, filename=filename,
                       reference_only_books=prefix_count,
                       rms_dbfs=float(10 * torch.log10(audio.square().mean())),
                       envelope_mae_db=float(np.abs(envelope-ref_env).mean()),
                       chroma_cosine=float(np.sum(chroma*ref_chroma, axis=1).mean()),
                       codebooks=code_summary(codes[:, 150:, :prefix_count]))
            rows.append(row)
            print(filename, 'envelope dB', round(row['envelope_mae_db'], 2),
                  'chroma', round(row['chroma_cosine'], 3), flush=True)
            atomic_json(args.out / 'report.json', dict(checkpoint=str(checkpoint),
                        step=payload['step'], dataset_fingerprint=store.fingerprint,
                        panel=panel['clips'], elapsed_seconds=time.monotonic()-start, results=rows))
    watchdog.cancel()


if __name__ == '__main__':
    main()
