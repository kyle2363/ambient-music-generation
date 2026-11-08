"""Bounded inference-only rollout panel. Never starts training."""
import argparse
import json
import os
from pathlib import Path
import random
import threading
import time

import torch

from src.ar.audio import Codec, code_summary, write_wav
from src.ar.checkpoint import load_model
from src.ar.data import CodeStore, atomic_json
from src.ar.sampling import sample_codes


def rms_db(audio):
    return float(10 * torch.log10(audio.float().square().mean().clamp_min(1e-12)))


def select_panel(store, excluded, seed):
    candidates = [g for g in sorted(store.manifest['splits']['val'])
                  if g not in excluded and store.groups[g]['frames'] >= 600]
    if len(candidates) < 24:
        raise ValueError('Need 24 eligible unique validation groups')
    chosen = random.Random(seed).sample(candidates, 24)
    return [{'group': g, 'start': (store.groups[g]['frames'] - 600) // 2}
            for g in chosen]


def summarize(rows):
    summary = {}
    for mode in dict.fromkeys(r['mode'] for r in rows):
        selected = [r for r in rows if r['mode'] == mode]
        n = len(selected)
        if not n:
            continue
        counts = {'cb0_dominance_gt_0.5': sum(r['cb0_dominant_fraction'] > .5 for r in selected)}
        if not mode.startswith('unconditional'):
            counts['final_second_drop_gt_12_db'] = sum(r['final_minus_reference_prompt_db'] < -12 for r in selected)
        summary[mode] = {'completed': n, 'thresholds': {
            name: {'count': count, 'fraction': count / n,
                   'event_to_nonevent_odds': f'{count}:{n-count}'}
            for name, count in counts.items()}}
    return summary


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', default='runs/ar_pilot_dac8/last.pt')
    parser.add_argument('--panel', default='configs/ar_dac8_listening.json')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--compare-unconditional', action='store_true')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if (args.out / 'report.json').exists():
        raise ValueError('Choose a fresh output directory')
    started = time.monotonic()
    limit = 115 if args.compare_unconditional else 235
    watchdog = threading.Timer(limit, lambda: os._exit(124))
    watchdog.daemon = True
    watchdog.start()
    rows = []
    report = {'checkpoint': args.checkpoint, 'seed': args.seed,
              'watchdog_seconds': limit, 'status': 'initializing',
              'frames': 600, 'prompt_frames': 150, 'scored_seconds': 6,
              'batch_size': 8, 'top_k': 250, 'top_p': 1.0,
              'note': 'Real means cached DAC reconstruction. Unconditional uses an empty prompt and scores frames 150:600; it has no prompt-relative metric.',
              'results': rows}

    def save():
        report.update(elapsed_seconds=time.monotonic() - started, summary=summarize(rows))
        atomic_json(args.out / 'report.json', report)

    save()
    try:
        torch.set_num_threads(2)
        panel = json.loads(Path(args.panel).read_text(encoding='utf-8'))
        dataset = panel['datasets']['8']
        store = CodeStore(dataset['manifest'])
        if store.fingerprint != dataset['fingerprint'] or store.n_codebooks != 8:
            raise ValueError('Panel dataset fingerprint or codebook mismatch')
        excluded = {clip['8']['group'] for clip in panel['clips']}
        descriptors = select_panel(store, excluded, args.seed)
        report.update(dataset_fingerprint=store.fingerprint, panel=descriptors,
                      excluded_groups=sorted(excluded), status='running')
        save()
        model, payload = load_model(args.checkpoint, device=args.device,
                                    dataset_fingerprint=store.fingerprint)
        if model.config.n_codebooks != 8:
            raise ValueError('Expected DAC8 checkpoint')
        codec = Codec(payload['codec'], device=args.device)
        report['step'] = payload['step']
        modes = [('real', None), ('normal', 1.), ('cool', .8),
                 ('warm', 1.15), ('unconditional', 1.)]
        if args.compare_unconditional:
            modes = [('unconditional', 1.), ('unconditional_warm', 1.15)]
        for batch_start in range(0, 24, 8):
            reference, lengths = store.batch(descriptors[batch_start:batch_start+8], 600)
            if not bool((lengths == 600).all()):
                raise ValueError('Incomplete reference excerpt')
            reference = reference.to(args.device)
            # All stochastic modes reset to this same seed for the batch.
            batch_seed = args.seed + batch_start // 8
            reference_audio = [] if args.compare_unconditional else [
                codec.decode(reference[i:i+1], samples=192000) for i in range(8)]
            prompt_db = [rms_db(wav[24000:48000]) for wav in reference_audio]
            for mode, temperature in modes:
                prompted = not mode.startswith('unconditional')
                if mode == 'real':
                    codes = reference
                else:
                    prompt = reference[:, :150] if prompted else reference[:, :0]
                    codes = sample_codes(model, 600, prompt=prompt, seed=batch_seed,
                                         temperature=temperature, top_k=250, top_p=1.)
                    if prompted and not torch.equal(codes[:, :150], reference[:, :150]):
                        raise ValueError('Prompt preservation failed')
                for slot in range(8):
                    clip = batch_start + slot
                    audio = reference_audio[slot] if mode == 'real' else codec.decode(codes[slot:slot+1], samples=192000)
                    tail = audio[48000:]
                    cb0 = code_summary(codes[slot:slot+1, 150:])[0]
                    row = {'clip': clip, 'descriptor': descriptors[clip], 'mode': mode,
                           'batch_seed': batch_seed, 'temperature': temperature,
                           'cb0_dominant_fraction': cb0['max_code_fraction'],
                           'cb0_entropy_bits': cb0['entropy_bits'],
                           'cb0_unique_codes': cb0['unique_codes'],
                           'cb0_adjacent_repeat_fraction': cb0['adjacent_repeat_fraction'],
                           'rms_dbfs': rms_db(tail), 'final_second_rms_dbfs': rms_db(tail[-24000:])}
                    if prompted:
                        row['reference_prompt_last_second_rms_dbfs'] = prompt_db[slot]
                        row['final_minus_reference_prompt_db'] = row['final_second_rms_dbfs'] - prompt_db[slot]
                    if clip == 0:
                        filename = f'first_{mode}.wav'
                        write_wav(args.out / filename, tail)
                        row['filename'] = filename
                    rows.append(row)
                    save()
                print(f'Completed {mode}, clips {batch_start}:{batch_start+8}', flush=True)
        report['status'] = 'complete'
        save()
    except BaseException as exc:
        report.update(status='failed', error=str(exc))
        save()
        raise
    finally:
        watchdog.cancel()


if __name__ == '__main__':
    main()
