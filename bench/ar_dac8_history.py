"""Compare true, spliced, and shortened histories for the same validation targets."""
import json
import os
import threading
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from src.ar.checkpoint import load_model
from src.ar.data import CodeStore, atomic_json
from src.ar.pattern import delayed_pattern


@torch.inference_mode()
def target_losses(model, codes):
    # Score the last 15 raw frames. Each head's targets occupy different delayed rows.
    frames = codes.size(1)
    sequence, _ = delayed_pattern(codes)
    logits = model(sequence[:, :-1])
    losses = []
    for head in range(codes.size(2)):
        scores = logits[:, frames-15+head:frames+head, head]
        labels = codes[:, -15:, head]
        ce = F.cross_entropy(scores.transpose(1, 2), labels, reduction='none')
        losses.append(ce.mean(1))
    return torch.stack(losses, dim=1).cpu().numpy()


@torch.inference_mode()
def main():
    watchdog = threading.Timer(115, os._exit, args=(124,))
    watchdog.daemon = True
    watchdog.start()
    torch.set_num_threads(2)
    panel = json.loads(Path('configs/ar_dac8_listening.json').read_text())
    store = CodeStore(panel['datasets']['8']['manifest'])
    assert store.fingerprint == panel['datasets']['8']['fingerprint']
    checkpoint = 'runs/ar_pilot_dac8/last.pt'
    model, payload = load_model(checkpoint, device='cuda', dataset_fingerprint=store.fingerprint)
    # One center excerpt per eligible validation source, paired with another source.
    descriptors = [d for d in store.evaluation_descriptors('val', 315)[1::3]
                   if store.groups[d['group']]['frames'] >= 315]
    rng = np.random.default_rng(42)
    rng.shuffle(descriptors)
    all_codes, lengths = store.batch(descriptors, 315)
    assert (lengths == 315).all() and len(descriptors) > 1
    donors = all_codes.roll(1, dims=0)
    losses = {}
    for pos in range(0, len(descriptors), 4):
        codes = all_codes[pos:pos+4].cuda()
        other = donors[pos:pos+4].cuda()
        conditions = {'full': codes}
        for keep in (0, 8, 32, 75, 150):
            cut = 300 - keep
            conditions[f'splice_{keep}'] = torch.cat([other[:, :cut], codes[:, cut:]], dim=1)
            conditions[f'crop_{keep}'] = codes[:, cut:]
        for name, sequence in conditions.items():
            losses.setdefault(name, []).append(target_losses(model, sequence))
    losses = {name: np.concatenate(values) for name, values in losses.items()}
    summary = {}
    bootstrap = rng.integers(len(descriptors), size=(4000, len(descriptors)))
    for name, values in losses.items():
        delta = values - losses['full']
        def stats(per_source):
            lo, hi = np.quantile(per_source[bootstrap].mean(axis=1), [.025, .975])
            return dict(mean=float(per_source.mean()), paired_ci95=[float(lo), float(hi)])
        summary[name] = dict(coarse_ce=float(values[:, 0].mean()),
                             coarse_delta=stats(delta[:, 0]), all_delta=stats(delta.mean(1)))
    out = Path('runs/ar_pilot_dac8/diagnostic_10000/history.json')
    atomic_json(out, dict(checkpoint=checkpoint, step=payload['step'], descriptors=descriptors,
                          donor='previous source in list, wrapping at zero', target_frames=15,
                          full_history_frames=300, results=summary))
    print('Sources', len(descriptors), json.dumps(summary, indent=2))
    watchdog.cancel()


if __name__ == '__main__':
    main()
