"""Sample audio from a latent-diffusion checkpoint (EMA weights): unconditional
windows, continuations of fixed validation windows (the first --prompt-seconds
are the real song, kept exactly), and long pieces made by sliding the window
forward (--long N --long-seconds S; each window keeps the last --context-seconds
as its clean prefix). Decodes with the frozen VAE in overlapping chunks.

    .venv-ar/Scripts/python.exe -m src.ld.generate --checkpoint runs/ld_v1_small/last.pt --device cuda
    .venv-ar/Scripts/python.exe -m src.ld.generate --checkpoint runs/ld_v1_base/last.pt --device cuda --count 0 --prompts 0 --long 4 --long-seconds 180
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from .data import LatentStore
from .flow import sample, sample_long
from .train import model_from_checkpoint

DECODE_CHUNK, DECODE_CONTEXT = 512, 32


def decode_chunked(vae, latents, chunk=DECODE_CHUNK, context=DECODE_CONTEXT):
    """[frames, dim] -> [channels, frames*hop]. Each chunk is decoded with up to
    `context` neighbouring latents on both sides, whose audio is dropped."""
    hop, total, parts = vae.hop_length, latents.size(0), []
    for start in range(0, total, chunk):
        stop = min(total, start+chunk)
        left, right = max(0, start-context), min(total, stop+context)
        audio = vae.decode(latents[left:right])
        parts.append(audio[:, (start-left)*hop:(stop-left)*hop])
    return torch.cat(parts, 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--out')
    parser.add_argument('--count', type=int, default=4, help='unconditional samples')
    parser.add_argument('--prompts', type=int, default=4, help='continuations of validation windows')
    parser.add_argument('--prompt-seconds', type=float, default=8)
    parser.add_argument('--long', type=int, default=0, help='long sliding-window pieces')
    parser.add_argument('--long-seconds', type=float, default=180)
    parser.add_argument('--context-seconds', type=float, default=10)
    parser.add_argument('--steps', type=int, default=50)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--vae-dir')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    device = torch.device(args.device)
    model, payload, cfg = model_from_checkpoint(args.checkpoint, device)
    step = payload['step']
    corpus_fingerprint = payload['dataset_fingerprint']
    del payload
    store = LatentStore(cfg.manifest)
    if store.fingerprint != corpus_fingerprint:
        raise ValueError('Latent corpus differs from the one used to train this checkpoint')
    rate = store.manifest['frame_rate']
    out = Path(args.out or Path(args.checkpoint).parent/f'samples_{step:06d}')
    out.mkdir(parents=True, exist_ok=True)
    gen = torch.Generator().manual_seed(args.seed)
    dtype = torch.bfloat16 if device.type == 'cuda' else None
    results = []
    if args.count:
        x = sample(model, cfg.frames, batch=args.count, steps=args.steps, generator=gen, device=device, dtype=dtype)
        results += [(f'uncond_{i:02d}', x[i], None) for i in range(args.count)]
    p = round(args.prompt_seconds*rate)
    for i, (group, start) in enumerate(store.eval_windows('val', cfg.frames, args.prompts)):
        real = store.window(group, start, cfg.frames)
        x = sample(model, cfg.frames, steps=args.steps, prefix=real[None, :p], generator=gen, device=device,
                   dtype=dtype)
        results.append((f'prompt_{i:02d}', x[0], group))
        results.append((f'prompt_{i:02d}_real', real.to(device), group))
    if args.long:
        context = round(args.context_seconds*rate)
        if context > cfg.frames*cfg.prefix_max_fraction:
            raise SystemExit(f'--context-seconds exceeds the longest prefix seen in training '
                             f'({cfg.frames*cfg.prefix_max_fraction/rate:.1f} s)')
        for i in range(args.long):
            x = sample_long(model, cfg.frames, round(args.long_seconds*rate), context=context, steps=args.steps,
                            generator=gen, device=device, dtype=dtype)
            results.append((f'long_{i:02d}', x[0], None))
            print(f'Generated long piece {i+1}/{args.long}', flush=True)
    from .vae import OobleckVAE
    vae = OobleckVAE(args.vae_dir, device=args.device)
    index = []
    for name, latents, group in results:
        audio = decode_chunked(vae, store.unscale(latents.float()).cpu())
        peak = float(audio.abs().max())
        sf.write(out/f'{name}.wav', (audio/max(1., peak)).T.numpy(), vae.sample_rate, subtype='PCM_16')
        if not name.endswith('_real'):                     # scaled latents for src.ld.memorisation
            np.save(out/f'{name}.npy', latents.float().cpu().numpy().astype(np.float16))
        index.append({'file': f'{name}.wav', 'group': group, 'peak': round(peak, 3)})
    (out/'index.json').write_text(json.dumps({'checkpoint': str(args.checkpoint), 'step': step,
                                              'steps': args.steps, 'prompt_seconds': args.prompt_seconds,
                                              'long_seconds': args.long_seconds if args.long else None,
                                              'context_seconds': args.context_seconds if args.long else None,
                                              'files': index}, indent=2), encoding='utf-8')
    print(f'Wrote {len(index)} files to {out}')


if __name__ == '__main__':
    main()
