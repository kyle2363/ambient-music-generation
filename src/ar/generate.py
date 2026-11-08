from __future__ import annotations

import argparse
import math

import torch

from .audio import audio_summary, code_summary
from .codecs import duration_frames, make_codec, write_wav
from .checkpoint import load_model
from .sampling import sample_codes, validate_sampling


def generate(model, metadata, *, seconds=20., prompt_path=None, prompt_seconds=None,
             temperature=1., top_k=250, top_p=1., seed=42, codec=None, on_step=None):
    frames = duration_frames(seconds, model.config)
    validate_sampling(temperature, top_k, top_p, model.config.vocab_size)
    if prompt_seconds is not None and (not math.isfinite(prompt_seconds) or not 0 <= prompt_seconds <= seconds):
        raise ValueError('Prompt duration must be finite and between zero and total duration')
    if prompt_seconds is not None and prompt_seconds > 0 and not prompt_path:
        raise ValueError('Positive prompt duration requires --prompt audio')
    device = str(next(model.parameters()).device)
    codec = codec or make_codec(metadata['codec'], device=device)
    prompt = None
    if prompt_path and prompt_seconds != 0:
        # Read at most the requested prompt, or total duration plus one frame to
        # detect an overlong untrimmed prompt without loading an entire song.
        read_seconds = prompt_seconds if prompt_seconds is not None else seconds+1/codec.frame_rate
        waveform = codec.load(prompt_path, seconds=read_seconds)
        if waveform.size(-1) > round(seconds*codec.sample_rate):
            raise ValueError('Prompt is longer than total generation duration')
        prompt = codec.encode(waveform)
        if prompt.size(1) > frames:
            raise ValueError('Encoded prompt exceeds the requested duration')
    codes = sample_codes(model, frames, prompt=prompt, temperature=temperature,
                         top_k=top_k, top_p=top_p, seed=seed, on_step=on_step)
    audio = codec.decode(codes, samples=round(seconds*codec.sample_rate))
    return audio, codes


def main():
    parser = argparse.ArgumentParser(description='Generate audio from a strict AR v2 checkpoint')
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--seconds', type=float, default=20)
    parser.add_argument('--prompt')
    parser.add_argument('--prompt-seconds', type=float)
    parser.add_argument('--temperature', type=float, default=1)
    parser.add_argument('--top-k', type=int, default=250)
    parser.add_argument('--top-p', type=float, default=1)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    model, metadata = load_model(args.checkpoint, device=args.device)
    audio, codes = generate(model, metadata, seconds=args.seconds, prompt_path=args.prompt,
                            prompt_seconds=args.prompt_seconds, temperature=args.temperature,
                            top_k=args.top_k, top_p=args.top_p, seed=args.seed)
    rate = metadata['codec']['sample_rate']
    write_wav(args.out, audio, rate)
    import json
    print(json.dumps({'out': args.out, 'sample_rate': rate, 'samples': audio.numel(),
                      'audio': audio_summary(audio), 'codebooks': code_summary(codes)}, indent=2))


if __name__ == '__main__':
    main()
