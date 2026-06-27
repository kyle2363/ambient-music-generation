"""
generate.py — Phase 2: Sampling from the trained audio LM.

============================================================================
  HOW TO USE THIS FILE
============================================================================
This is a SKELETON. Every function body is a `raise NotImplementedError`
followed by a detailed IMPLEMENTATION GUIDE in a triple-quoted block.
Read the guide, delete the `raise` line, and write your own code where the
guide says "YOUR CODE HERE".

Goal: generate new audio by autoregressively sampling from the trained
AudioLM, then converting the predicted codes back into a waveform via
EnCodec decoding.

Pipeline:
    BOS token -> LM sample next token -> append -> repeat
              -> unflatten -> revert_delay_pattern -> EnCodec decode -> .wav

Run generation:
    .\\.venv\\Scripts\\python.exe -m src.generate --checkpoint checkpoints/lm_step50000.pt --out out.wav --seconds 10

============================================================================
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F

from .model import AudioLM, ModelConfig
from .encode import CODEBOOK_SIZE, LM_N_CODEBOOKS, FRAME_RATE, decode_audio, save_audio


# ============================================================================
#  Sampling helpers
# ============================================================================
def apply_temperature(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    """Scale logits by temperature. temperature < 1 = sharper, > 1 = flatter.

    ------------------------------------------------------------------
    IMPLEMENTATION GUIDE
    ------------------------------------------------------------------
    1. if temperature == 0: return logits (greedy; caller handles argmax)
    2. return logits / temperature
    """
    if temperature == 0: return logits
    return logits / temperature


def apply_top_k(logits: torch.Tensor, top_k: int) -> torch.Tensor:
    """Keep only the top_k highest-probability tokens; set the rest to -inf.

    ------------------------------------------------------------------
    IMPLEMENTATION GUIDE
    ------------------------------------------------------------------
    1. if top_k <= 0: return logits  (disabled)
    2. k = min(top_k, logits.size(-1))
    3. top_values, _ = torch.topk(logits, k)
    4. threshold = top_values[..., -1:]              # [B, 1]
    5. logits = torch.where(logits < threshold, torch.full_like(logits, float('-inf')), logits)
    6. return logits
    """
    if top_k <= 0: return logits
    k = min(top_k, logits.size(-1))
    top_values, _ = torch.topk(logits, k)
    threshold = top_values[..., -1:] 
    logits = torch.where(logits < threshold, torch.full_like(logits, float('-inf')), logits)
    return logits


def apply_top_p(logits: torch.Tensor, top_p: float) -> torch.Tensor:
    """Nucleus sampling: keep tokens whose cumulative prob <= top_p.

    ------------------------------------------------------------------
    IMPLEMENTATION GUIDE
    ------------------------------------------------------------------
    1. if top_p >= 1.0: return logits  (disabled)
    2. probs = F.softmax(logits, dim=-1)
    3. sorted_probs, sorted_indices = torch.sort(probs, descending=True)
    4. cumulative = torch.cumsum(sorted_probs, dim=-1)
    5. mask = cumulative <= top_p
       mask[..., 0] = True   # always keep at least one token
    6. Remove tokens NOT in the nucleus:
       sorted_logits_to_remove = ~mask
       indices_to_remove = sorted_logits_to_remove.scatter(
           -1, sorted_indices, sorted_logits_to_remove)
       logits = logits.masked_fill(indices_to_remove, float('-inf'))
    7. return logits

    top_p=0.9 is a good default for audio — keeps the high-prob tokens
    while allowing occasional variety.
    """
    if top_p >= 1.0: return logits
    probs = F.softmax(logits, dim=-1)
    sorted_probs, sorted_indices = torch.sort(probs, descending=True)
    cumulative = torch.cumsum(sorted_probs, dim=-1)
    mask = cumulative <= top_p
    mask[..., 0] = True
    sorted_logits_to_remove = ~mask
    indices_to_remove = sorted_logits_to_remove.scatter(
        -1, sorted_indices, sorted_logits_to_remove)
    logits = logits.masked_fill(indices_to_remove, float('-inf'))
    return logits



# ============================================================================
#  Sample a sequence from the model (parallel codebook head)
# ============================================================================
@torch.no_grad()
def _sample_frame(
    logits: torch.Tensor,    # [B, n_q, vocab]
    temperature: float,
    top_k: int,
    top_p: float,
) -> torch.Tensor:
    """For each codebook, sample one code from its logits row. Returns [B, n_q]."""
    B, n_q, V = logits.shape
    flat = logits.reshape(B * n_q, V)
    flat = apply_temperature(flat, temperature)
    flat = apply_top_k(flat, top_k)
    flat = apply_top_p(flat, top_p)
    if temperature == 0:
        sampled = flat.argmax(dim=-1, keepdim=True)
    else:
        probs = F.softmax(flat, dim=-1)
        sampled = torch.multinomial(probs, num_samples=1)
    return sampled.reshape(B, n_q)


@torch.no_grad()
def sample(
    model: AudioLM,
    n_frames: int,
    n_q: int = LM_N_CODEBOOKS,
    temperature: float = 1.0,
    top_k: int = 0,
    top_p: float = 0.9,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
    use_cache: bool = True,
) -> torch.Tensor:
    """Generate ``n_frames`` parallel-codebook codes.

    Returns a [n_q, n_frames] long tensor — ready for decode_audio.
    """
    model.eval()
    bos_frame = torch.full((1, 1, n_q), CODEBOOK_SIZE, dtype=torch.long, device=device)

    if use_cache:
        logits, past_kvs = model(bos_frame, past_kvs=[])      # [1, 1, n_q, vocab]
        next_codes = _sample_frame(logits[:, -1], temperature, top_k, top_p)  # [1, n_q]
        generated = [next_codes]

        for _ in range(n_frames - 1):
            next_input = next_codes.unsqueeze(1)               # [1, 1, n_q]
            logits, past_kvs = model(next_input, past_kvs=past_kvs)
            next_codes = _sample_frame(logits[:, -1], temperature, top_k, top_p)
            generated.append(next_codes)

        out = torch.stack(generated, dim=1)                    # [1, n_frames, n_q]
        return out[0].t().contiguous()                         # [n_q, n_frames]

    # Non-cached path: recompute the whole prefix every step.
    seq = [bos_frame]
    for _ in range(n_frames):
        full = torch.cat(seq, dim=1)                          # [1, t+1, n_q]
        logits = model(full)                                  # [1, t+1, n_q, vocab]
        next_codes = _sample_frame(logits[:, -1], temperature, top_k, top_p)
        seq.append(next_codes.unsqueeze(1))

    out = torch.cat(seq[1:], dim=1)                           # [1, n_frames, n_q]
    return out[0].t().contiguous()                            # [n_q, n_frames]


# ============================================================================
#  Generate audio (codes → waveform)
# ============================================================================
def generate_audio(
    model: AudioLM,
    seconds: float = 10.0,
    n_q: int = LM_N_CODEBOOKS,
    temperature: float = 1.0,
    top_k: int = 0,
    top_p: float = 0.9,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
    use_cache: bool = True,
) -> torch.Tensor:
    n_frames = int(seconds * FRAME_RATE)
    codes = sample(
        model, n_frames, n_q=n_q, temperature=temperature,
        top_k=top_k, top_p=top_p, device=device, use_cache=use_cache,
    )  # [n_q, n_frames]
    codes = codes.unsqueeze(0).clamp(0, CODEBOOK_SIZE - 1)   # [1, n_q, n_frames]
    wav = decode_audio(codes, sample_rate=24000, device=device)
    return wav



# ============================================================================
#  CLI
# ============================================================================
def _cli() -> None:
    """CLI: load a checkpoint and generate audio.

    Run:  python -m src.generate --checkpoint checkpoints/lm_step50000.pt
          --out generated.wav --seconds 10 --temperature 1.0 --top_p 0.9

    ------------------------------------------------------------------
    IMPLEMENTATION GUIDE
    ------------------------------------------------------------------
    1. import argparse
    2. parser:
       --checkpoint (required)   path to .pt checkpoint
       --out (default "generated.wav")
       --seconds (default 10.0)
       --temperature (default 1.0)
       --top_k (default 0 = disabled)
       --top_p (default 0.9)
       --device (default "cuda if available else cpu")
       --seed (optional, for reproducibility)
    3. Load checkpoint:
         ckpt = torch.load(args.checkpoint, map_location=args.device)
         config = ckpt["config"]   # ModelConfig
         model = AudioLM(config).to(args.device)
         model.load_state_dict(ckpt["model"])
         model.eval()
    4. if args.seed: torch.manual_seed(args.seed)
    5. wav = generate_audio(model, seconds=args.seconds, temperature=...,
                            top_k=..., top_p=..., device=args.device)
    6. save_audio(wav, args.out, sample_rate=24000)
    7. print(f"wrote {args.out}  ({wav.shape[-1]} samples)")
    """
    import argparse

    parser = argparse.ArgumentParser(description="Generate audio from trained AudioLM")
    parser.add_argument("--checkpoint", required=True, type=str)
    parser.add_argument("--out", type=str, default="generated.wav")
    parser.add_argument("--seconds", type=float, default=10.0)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top_k", type=int, default=0)
    parser.add_argument("--top_p", type=float, default=0.9)
    parser.add_argument("--device", type=str,
                        default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--use_ema", action="store_true",
                        help="Use EMA weights if available in checkpoint")
    args = parser.parse_args()

    ckpt = torch.load(args.checkpoint, map_location=args.device)
    config = ckpt["config"]
    model_weight_key = "model"
    if args.use_ema and "ema_model" in ckpt:
        model_weight_key = "ema_model"
        print("using EMA weights")
    model = AudioLM(config).to(args.device)
    model.load_state_dict(ckpt[model_weight_key])
    model.eval()

    if args.seed is not None:
        torch.manual_seed(args.seed)

    wav = generate_audio(model, seconds=args.seconds, temperature=args.temperature,
                         top_k=args.top_k, top_p=args.top_p, device=args.device)
    save_audio(wav, args.out, sample_rate=24000)
    print(f"wrote {args.out}  ({wav.shape[-1]} samples)")


if __name__ == "__main__":
    _cli()
