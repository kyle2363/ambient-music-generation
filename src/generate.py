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
from .delay_pattern import revert_delay_pattern, unflatten_delayed
from .encode import CODEBOOK_SIZE, LM_N_CODEBOOKS, decode_audio, save_audio
from .dataset import LM_BANDWIDTH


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
#  Sample a sequence from the model
# ============================================================================
@torch.no_grad()
def sample(
    model: AudioLM,
    n_tokens: int,
    n_q: int = LM_N_CODEBOOKS,
    temperature: float = 1.0,
    top_k: int = 0,
    top_p: float = 0.9,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
) -> torch.Tensor:
    """Autoregressively sample a flat token sequence from the model.

    Parameters
    ----------
    model : AudioLM
        The trained (or partially trained) model, in eval mode.
    n_tokens : int
        Number of flat tokens to generate. For 10s @ n_q=4:
        T_frames = 10 * 75 = 750, T' = 750 + 3 = 753, flat = 753 * 4 = 3012.
        Pass n_tokens = T_frames * n_q (approximately).
    n_q : int
        Number of codebooks (4 for the LM).
    temperature, top_k, top_p : sampling controls.
    device : str

    Returns
    -------
    flat : torch.Tensor  shape [n_tokens]  dtype long
        The generated flat token sequence.

    ------------------------------------------------------------------
    IMPLEMENTATION GUIDE
    ------------------------------------------------------------------
    1. model.eval()
       bos = CODEBOOK_SIZE   # the special BOS/PAD token id
       tokens = torch.tensor([[bos]], dtype=torch.long, device=device)  # [1, 1]

    2. for _ in range(n_tokens):
         logits = model(tokens)                  # [1, T, vocab]
         next_logits = logits[:, -1, :]          # [1, vocab]  (last position)
         next_logits = apply_temperature(next_logits, temperature)
         next_logits = apply_top_k(next_logits, top_k)
         next_logits = apply_top_p(next_logits, top_p)
         if temperature == 0:
             next_token = next_logits.argmax(dim=-1, keepdim=True)   # greedy
         else:
             probs = F.softmax(next_logits, dim=-1)
             next_token = torch.multinomial(probs, num_samples=1)    # [1, 1]
         tokens = torch.cat([tokens, next_token], dim=1)            # [1, T+1]

    3. Return tokens[0, 1:]   # drop the BOS, keep the generated tokens [n_tokens]

    Notes:
    - This is O(n_tokens^2) because we re-run the full forward each step.
      For a 3000-token sequence this is fine on a 5080. For longer clips,
      use KV-cache (an optimization for later).
    - torch.no_grad() is applied via the decorator — we never train here.
    - Sampling is stochastic; set torch.manual_seed(seed) for reproducibility.
    """
    model.eval()
    bos = CODEBOOK_SIZE   # the special BOS/PAD token id
    tokens = torch.tensor([[bos]], dtype=torch.long, device=device)  # [1, 1]

    for _ in range(n_tokens):
        logits = model(tokens)                  # [1, T, vocab]
        next_logits = logits[:, -1, :]          # [1, vocab]  (last position)
        next_logits = apply_temperature(next_logits, temperature)
        next_logits = apply_top_k(next_logits, top_k)
        next_logits = apply_top_p(next_logits, top_p)
        if temperature == 0:
            next_token = next_logits.argmax(dim=-1, keepdim=True)   # greedy
        else:
            probs = F.softmax(next_logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)    # [1, 1]
        tokens = torch.cat([tokens, next_token], dim=1)            # [1, T+1]

    return tokens[0, 1:]                                           # drop BOS, [n_tokens]


# ============================================================================
#  Generate audio (codes -> waveform)
# ============================================================================
def generate_audio(
    model: AudioLM,
    seconds: float = 10.0,
    n_q: int = LM_N_CODEBOOKS,
    temperature: float = 1.0,
    top_k: int = 0,
    top_p: float = 0.9,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
) -> torch.Tensor:
    """Full generation pipeline: sample codes -> decode to waveform.

    Parameters
    ----------
    model : AudioLM (eval mode)
    seconds : desired output length in seconds
    n_q : number of codebooks
    temperature, top_k, top_p : sampling controls
    device : str

    Returns
    -------
    wav : torch.Tensor  shape [1, T]  float32 in [-1, 1]

    ------------------------------------------------------------------
    IMPLEMENTATION GUIDE
    ------------------------------------------------------------------
    1. frame_rate = 75   # EnCodec 24kHz stride 320 -> 75 Hz
    2. n_frames = int(seconds * frame_rate)
    3. n_tokens = n_frames * n_q    # flat length (approx; delay adds n_q-1 but
       the LM generates one token per position; calibrate to match the
       flatten strategy you used in delay_pattern.py)
       Actually: with Strategy A (interleave, T' * n_q tokens), the LM
       generates n_frames * n_q tokens to fill n_frames columns of n_q rows.
    4. flat = sample(model, n_tokens, n_q, temperature, top_k, top_p, device)
    5. delayed = unflatten_delayed(flat, n_q)         # [n_q, T']
    6. codes = revert_delay_pattern(delayed, n_frames) # [n_q, n_frames]
    7. codes = codes.unsqueeze(0)                      # [1, n_q, n_frames]
    8. wav = decode_audio(codes, sample_rate=24000, device=device)
    9. Return wav

    If the generated audio is silence or noise, the model is undertrained.
    With ~50k steps you should hear something musical. With fewer steps
    you'll get rhythmic noise. Keep training and re-generate.
    """
    frame_rate = 75
    n_frames = int(seconds * frame_rate)
    n_tokens = (n_frames + n_q - 1) * n_q
    flat = sample(model, n_tokens, n_q, temperature, top_k, top_p, device)
    delayed = unflatten_delayed(flat, n_q) 
    codes = revert_delay_pattern(delayed, n_frames)
    codes = codes.unsqueeze(0)       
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
    args = parser.parse_args()

    ckpt = torch.load(args.checkpoint, map_location=args.device)
    config = ckpt["config"]
    model = AudioLM(config).to(args.device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    if args.seed is not None:
        torch.manual_seed(args.seed)

    wav = generate_audio(model, seconds=args.seconds, temperature=args.temperature,
                         top_k=args.top_k, top_p=args.top_p, device=args.device)
    save_audio(wav, args.out, sample_rate=24000)
    print(f"wrote {args.out}  ({wav.shape[-1]} samples)")


if __name__ == "__main__":
    _cli()
