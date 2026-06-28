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

from .model import AudioLM, ModelConfig, CoarseToFineAudioLM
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
#  Sample helpers
# ============================================================================
def _sample_logits(logits: torch.Tensor, temperature: float,
                   top_k: int, top_p: int) -> torch.Tensor:
    """Sample from a single codebook distribution ``[B, vocab]`` -> ``[B, 1]``."""
    logits = apply_temperature(logits, temperature)
    logits = apply_top_k(logits, top_k)
    logits = apply_top_p(logits, top_p)
    if temperature == 0:
        return logits.argmax(dim=-1, keepdim=True)
    probs = F.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1)


# ============================================================================
#  Sample helper — sample all codes of one frame from a model's AR heads
# ============================================================================
@torch.no_grad()
def _sample_one_frame(
    h: torch.Tensor,
    model: AudioLM,
    n_q: int,
    temperature: float,
    top_k: int,
    top_p: int,
    device: str,
    cond: torch.Tensor | None = None,
) -> torch.Tensor:
    """Sample all ``n_q`` codes of one frame.

    ``h``: ``[1, 1, d_model]``  — hidden state for this frame.
    ``model``: any object with ``.ar_heads(h, cond) -> [B, T, n_q, vocab]``.
    Returns ``[1, n_q]`` sampled codes.
    """
    if cond is None:
        cond = torch.full((1, 1, n_q), 0, dtype=torch.long, device=device)
    for k in range(n_q):
        logits = model.ar_heads(h, cond)
        sampled = _sample_logits(logits[:, 0, k], temperature, top_k, top_p)
        cond[:, 0, k] = sampled.squeeze(-1)
    return cond[:, 0, :]


# ============================================================================
#  Single-model sampling (AudioLM / Phase A)
# ============================================================================
@torch.no_grad()
def _sample_single(
    model: AudioLM,
    n_frames: int,
    n_q: int,
    temperature: float,
    top_k: int,
    top_p: float,
    device: str,
    use_cache: bool,
) -> torch.Tensor:
    bos_frame = torch.full((1, 1, n_q), CODEBOOK_SIZE, dtype=torch.long, device=device)
    generated: list[torch.Tensor] = []

    def _sf(h):
        return _sample_one_frame(h, model, n_q, temperature, top_k, top_p, device)

    if use_cache:
        h, past_kvs = model.body_forward(bos_frame, past_kvs=[])
        frame = _sf(h)
        generated.append(frame)
        for _ in range(n_frames - 1):
            next_input = frame.unsqueeze(1)
            h, past_kvs = model.body_forward(next_input, past_kvs=past_kvs)
            frame = _sf(h)
            generated.append(frame)
        out = torch.stack(generated, dim=1)
        return out[0].t().contiguous()

    full_seq = [bos_frame]
    for _ in range(n_frames):
        full = torch.cat(full_seq, dim=1)
        h = model.body_forward(full)
        frame = _sf(h[:, -1:])
        generated.append(frame)
        full_seq.append(frame.unsqueeze(1))
    out = torch.cat(full_seq[1:], dim=1)
    return out[0].t().contiguous()


# ============================================================================
#  Two-stage sampling (CoarseToFineAudioLM / Phase B)
# ============================================================================
@torch.no_grad()
def _sample_two_stage(
    model: CoarseToFineAudioLM,
    n_frames: int,
    temperature: float,
    top_k: int,
    top_p: float,
    device: str,
    use_cache: bool,
) -> torch.Tensor:
    coarse = model.coarse
    fine = model.fine
    coarse.eval()
    fine.eval()

    dummy = 0

    # ---- Stage 1: coarse (cb0, cb1) ----
    bos_c = torch.full((1, 1, 2), CODEBOOK_SIZE, dtype=torch.long, device=device)
    coarse_codes: list[torch.Tensor] = []
    coarse_hiddens: list[torch.Tensor] = []

    def _sf_coarse(h):
        return _sample_one_frame(h, coarse, 2, temperature, top_k, top_p, device)

    if use_cache:
        h, kvs_c = coarse.body_forward(bos_c, past_kvs=[])
        frame = _sf_coarse(h)
        coarse_codes.append(frame)
        coarse_hiddens.append(h)
        for _ in range(n_frames - 1):
            h, kvs_c = coarse.body_forward(frame.unsqueeze(1), past_kvs=kvs_c)
            frame = _sf_coarse(h)
            coarse_codes.append(frame)
            coarse_hiddens.append(h)
    else:
        full_c = [bos_c]
        for _ in range(n_frames):
            full = torch.cat(full_c, dim=1)
            h = coarse.body_forward(full)
            h_last = h[:, -1:]
            frame = _sf_coarse(h_last)
            coarse_codes.append(frame)
            coarse_hiddens.append(h_last)
            full_c.append(frame.unsqueeze(1))

    coarse_out = torch.stack(coarse_codes, dim=1)          # [1, n_frames, 2]
    coarse_hidden_all = torch.cat(coarse_hiddens, dim=1)   # [1, n_frames, d]

    # ---- Stage 2: fine (cb2, cb3) ----
    bos_f = torch.full((1, 1, 2), CODEBOOK_SIZE, dtype=torch.long, device=device)
    fine_codes: list[torch.Tensor] = []

    def _sf_fine(h):
        return _sample_one_frame(h, fine, 2, temperature, top_k, top_p, device)

    if use_cache:
        prefix_kvs = fine.prime_prefix(coarse_hidden_all)
        h, kvs_f = fine.body_forward(bos_f, past_kvs=prefix_kvs)
        frame = _sf_fine(h)
        fine_codes.append(frame)
        for _ in range(n_frames - 1):
            h, kvs_f = fine.body_forward(frame.unsqueeze(1), past_kvs=kvs_f)
            frame = _sf_fine(h)
            fine_codes.append(frame)
    else:
        full_f = [bos_f]
        for _ in range(n_frames):
            full = torch.cat(full_f, dim=1)
            h = fine.body_forward(full, coarse_hidden=coarse_hidden_all)
            h_last = h[:, -1:]
            frame = _sf_fine(h_last)
            fine_codes.append(frame)
            full_f.append(frame.unsqueeze(1))

    fine_out = torch.stack(fine_codes, dim=1)              # [1, n_frames, 2]

    # Interleave: [cb0, cb1, cb2, cb3] per frame
    out = torch.cat([coarse_out, fine_out], dim=2)         # [1, n_frames, 4]
    return out[0].t().contiguous()                         # [4, n_frames]


# ============================================================================
#  Sample a sequence (dispatches to single or two-stage)
# ============================================================================
@torch.no_grad()
def sample(
    model: AudioLM | CoarseToFineAudioLM,
    n_frames: int,
    n_q: int = LM_N_CODEBOOKS,
    temperature: float = 1.0,
    top_k: int = 0,
    top_p: float = 0.9,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
    use_cache: bool = True,
) -> torch.Tensor:
    """Generate ``n_frames`` frames.

    Supports both ``AudioLM`` (single model) and ``CoarseToFineAudioLM``
    (two-stage).  Returns a ``[n_q, n_frames]`` long tensor.
    """
    if isinstance(model, CoarseToFineAudioLM):
        assert n_q == 4, "CoarseToFineAudioLM only supports n_q=4"
        return _sample_two_stage(
            model, n_frames, temperature, top_k, top_p, device, use_cache,
        )
    return _sample_single(
        model, n_frames, n_q, temperature, top_k, top_p, device, use_cache,
    )


# ============================================================================
#  Generate audio (codes → waveform)
# ============================================================================
def generate_audio(
    model: AudioLM | CoarseToFineAudioLM,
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
    if "coarse" in ckpt:
        from .model import CoarseToFineAudioLM
        model = CoarseToFineAudioLM().to(args.device)
        model.coarse.load_state_dict(ckpt["coarse"])
        if args.use_ema and "ema_model" in ckpt:
            model.coarse.load_state_dict(ckpt["ema_model"]["coarse"])
            model.fine.load_state_dict(ckpt["ema_model"]["fine"])
            print("using EMA weights (two-stage)")
        else:
            model.fine.load_state_dict(ckpt["fine"])
        model.eval()
    else:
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
