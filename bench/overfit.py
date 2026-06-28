"""
Phase 6: Overfit test — single-clip sanity check.

Trains on ONE clip until near-zero loss, then validates architecture
correctness via primed greedy generation compared to ground truth,
with KV-cache equivalence check.

Usage:
    .\\.venv\\Scripts\\python.exe bench\\overfit.py
    .\\.venv\\Scripts\\python.exe bench\\overfit.py --single-file data/encoded_cache/abc123_c00.pt
    .\\.venv\\Scripts\\python.exe -m pytest tests/test_overfit.py -s
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from src.model import AudioLM, ModelConfig
from src.dataset import CACHE_DIR
from src.encode import CODEBOOK_SIZE, LM_N_CODEBOOKS


def load_single_flat(file_path: Path | None = None) -> tuple[torch.Tensor, str]:
    """Load a single clip's codes as a parallel-codebook tensor.

    Returns (codes [T, n_q] long, label) where label is the source filename.
    The "flat" name is kept for compatibility — output is now [T, n_q].
    Supports both loose ``*_c*.pt`` files and the binary cache (cache.bin).
    """
    if file_path is not None:
        path = Path(file_path)
        assert path.is_file(), f"not found: {path}"
        codes = torch.load(path, weights_only=True)  # [n_q, T]
        return codes.t().contiguous().long(), path.name

    cache = Path(CACHE_DIR)
    files = sorted(cache.glob("*_c*.pt"))
    if files:
        path = files[0]
        codes = torch.load(path, weights_only=True)  # [n_q, T]
        return codes.t().contiguous().long(), path.name

    # Fall back to binary cache
    bin_path = cache / "cache.bin"
    idx_path = cache / "cache.index.json"
    if not bin_path.is_file():
        raise FileNotFoundError(f"No cache found in {CACHE_DIR}")

    import json, numpy as np
    idx = json.loads(idx_path.read_text())
    n_q = idx["n_q"]
    mem = np.memmap(str(bin_path), dtype=np.int64, mode="r",
                    shape=(idx["frames"], n_q))
    # Pick first clip
    entry = idx["files"][0]
    off, T = entry["offset"], entry["T"]
    clip_arr = np.array(mem[off:off + T])  # [T, n_q]
    label = entry["stem"]
    return torch.from_numpy(clip_arr).long().contiguous(), label


def overfit_train(
    model: AudioLM,
    flat_tokens: torch.Tensor,
    lr: float = 3e-4,
    max_steps: int = 5000,
    target_loss: float = 0.01,
    log_interval: int = 100,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
) -> list[float]:
    """Train on a single [T, n_q] codes tensor until near-zero loss.

    Returns list of per-step losses for logging.
    """
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    tokens = flat_tokens.unsqueeze(0).to(device)    # [1, T, n_q]
    T, n_q = flat_tokens.shape
    pad_token = CODEBOOK_SIZE
    bos_frame = torch.full((1, 1, n_q), pad_token,
                           dtype=tokens.dtype, device=device)

    history: list[float] = []
    model.train()

    for step in range(max_steps):
        # Shifted input: BOS frame + frames 0..T-2; predict frames 0..T-1.
        input_tokens = torch.cat([bos_frame, tokens[:, :-1, :]], dim=1)
        logits = model(input_tokens, cond_codes=tokens)  # [1, T, n_q, vocab]
        loss = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            tokens.reshape(-1),
            ignore_index=pad_token,
            label_smoothing=0.0,
        )

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        history.append(loss.item())

        if step % log_interval == 0 or step == max_steps - 1:
            print(f"  step {step:5d}  loss={loss.item():.6f}")

        if loss.item() < target_loss:
            print(f"  target loss reached at step {step}")
            break

    return history


@torch.no_grad()
def _greedy_codebook_ar(model: AudioLM, h: torch.Tensor,
                        n_q: int) -> torch.Tensor:
    """Sample all n_q codes greedily from one frame's hidden state.

    ``h`` is ``[1, 1, d_model]``, returns ``[1, n_q]`` greedy codes.
    """
    cond = torch.full((1, 1, n_q), 0, dtype=torch.long, device=h.device)
    for k in range(n_q):
        logits = model.ar_heads(h, cond)                # [1, 1, n_q, vocab]
        sampled = logits[:, 0, k].argmax(dim=-1, keepdim=True)  # [1, 1]
        cond[:, 0, k] = sampled.squeeze(-1)
    return cond[:, 0, :]                                 # [1, n_q]


@torch.no_grad()
def primed_greedy_generate(
    model: AudioLM,
    prefix_tokens: torch.Tensor,
    num_generate: int,
    use_cache: bool = True,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
) -> torch.Tensor:
    """Generate ``num_generate`` frames greedily starting from a real prefix.

    prefix_tokens: [T_prefix, n_q] real codes.
    Returns: [num_generate, n_q] argmax-sampled codes.
    """
    model.eval()
    n_q = prefix_tokens.shape[-1]
    prefix = prefix_tokens.unsqueeze(0).to(device)    # [1, T_prefix, n_q]
    bos_frame = torch.full((1, 1, n_q), CODEBOOK_SIZE,
                           dtype=prefix.dtype, device=device)

    if use_cache:
        # Prime cache with BOS + all prefix frames.
        h, past_kvs = model.body_forward(bos_frame, past_kvs=[])
        for t in range(prefix.shape[1]):
            h, past_kvs = model.body_forward(prefix[:, t:t + 1, :],
                                             past_kvs=past_kvs)

        frame = _greedy_codebook_ar(model, h, n_q)
        generated = [frame]

        for _ in range(num_generate - 1):
            next_input = frame.unsqueeze(1)
            h, past_kvs = model.body_forward(next_input, past_kvs=past_kvs)
            frame = _greedy_codebook_ar(model, h, n_q)
            generated.append(frame)

        return torch.cat(generated, dim=0)              # [num_generate, n_q]
    else:
        full = torch.cat([bos_frame, prefix], dim=1)   # [1, 1+T_prefix, n_q]
        generated: list[torch.Tensor] = []
        for _ in range(num_generate):
            h = model.body_forward(full)                # [1, T, d_model]
            h_last = h[:, -1:]
            frame = _greedy_codebook_ar(model, h_last, n_q)
            generated.append(frame)
            full = torch.cat([full, frame.unsqueeze(1)], dim=1)

        return torch.cat(generated, dim=0)              # [num_generate, n_q]


def run_overfit(
    flat_tokens: torch.Tensor,
    clip_label: str,
    prefix_ratio: float = 0.5,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
) -> dict:
    """Run the full overfit test: train, generate, validate.

    Returns a dict with all results for reporting.
    """
    T = flat_tokens.shape[0]
    prefix_len = int(T * prefix_ratio)
    gen_len = T - prefix_len

    print(f"\n{'='*60}")
    print(f"Overfit test: {clip_label}")
    print(f"  Sequence length: {T} frames, n_q={flat_tokens.shape[1]}")
    print(f"  Prefix: {prefix_len} frames   Generate: {gen_len} frames")
    print(f"{'='*60}")

    config = ModelConfig(dropout=0.0)
    model = AudioLM(config).to(device)
    n_params = model.num_params() / 1e6
    print(f"\nModel: {n_params:.1f}M params  (dropout=0.0, label_smooth=0.0, eager)")

    print("\nTraining...")
    t0 = time.perf_counter()
    history = overfit_train(model, flat_tokens, device=device)
    train_dt = time.perf_counter() - t0
    final_loss = history[-1]
    print(f"  Done in {train_dt:.1f}s  final_loss={final_loss:.6f}")

    prefix = flat_tokens[:prefix_len].to(device)
    ground_truth = flat_tokens[prefix_len:].to(device)

    print(f"\nGenerating (use_cache=True, greedy)...")
    t0 = time.perf_counter()
    gen_cached = primed_greedy_generate(
        model, prefix, gen_len, use_cache=True, device=device
    )
    gen_dt_cached = time.perf_counter() - t0

    print(f"Generating (use_cache=False, greedy)...")
    t0 = time.perf_counter()
    gen_uncached = primed_greedy_generate(
        model, prefix, gen_len, use_cache=False, device=device
    )
    gen_dt_uncached = time.perf_counter() - t0

    match_cached = (gen_cached == ground_truth).all(dim=-1).sum().item()
    match_uncached = (gen_uncached == ground_truth).all(dim=-1).sum().item()
    cache_identical = torch.equal(gen_cached, gen_uncached)

    pct_cached = 100.0 * match_cached / gen_len
    pct_uncached = 100.0 * match_uncached / gen_len

    print(f"\nResults ({gen_len} generated frames):")
    print(f"  cached:   {match_cached}/{gen_len} = {pct_cached:.2f}% frames match")
    print(f"  uncached: {match_uncached}/{gen_len} = {pct_uncached:.2f}% frames match")
    print(f"  KV-cache identical: {cache_identical}")

    if not cache_identical:
        mismatch_pos = (gen_cached != gen_uncached).nonzero(as_tuple=True)[0]
        first = mismatch_pos[0].item() if len(mismatch_pos) > 0 else -1
        print(f"  *** KV-cache MISMATCH at position {first} ***")

    passed = final_loss < 0.1 and pct_cached > 90.0 and cache_identical
    print(f"\n  PASS: {passed}")

    return {
        "clip_label": clip_label,
        "seq_len": T,
        "prefix_len": prefix_len,
        "gen_len": gen_len,
        "final_loss": final_loss,
        "train_steps": len(history),
        "match_cached": match_cached,
        "match_uncached": match_uncached,
        "pct_cached": pct_cached,
        "pct_uncached": pct_uncached,
        "cache_identical": cache_identical,
        "passed": passed,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 6: single-clip overfit test")
    parser.add_argument("--single-file", type=str, default=None,
                        help="Path to a specific .pt cache file (default: first in cache)")
    parser.add_argument("--prefix-ratio", type=float, default=0.5,
                        help="Fraction of tokens to use as prefix (default: 0.5)")
    parser.add_argument("--device", type=str,
                        default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", type=str, default=None,
                        help="Optional .wav output path for generating full audio from the trained model")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)

    file_path = Path(args.single_file) if args.single_file else None
    flat_tokens, label = load_single_flat(file_path)

    result = run_overfit(
        flat_tokens, label,
        prefix_ratio=args.prefix_ratio,
        device=args.device,
    )

    if args.output:
        print(f"\nGenerating full audio -> {args.output}")
        from src.generate import generate_audio

        model = AudioLM(ModelConfig(dropout=0.0)).to(args.device)
        overfit_train(model, flat_tokens, device=args.device)
        model.eval()

        wav = generate_audio(model, seconds=10.0, temperature=0, top_p=0, device=args.device)
        from src.encode import save_audio
        save_audio(wav, args.output, sample_rate=24000)
        print(f"  wrote {args.output}")

    sys_exit = 0 if result["passed"] else 1
    import sys
    sys.exit(sys_exit)


if __name__ == "__main__":
    main()
