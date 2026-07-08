"""
Phase 6: Overfit test — single-clip and multi-clip sanity checks.

Trains on one or more clips until near-zero loss, then validates
architecture correctness via primed greedy generation with KV-cache
equivalence check.

Usage:
    .\\.venv\\Scripts\\python.exe bench\\overfit.py
    .\\.venv\\Scripts\\python.exe bench\\overfit.py --n-clips 5
    .\\.venv\\Scripts\\python.exe bench\\overfit.py --single-file <path>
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
from src.delay_pattern import build_delay_input, flat_to_codes
from src.encode import CODEBOOK_SIZE, LM_N_CODEBOOKS


def load_single_flat(file_path: Path | None = None) -> tuple[torch.Tensor, str]:
    """Load a single song's codes from the binary cache.

    Returns (codes [T, n_q] long, label).
    """
    if file_path is not None:
        path = Path(file_path)
        assert path.is_file(), f"not found: {path}"
        codes = torch.load(path, weights_only=True)
        return codes.t().contiguous().long(), path.name

    cache = Path(CACHE_DIR)
    bin_path = cache / "cache.bin"
    idx_path = cache / "cache.index.json"
    if not bin_path.is_file():
        raise FileNotFoundError(f"No cache found in {CACHE_DIR}")

    import json
    import numpy as np

    idx = json.loads(idx_path.read_text())
    n_q = idx["n_q"]
    entries = idx.get("songs", idx.get("files", []))
    if not entries:
        raise ValueError("cache index is empty")

    entry = entries[0]
    off, T = int(entry["offset"]), int(entry["T"])
    np_dtype = np.dtype(idx.get("dtype", "int16"))
    mem = np.memmap(str(bin_path), dtype=np_dtype, mode="r",
                    shape=(idx["frames"], n_q))
    arr = np.array(mem[off:off + T])
    label = entry.get("stem", "clip_00")
    return torch.from_numpy(arr).long().contiguous(), label


def load_n_clips(n: int = 5) -> list[tuple[torch.Tensor, str]]:
    """Load *n* songs from the binary cache, one tensor each."""
    cache = Path(CACHE_DIR)
    bin_path = cache / "cache.bin"
    idx_path = cache / "cache.index.json"
    if not bin_path.is_file():
        raise FileNotFoundError(f"No cache found in {CACHE_DIR}")

    import json
    import numpy as np

    idx = json.loads(idx_path.read_text())
    n_q = idx["n_q"]
    entries = idx.get("songs", idx.get("files", []))
    if not entries:
        raise ValueError("cache index is empty")

    np_dtype = np.dtype(idx.get("dtype", "int16"))
    mem = np.memmap(str(bin_path), dtype=np_dtype, mode="r",
                    shape=(idx["frames"], n_q))

    results = []
    for i, entry in enumerate(entries[:n]):
        off, T = int(entry["offset"]), int(entry["T"])
        arr = np.array(mem[off:off + T])
        label = entry.get("stem", f"clip_{i:02d}")
        t = torch.from_numpy(arr).long().contiguous()
        results.append((t, label))
    return results


def overfit_train(
    model: AudioLM,
    flat_tokens: torch.Tensor,
    lr: float = 3e-4,
    max_steps: int = 5000,
    target_loss: float = 0.01,
    log_interval: int = 100,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
) -> list[float]:
    """Train on a single [T, n_q] codes tensor using delay-pattern CE loss.

    Returns list of per-step losses for logging.
    """
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    tokens = flat_tokens.unsqueeze(0).to(device)  # [1, T, n_q]
    pad_token = CODEBOOK_SIZE

    flat_inp = build_delay_input(tokens.permute(0, 2, 1), pad_token)  # [1, T_flat]
    flat_tgt = flat_inp.clone()

    history: list[float] = []
    model.train()

    for step in range(max_steps):
        logits = model(flat_inp[:, :-1])  # [1, T_flat-1, vocab]
        tgt = flat_tgt[:, 1:]             # [1, T_flat-1]
        loss = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            tgt.reshape(-1),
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


def overfit_train_multi(
    model: AudioLM,
    clips: list[torch.Tensor],
    lr: float = 3e-4,
    max_steps: int = 5000,
    target_loss: float = 0.01,
    log_interval: int = 100,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
) -> list[float]:
    """Train on a batch of multiple clips.
    Each step samples one clip randomly.
    """
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    n_clips = len(clips)
    pad_token = CODEBOOK_SIZE

    history: list[float] = []
    model.train()

    for step in range(max_steps):
        idx = torch.randint(0, n_clips, (1,)).item()
        t = clips[idx]
        codes = t.unsqueeze(0).to(device)          # [1, T, n_q]
        flat_inp = build_delay_input(codes.permute(0, 2, 1), pad_token)
        flat_tgt = flat_inp.clone()

        logits = model(flat_inp[:, :-1])
        tgt = flat_tgt[:, 1:]
        loss = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            tgt.reshape(-1),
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
def _delay_greedy_generate(
    model: AudioLM,
    context_flat: torch.Tensor,
    n_generate_tokens: int,
    n_q: int,
    use_cache: bool = True,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
) -> torch.Tensor:
    """Greedy generation on the delay-pattern flat token stream.

    Args:
        context_flat: [1, T_ctx] — initial flat token context.
        n_generate_tokens: number of additional flat tokens to generate.
        n_q: number of codebooks (for revert at the end).

    Returns:
        generated_flat: [1, T_ctx + n_generate_tokens] — full flat sequence.
    """
    model.eval()

    if use_cache:
        h, past_kvs = model.body_forward(context_flat, past_kvs=[])
        generated = []
        for _ in range(n_generate_tokens):
            logits = model.lm_head(h[:, -1:])  # [1, 1, vocab]
            token = logits[:, 0].argmax(dim=-1, keepdim=True)  # [1, 1]
            generated.append(token)
            h, past_kvs = model.body_forward(token, past_kvs=past_kvs)
        gen_tensor = torch.cat(generated, dim=1)
        return torch.cat([context_flat, gen_tensor], dim=1)
    else:
        ctx = context_flat
        for _ in range(n_generate_tokens):
            h = model.body_forward(ctx)
            logits = model.lm_head(h[:, -1:])
            token = logits[:, 0].argmax(dim=-1, keepdim=True)
            ctx = torch.cat([ctx, token], dim=1)
        return ctx


@torch.no_grad()
def primed_greedy_generate(
    model: AudioLM,
    prefix_tokens: torch.Tensor,
    num_generate: int,
    use_cache: bool = True,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
) -> torch.Tensor:
    """Generate ``num_generate`` frames greedily starting from a real prefix.

    Uses delay-pattern sampling.
    prefix_tokens: [T_prefix, n_q] real codes.
    Returns: [num_generate, n_q] argmax-sampled codes.
    """
    n_q = prefix_tokens.shape[-1]
    T_prefix = prefix_tokens.shape[0]

    # Build delay-pattern for the prefix
    prefix_codes = prefix_tokens.unsqueeze(0).permute(0, 2, 1).to(device)  # [1, n_q, T]
    prefix_flat = build_delay_input(prefix_codes, CODEBOOK_SIZE)            # [1, T_flat_prefix]

    # Total flat tokens needed for prefix + generation
    T_total = T_prefix + num_generate
    T_delayed = T_total + n_q - 1
    total_flat_tokens = T_delayed * n_q

    # Generate the remaining flat tokens
    n_extra = total_flat_tokens - prefix_flat.size(1)
    full_flat = _delay_greedy_generate(model, prefix_flat, n_extra, n_q, use_cache, device)

    # Revert to parallel codes
    codes = flat_to_codes(full_flat, n_q, T_total)  # [1, n_q, T_total]
    codes = codes[0].t().contiguous()                # [T_total, n_q]

    # Return only the newly generated part
    return codes[T_prefix:]  # [num_generate, n_q]


def run_overfit(
    flat_tokens: torch.Tensor,
    clip_label: str,
    prefix_ratio: float = 0.5,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
) -> dict:
    """Run the full overfit test on a single clip."""
    T = flat_tokens.shape[0]
    prefix_len = int(T * prefix_ratio)
    gen_len = T - prefix_len

    print(f"\n{'='*60}")
    print(f"Overfit test: {clip_label}")
    print(f"  Sequence length: {T} frames, n_q={flat_tokens.shape[1]}")
    print(f"  Prefix: {prefix_len} frames   Generate: {gen_len} frames")
    print(f"{'='*60}")

    config = ModelConfig.small()
    config.dropout = 0.0
    config.max_seq_len = 4096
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

    passed = final_loss < 0.1 and pct_cached > 70.0 and cache_identical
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


def run_overfit_multi(
    clips: list[tuple[torch.Tensor, str]],
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
) -> dict:
    """Train on multiple clips (randomly sampled each step)."""
    print(f"\n{'='*60}")
    print(f"Multi-clip overfit test: {len(clips)} clips")
    for _, label in clips:
        print(f"  - {label}")
    print(f"{'='*60}")

    config = ModelConfig.small()
    config.dropout = 0.0
    config.max_seq_len = 4096
    model = AudioLM(config).to(device)
    n_params = model.num_params() / 1e6
    print(f"\nModel: {n_params:.1f}M params")

    tensors = [c[0][:config.max_seq_len // 4] for c in clips]
    print("\nTraining...")
    t0 = time.perf_counter()
    history = overfit_train_multi(model, tensors, device=device)
    train_dt = time.perf_counter() - t0
    final_loss = history[-1]
    print(f"  Done in {train_dt:.1f}s  final_loss={final_loss:.6f}")

    flat_tokens = tensors[0]
    T = flat_tokens.shape[0]
    prefix_len = int(T * 0.5)
    gen_len = T - prefix_len
    prefix = flat_tokens[:prefix_len].to(device)
    ground_truth = flat_tokens[prefix_len:].to(device)

    gen_cached = primed_greedy_generate(
        model, prefix, gen_len, use_cache=True, device=device
    )
    gen_uncached = primed_greedy_generate(
        model, prefix, gen_len, use_cache=False, device=device
    )
    cache_identical = torch.equal(gen_cached, gen_uncached)
    match_cached = (gen_cached == ground_truth).all(dim=-1).sum().item()
    pct_cached = 100.0 * match_cached / gen_len

    passed = final_loss < 0.1 and pct_cached > 70.0 and cache_identical
    print(f"  Final loss: {final_loss:.6f}, cached match: {pct_cached:.1f}%, "
          f"KV-cache identical: {cache_identical}")
    print(f"\n  PASS: {passed}")

    return {
        "n_clips": len(clips),
        "final_loss": final_loss,
        "pct_cached": pct_cached,
        "cache_identical": cache_identical,
        "passed": passed,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 6: single-clip or multi-clip overfit test")
    parser.add_argument("--single-file", type=str, default=None)
    parser.add_argument("--n-clips", type=int, default=1)
    parser.add_argument("--prefix-ratio", type=float, default=0.5)
    parser.add_argument("--device", type=str,
                        default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)

    if args.n_clips > 1:
        clips = load_n_clips(args.n_clips)
        result = run_overfit_multi(clips, device=args.device)
    else:
        file_path = Path(args.single_file) if args.single_file else None
        flat_tokens, label = load_single_flat(file_path)
        result = run_overfit(
            flat_tokens, label,
            prefix_ratio=args.prefix_ratio,
            device=args.device,
        )

    if args.output:
        from src.generate import generate_audio
        from src.encode import save_audio

        cfg = ModelConfig.small()
        cfg.max_seq_len = 4096
        model = AudioLM(cfg).to(args.device)
        if args.n_clips > 1:
            tensors = [c[0][:cfg.max_seq_len // 4] for c in clips]
            overfit_train_multi(model, tensors, device=args.device)
        else:
            overfit_train(model, flat_tokens[:cfg.max_seq_len // 4], device=args.device)
        model.eval()

        gen_seconds = min(6.0, cfg.max_seq_len / 75.0)
        wav = generate_audio(model, seconds=gen_seconds, temperature=0, top_p=0, device=args.device)
        save_audio(wav, args.output, sample_rate=24000)
        print(f"  wrote {args.output}")

    sys_exit = 0 if result["passed"] else 1
    import sys
    sys.exit(sys_exit)


if __name__ == "__main__":
    main()
