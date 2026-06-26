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
    """Load a single flat token sequence (delay+flatten applied to raw codes).

    Returns (flat_tokens, label) where label is the source filename.
    """
    from src.delay_pattern import apply_delay_pattern, flatten_delayed

    if file_path is not None:
        path = Path(file_path)
        assert path.is_file(), f"not found: {path}"
    else:
        cache = Path(CACHE_DIR)
        files = sorted(cache.glob("*_c*.pt"))
        if not files:
            raise FileNotFoundError(f"No .pt files in {CACHE_DIR}")
        path = files[0]

    codes = torch.load(path, weights_only=True)
    delayed = apply_delay_pattern(codes)
    flat = flatten_delayed(delayed)
    return flat, path.name


def overfit_train(
    model: AudioLM,
    flat_tokens: torch.Tensor,
    lr: float = 3e-4,
    max_steps: int = 5000,
    target_loss: float = 0.01,
    log_interval: int = 100,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
) -> list[float]:
    """Train on a single flat sequence until near-zero loss.

    Returns list of (step, loss) tuples for logging.
    """
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    bos = torch.tensor([CODEBOOK_SIZE], dtype=torch.long)
    tokens_with_bos = torch.cat([bos, flat_tokens])
    tokens = tokens_with_bos.unsqueeze(0).to(device)
    pad_token = CODEBOOK_SIZE

    history: list[float] = []
    model.train()

    for step in range(max_steps):
        logits = model(tokens)[:, :-1, :]
        targets = tokens[:, 1:]
        loss = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            targets.reshape(-1),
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
def primed_greedy_generate(
    model: AudioLM,
    prefix_tokens: torch.Tensor,
    num_generate: int,
    use_cache: bool = True,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
) -> torch.Tensor:
    """Generate tokens greedily starting from a real prefix.

    Feeds BOS + prefix_tokens via teacher forcing, then generates num_generate
    tokens via argmax sampling. Returns only the generated tokens (not prefix).
    """
    model.eval()
    bos = CODEBOOK_SIZE
    prefix_list = prefix_tokens.tolist()

    if use_cache:
        bos_t = torch.tensor([[bos]], dtype=torch.long, device=device)
        logits, past_kvs = model(bos_t, past_kvs=[])

        for token_val in prefix_list:
            t = torch.tensor([[token_val]], dtype=torch.long, device=device)
            logits, past_kvs = model(t, past_kvs=past_kvs)

        generated: list[torch.Tensor] = []
        next_logits = logits[:, -1, :]
        next_token = next_logits.argmax(dim=-1, keepdim=True)
        generated.append(next_token)

        for _ in range(num_generate - 1):
            logits, past_kvs = model(next_token, past_kvs=past_kvs)
            next_logits = logits[:, -1, :]
            next_token = next_logits.argmax(dim=-1, keepdim=True)
            generated.append(next_token)

        return torch.cat(generated, dim=1)[0]
    else:
        full = torch.tensor([[bos] + prefix_list], dtype=torch.long, device=device)

        for _ in range(num_generate):
            logits = model(full)
            next_logits = logits[:, -1, :]
            next_token = next_logits.argmax(dim=-1, keepdim=True)
            full = torch.cat([full, next_token], dim=1)

        return full[0, len(prefix_list) + 1:]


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
    print(f"  Sequence length: {T} tokens")
    print(f"  Prefix: {prefix_len}   Generate: {gen_len}")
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

    match_cached = (gen_cached == ground_truth).sum().item()
    match_uncached = (gen_uncached == ground_truth).sum().item()
    cache_identical = torch.equal(gen_cached, gen_uncached)

    pct_cached = 100.0 * match_cached / gen_len
    pct_uncached = 100.0 * match_uncached / gen_len

    print(f"\nResults ({gen_len} generated tokens):")
    print(f"  cached:   {match_cached}/{gen_len} = {pct_cached:.2f}% match")
    print(f"  uncached: {match_uncached}/{gen_len} = {pct_uncached:.2f}% match")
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
