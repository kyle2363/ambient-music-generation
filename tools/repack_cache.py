"""repack_cache.py — LEGACY migration tool (no longer needed).

As of 2025-06, ``src.dataset.precompute_cache`` writes directly to
``cache.bin`` + ``cache.index.json``.  The old per-clip ``.pt`` files
are no longer produced and this script is only useful for one-off
migration of a legacy cache that still has loose ``.pt`` files.

If you have a directory full of old ``*_c*.pt`` files and no
``cache.bin``, run this once to build the packed binary, then delete
the ``.pt`` files to reclaim ~21x disk space.

Usage (legacy):
    .\\.venv\\Scripts\\python.exe -m tools.repack_cache --cache_dir data/encoded_cache
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch


def _collect_pt_files(cache_dir: Path) -> list[Path]:
    return sorted(cache_dir.glob("*_c*.pt"))


def _read_index(cache_dir: Path) -> dict | None:
    idx_path = cache_dir / "cache.index.json"
    if not idx_path.exists():
        return None
    with open(idx_path, "r") as fh:
        return json.load(fh)


def _needs_rewrite(files: list[Path], existing: dict | None) -> bool:
    if existing is None:
        return True
    have = {e["stem"] for e in existing.get("files", [])}
    want = {p.stem for p in files}
    return have != want


def repack(cache_dir: str | Path) -> None:
    cache_dir = Path(cache_dir)
    if not cache_dir.exists():
        raise FileNotFoundError(f"cache_dir not found: {cache_dir}")
    files = _collect_pt_files(cache_dir)
    if not files:
        raise RuntimeError(
            f"no *_c*.pt files under {cache_dir}; "
            f"run `python -m src.dataset ...` first"
        )
    existing = _read_index(cache_dir)
    if not _needs_rewrite(files, existing):
        print(f"cache.bin already up to date ({len(files)} clips); nothing to do.")
        return

    bin_path = cache_dir / "cache.bin"
    idx_path = cache_dir / "cache.index.json"

    # First pass: shapes + total frame count so we can pre-allocate the memmap
    # exactly. We also keep codebook count from the first file.
    print(f"scanning {len(files)} cached clips...")
    stems_meta: list[dict] = []
    total_frames = 0
    n_q = None
    for p in files:
        codes = torch.load(p, weights_only=True)  # [n_q, T]
        if codes.ndim != 2:
            raise ValueError(f"{p}: expected 2-D [n_q, T], got {tuple(codes.shape)}")
        cur_nq, T = codes.shape
        if n_q is None:
            n_q = int(cur_nq)
        elif cur_nq != n_q:
            raise ValueError(
                f"{p}: n_q={cur_nq} inconsistent with earlier n_q={n_q}"
            )
        total_frames += int(T)
    assert n_q is not None
    print(f"  total frames = {total_frames:,}  n_q = {n_q}  "
          f"raw bytes = {total_frames * n_q * 8 / 1e6:.2f} MB")

    # Pre-allocate the flat int64 memmap. ``mode="w+"`` truncates an existing
    # file; we re-pack from scratch if the file set changed.
    arr = np.memmap(
        str(bin_path), dtype=np.int64, mode="w+",
        shape=(total_frames, n_q),
    )

    # Second pass: copy each clip's [n_q, T] -> [T, n_q] rows into place.
    off = 0
    for i, p in enumerate(files):
        codes = torch.load(p, weights_only=True)  # [n_q, T]
        T = codes.shape[1]
        block = codes.t().contiguous().numpy().astype(np.int64)  # [T, n_q]
        arr[off:off + T] = block
        stems_meta.append({"stem": p.stem, "offset": off, "T": int(T)})
        off += T
        if (i + 1) % 2000 == 0 or i + 1 == len(files):
            print(f"  packed {i + 1}/{len(files)} ({100 * (i + 1) / len(files):.1f}%)")

    arr.flush()
    del arr

    meta = {
        "n_q": n_q,
        "frames": total_frames,
        "files": stems_meta,
    }
    with open(idx_path, "w") as fh:
        json.dump(meta, fh)

    size_gb = bin_path.stat().st_size / 1e9
    print(f"done. wrote {bin_path} ({size_gb:.2f} GB) + {idx_path.name} "
          f"({len(stems_meta)} clips).")


def _cli() -> None:
    parser = argparse.ArgumentParser(
        description="Repack the loose .pt cache into a flat cache.bin + index.json"
    )
    parser.add_argument("--cache_dir", type=str, default="data/encoded_cache",
                        help="Directory holding the *_c*.pt files (and where "
                             "cache.bin + cache.index.json will be written)")
    args = parser.parse_args()
    repack(args.cache_dir)


if __name__ == "__main__":
    _cli()