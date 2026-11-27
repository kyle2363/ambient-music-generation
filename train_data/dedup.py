import argparse
import os
import shutil
import subprocess
import tempfile
import glob
import json
import pickle
import re
from pathlib import Path

import numpy as np

DURATION_TOLERANCE = 0.08
SIMILARITY_THRESHOLD = 0.90
SUPPORTED_EXTS = {".aac", ".opus", ".mp3", ".flac", ".ogg", ".wav", ".m4a", ".wma"}

FP_SR = 8000
FP_DURATION = 60
FP_BANDS = 16


def get_fpcalc_info(path, fpcalc="fpcalc"):
    try:
        result = subprocess.run(
            [fpcalc, "-raw", "-length", str(FP_DURATION), path],
            capture_output=True, text=True, timeout=60
        )
        if result.returncode != 0:
            return None
        for line in result.stdout.strip().splitlines():
            if line.startswith("DURATION="):
                return float(line.split("=", 1)[1])
        return None
    except Exception:
        return None


def spectral_fingerprint(path, ffmpeg="ffmpeg"):
    tmp = tempfile.mktemp(suffix=".raw")
    try:
        subprocess.run(
            [ffmpeg, "-y", "-i", path, "-t", str(FP_DURATION),
             "-ac", "1", "-ar", str(FP_SR), "-f", "s16le", tmp],
            capture_output=True, timeout=60
        )
        with open(tmp, "rb") as f:
            raw = f.read()
        if not raw:
            return None
        samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0

        frame_size = int(FP_SR * 0.2)
        hop = frame_size // 2
        window = np.hanning(frame_size)

        n_freq = frame_size // 2 + 1
        freqs = FP_SR * np.arange(n_freq) / frame_size
        band_edges = np.logspace(np.log10(30), np.log10(FP_SR / 2 - 1), FP_BANDS + 1)

        frames = []
        for start in range(0, len(samples) - frame_size + 1, hop):
            frame = samples[start:start + frame_size] * window
            spec = np.abs(np.fft.rfft(frame)) ** 2
            energies = np.array([
                max(np.sum(spec[(freqs >= band_edges[b]) & (freqs < band_edges[b + 1])]), 1e-10)
                for b in range(FP_BANDS)
            ])
            total = np.sum(energies)
            if total > 0:
                energies = energies / total * 100
            frames.append(energies)
        return np.maximum(np.array(frames), 1e-10)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def compare_fingerprints(fp_a, fp_b, max_shift=5):
    if fp_a is None or fp_b is None or fp_a.size == 0 or fp_b.size == 0:
        return 0.0
    norm_a = fp_a / (np.linalg.norm(fp_a, axis=1, keepdims=True) + 1e-10)
    norm_b = fp_b / (np.linalg.norm(fp_b, axis=1, keepdims=True) + 1e-10)
    best = 0.0
    for shift in range(-max_shift, max_shift + 1):
        sa, sb = max(0, shift), max(0, -shift)
        length = min(norm_a.shape[0] - sa, norm_b.shape[0] - sb)
        if length <= 10:
            continue
        sim = float(np.mean(np.sum(norm_a[sa:sa + length] * norm_b[sb:sb + length], axis=1)))
        if sim > best:
            best = sim
    return best


def format_size(path):
    size = os.path.getsize(path)
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024:
            return f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.1f} GB"


def score_quality(path):
    ext = Path(path).suffix.lower()
    name = Path(path).stem
    fmt_score = {".opus": 5, ".flac": 5, ".m4a": 4, ".aac": 3, ".ogg": 3, ".mp3": 2, ".wav": 1, ".wma": 1}
    base = fmt_score.get(ext, 0)
    m = re.search(r'(\d+)kbit', name)
    if m:
        base += int(m.group(1)) / 100
    return base


def load_cache(cache_file):
    if cache_file.exists():
        with cache_file.open("rb") as f:
            return pickle.load(f)
    return {}


def save_cache(cache, cache_file):
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    with cache_file.open("wb") as f:
        pickle.dump(cache, f)


def main():
    parser = argparse.ArgumentParser(description="Report likely duplicate recordings.")
    parser.add_argument("music_dir", type=Path, help="Directory to scan recursively")
    parser.add_argument("--fpcalc", default="fpcalc", help="Chromaprint executable")
    parser.add_argument("--ffmpeg", default="ffmpeg", help="FFmpeg executable")
    args = parser.parse_args()
    music_dir = args.music_dir.resolve()
    if not music_dir.is_dir():
        parser.error(f"Music directory does not exist: {music_dir}")
    fpcalc = shutil.which(args.fpcalc)
    ffmpeg = shutil.which(args.ffmpeg)
    if fpcalc is None or ffmpeg is None:
        parser.error("Install fpcalc and ffmpeg or pass their executable paths.")
    cache_file = music_dir.parent / "fingerprint_cache.pkl"

    print("Scanning audio files...")
    audio_files = []
    for ext in SUPPORTED_EXTS:
        audio_files.extend(glob.glob(os.path.join(music_dir, "**", f"*{ext}"), recursive=True))
    audio_files = sorted(set(audio_files))
    print(f"Found {len(audio_files)} audio files")

    cache = load_cache(cache_file)

    print("Getting durations / computing fingerprints...")
    file_data = []
    for i, path in enumerate(audio_files):
        rel = os.path.relpath(path, music_dir)

        if path in cache:
            dur, fp = cache[path]
        else:
            dur = get_fpcalc_info(path, fpcalc)
            if dur is None:
                print(f"  [{i+1}/{len(audio_files)}] {rel} — SKIP (no duration)")
                continue
            fp = spectral_fingerprint(path, ffmpeg)
            cache[path] = (dur, fp)
            if (i + 1) % 10 == 0 or i == len(audio_files) - 1:
                save_cache(cache, cache_file)

        if fp is not None:
            file_data.append((path, dur, fp))
        print(f"  [{i+1}/{len(audio_files)}] {rel} — {dur:.0f}s")

    save_cache(cache, cache_file)
    print(f"\nProcessed {len(file_data)}/{len(audio_files)} files")

    if len(file_data) < 2:
        print("Need at least 2 files")
        return

    print("Assigning duration buckets...")
    bucket_size = max(3.0, sorted([d for _, d, _ in file_data])[len(file_data)//2] * DURATION_TOLERANCE)
    bucket_map = {}
    for idx, (path, dur, fp) in enumerate(file_data):
        key = int(dur / bucket_size)
        bucket_map.setdefault(key, []).append(idx)

    active_buckets = {k: v for k, v in bucket_map.items() if len(v) >= 2}
    merge_keys = sorted(active_buckets.keys())
    merged = {}
    used_keys = set()
    for k in merge_keys:
        if k in used_keys:
            continue
        combined = set(active_buckets[k])
        if k + 1 in active_buckets:
            combined |= set(active_buckets[k + 1])
            used_keys.add(k + 1)
        merged[k] = sorted(combined)
    active_buckets = merged

    print(f"Found {len(active_buckets)} buckets with potential duplicates")

    print("Comparing fingerprints within buckets...")
    groups_found = []
    for b_idx, (bucket_key, indices) in enumerate(active_buckets.items()):
        if b_idx % 5 == 0:
            print(f"  Bucket {b_idx+1}/{len(active_buckets)} ({len(indices)} files)")

        used = set()
        for i_idx in range(len(indices)):
            if i_idx in used:
                continue
            i = indices[i_idx]
            dup_group = [file_data[i][0]]
            used.add(i_idx)
            for j_idx in range(i_idx + 1, len(indices)):
                if j_idx in used:
                    continue
                j = indices[j_idx]
                dur_ok = abs(file_data[i][1] - file_data[j][1]) <= bucket_size * 1.5
                if not dur_ok:
                    continue
                sim = compare_fingerprints(file_data[i][2], file_data[j][2])
                if sim >= SIMILARITY_THRESHOLD:
                    dup_group.append(file_data[j][0])
                    used.add(j_idx)
            if len(dup_group) > 1:
                groups_found.append(dup_group)

    if not groups_found:
        print("\nNo duplicates found.")
        report = {"groups": [], "total_redundant": 0}
    else:
        print(f"\n{'='*70}")
        print(f"Found {len(groups_found)} duplicate groups")
        print(f"{'='*70}\n")

        for g_idx, group in enumerate(groups_found, 1):
            items = [(p, os.path.getsize(p), score_quality(p), 
                     next((d for p2, d, _ in file_data if p2 == p), 0)) for p in group]
            items.sort(key=lambda x: x[2], reverse=True)

            names = [Path(p).stem for p, _, _, _ in items]
            common = os.path.commonprefix(names).strip(" -–—|¦")

            print(f"Group {g_idx}: {common if common else '(unknown track)'}")
            print(f"{'-'*70}")
            for rank, (path, size, quality, dur) in enumerate(items, 1):
                rel = os.path.relpath(path, music_dir)
                best = " << BEST" if rank == 1 else ""
                print(f"  {rank}. {rel}")
                print(f"     {dur:.0f}s | {format_size(path)} | quality={quality:.1f}{best}")
            print()

        total_redundant = sum(len(g) - 1 for g in groups_found)
        print(f"Total duplicate groups: {len(groups_found)}")
        print(f"Redundant files: {total_redundant}")
        report = {"groups": groups_found, "total_redundant": total_redundant}

    report_path = music_dir.parent / "dedup_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"\nReport saved to: {report_path}")


if __name__ == "__main__":
    main()
