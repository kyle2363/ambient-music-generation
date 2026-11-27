r"""Process all vocal/ folders under instrumentals/ with UVR vocal removal.

Run with a Python environment that has audio_separator installed.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

AUDIO_DIR = Path(__file__).resolve().parent / "instrumentals"
MODEL_DIR = AUDIO_DIR.parent.parent / "radio" / "data" / "separator_models"

AUDIO_EXTENSIONS = {".mp3", ".wav", ".flac", ".ogg", ".aac", ".opus"}
# Only process these (not .wav — already-processed instrumentals)
VOCAL_EXTS = {".mp3", ".flac", ".ogg", ".aac", ".opus"}


def find_vocal_folders(root: Path) -> list[Path]:
    folders = []
    for entry in root.rglob("vocal"):
        if entry.is_dir():
            folders.append(entry)
    return sorted(folders)


def process_vocal_folder(vocal_dir: Path, model_dir: Path = MODEL_DIR) -> int:
    from audio_separator.separator import Separator

    files = sorted(
        [f for f in vocal_dir.iterdir() if f.suffix.lower() in VOCAL_EXTS]
    )
    if not files:
        return 0

    sep = Separator(
        log_level=30,
        model_file_dir=str(model_dir),
        output_dir=str(vocal_dir),
        output_format="WAV",
        normalization_threshold=0.9,
        output_single_stem="instrumental",
        sample_rate=24000,
        mdxc_params={
            "segment_size": 256,
            "overlap": 8,
            "batch_size": 1,
            "override_model_segment_size": False,
            "pitch_shift": 0,
        },
    )
    sep.load_model("mel_band_roformer_instrumental_instv8_gabox.ckpt")

    count = 0
    for f in files:
        print(f"  {f.stem[:50]} ... ", end="", flush=True)
        try:
            result = sep.separate(str(f))
        except Exception as e:
            print(f"FAILED: {e}")
            continue

        found = False
        for out_name in result:
            out_path = vocal_dir / out_name
            if out_path.exists():
                target = vocal_dir / f"{f.stem}.wav"
                if target.exists():
                    target.unlink()
                out_path.rename(target)
                f.unlink()
                found = True
                break

        if found:
            count += 1
            print("OK")
        else:
            print("FAILED (no output found)")
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio-dir", type=Path, default=AUDIO_DIR)
    parser.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    args = parser.parse_args()
    vocal_folders = find_vocal_folders(args.audio_dir)
    if not vocal_folders:
        print(f"No vocal/ folders found under {args.audio_dir}.")
        return

    total_files = 0
    for vf in vocal_folders:
        total_files += len(
            [f for f in vf.iterdir() if f.suffix.lower() in VOCAL_EXTS]
        )

    print(f"Found {len(vocal_folders)} vocal/ folders with ~{total_files} files total")
    print(f"Model dir: {args.model_dir}")
    print()

    total_processed = 0
    start_time = time.time()

    for vf in vocal_folders:
        parent_name = vf.parent.name
        print(f"\n[{parent_name}] Processing {vf.name} ...")
        n = process_vocal_folder(vf, args.model_dir)
        total_processed += n
        removed_dir = vf.parent / "vocal removed"
        if n > 0 and vf.exists():
            vf.rename(removed_dir)
            print(f"  -> renamed to 'vocal removed/'")
        elif n == 0:
            print(f"  (no files processed, skipping rename)")

    elapsed = time.time() - start_time
    print(
        f"\nDone! Processed {total_processed}/{total_files} files "
        f"in {elapsed / 60:.1f} minutes."
    )


if __name__ == "__main__":
    main()
