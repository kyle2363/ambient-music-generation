import argparse
import os
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

PROJECT_ROOT = Path(__file__).resolve().parent
RADIO_DIR = PROJECT_ROOT.parent / "radio"

SKIP_SUBDIRS = ["chill", "dub", "house", "ncs extra", "trap_dnb_other"]


def build_skip_set(output_dir):
    skip = set()
    for sub in SKIP_SUBDIRS:
        subdir = os.path.join(output_dir, sub)
        if not os.path.isdir(subdir):
            continue
        for fname in os.listdir(subdir):
            if fname.lower().endswith(".mp3"):
                skip.add(fname)
    return skip


def extract_instrumentals(
    from_song=None,
    to_song=None,
    single_file=None,
    *,
    audio_dir=RADIO_DIR / "audio_files",
    model_dir=RADIO_DIR / "data" / "separator_models",
    output_dir=PROJECT_ROOT / "instrumentals",
):
    from audio_separator.separator import Separator

    sep = Separator(
        log_level=30,
        model_file_dir=os.fspath(model_dir),
        output_dir=os.fspath(output_dir),
        output_format="WAV",
        normalization_threshold=0.9,
        output_single_stem="instrumental",
        sample_rate=24000,
        mdxc_params={"segment_size": 256, "overlap": 8, "batch_size": 1, "override_model_segment_size": False, "pitch_shift": 0},
    )
    sep.load_model("mel_band_roformer_instrumental_instv8_gabox.ckpt")

    if single_file:
        print(f"Processing test file: {single_file}")
        result = sep.separate(os.fspath(single_file))
        print(f"Output files: {result}")
        return result

    skip_set = build_skip_set(output_dir)
    print(f"Skipping {len(skip_set)} already-instrumental tracks from subfolders")

    already_extracted = set()
    for fname in os.listdir(output_dir):
        if "_(" in fname and fname.lower().endswith(".wav"):
            already_extracted.add(fname)
    if already_extracted:
        print(f"Skipping {len(already_extracted)} already-extracted tracks in output root")

    if from_song is not None and to_song is not None:
        SONG_DIRS = [f"song {i}" for i in range(from_song, to_song + 1)]
    else:
        SONG_DIRS = [f"song {i}" for i in range(1, 16)]

    total_skipped = 0
    total_processed = 0

    for song_dir in SONG_DIRS:
        folder = os.path.join(audio_dir, song_dir)
        if not os.path.isdir(folder):
            continue
        mp3s = sorted([f for f in os.listdir(folder) if f.lower().endswith(".mp3")])
        for i, fname in enumerate(mp3s):
            fpath = os.path.join(folder, fname)
            if fname in skip_set:
                total_skipped += 1
                print(f"[{song_dir} {i+1}/{len(mp3s)}] SKIP (already instrumental): {fname}")
                continue

            stem = os.path.splitext(fname)[0]
            expected_prefix = f"{stem}_(Instrumental)_"
            if any(ae.startswith(expected_prefix) for ae in already_extracted):
                total_skipped += 1
                print(f"[{song_dir} {i+1}/{len(mp3s)}] SKIP (already extracted): {fname}")
                continue

            total_processed += 1
            print(f"[{song_dir} {i+1}/{len(mp3s)}] SEPARATING: {fname}")
            sep.separate(fpath)

    print(f"\nDone! Processed: {total_processed}, Skipped: {total_skipped}")


def main():
    parser = argparse.ArgumentParser(description="Extract instrumental tracks.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--test", type=Path, metavar="FILE")
    mode.add_argument("--batch", type=int, nargs="*", metavar="SONG_NUMBER")
    parser.add_argument("--audio-dir", type=Path, default=RADIO_DIR / "audio_files")
    parser.add_argument("--model-dir", type=Path, default=RADIO_DIR / "data" / "separator_models")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "instrumentals")
    from_song, to_song = None, None
    args = parser.parse_args()
    if args.batch is not None:
        if len(args.batch) > 2:
            parser.error("--batch accepts at most two song numbers")
        bounds = [1, 5]
        bounds[:len(args.batch)] = args.batch
        from_song, to_song = bounds
    extract_instrumentals(
        from_song, to_song, single_file=args.test,
        audio_dir=args.audio_dir, model_dir=args.model_dir, output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
