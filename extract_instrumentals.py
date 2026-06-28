import os
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

RADIO_DIR = r"..\radio"
MODEL_DIR = os.path.join(RADIO_DIR, "data", "separator_models")
OUTPUT_DIR = r"instrumentals"
AUDIO_BASE = os.path.join(RADIO_DIR, "audio_files")

SKIP_SUBDIRS = ["chill", "dub", "house", "ncs extra", "trap_dnb_other"]


def build_skip_set():
    skip = set()
    for sub in SKIP_SUBDIRS:
        subdir = os.path.join(OUTPUT_DIR, sub)
        if not os.path.isdir(subdir):
            continue
        for fname in os.listdir(subdir):
            if fname.lower().endswith(".mp3"):
                skip.add(fname)
    return skip


def extract_instrumentals(from_song=None, to_song=None, single_file=None):
    from audio_separator.separator import Separator

    sep = Separator(
        log_level=30,
        model_file_dir=MODEL_DIR,
        output_dir=OUTPUT_DIR,
        output_format="WAV",
        normalization_threshold=0.9,
        output_single_stem="instrumental",
        sample_rate=24000,
        mdxc_params={"segment_size": 256, "overlap": 8, "batch_size": 1, "override_model_segment_size": False, "pitch_shift": 0},
    )
    sep.load_model("mel_band_roformer_instrumental_instv8_gabox.ckpt")

    if single_file:
        print(f"Processing test file: {single_file}")
        result = sep.separate(single_file)
        print(f"Output files: {result}")
        return result

    skip_set = build_skip_set()
    print(f"Skipping {len(skip_set)} already-instrumental tracks from subfolders")

    already_extracted = set()
    for fname in os.listdir(OUTPUT_DIR):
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
        folder = os.path.join(AUDIO_BASE, song_dir)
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


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--test":
        test_file = sys.argv[2] if len(sys.argv) > 2 else None
        if test_file:
            extract_instrumentals(test_file)
        else:
            print("Usage: python extract_instrumentals.py --test <filepath>")
    elif len(sys.argv) > 1 and sys.argv[1] == "--batch":
        from_ = int(sys.argv[2]) if len(sys.argv) > 2 else 1
        to_ = int(sys.argv[3]) if len(sys.argv) > 3 else 5
        extract_instrumentals(from_, to_)
    else:
        extract_instrumentals()
