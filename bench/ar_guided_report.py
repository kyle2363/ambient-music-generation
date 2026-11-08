"""Summarize completed guide exports without assigning musical-quality scores."""
import argparse
import json
import math
from pathlib import Path
import statistics

import numpy as np
import soundfile as sf


def report(directory, run_dir, bank_dir):
    directory, run_dir, bank_dir = map(Path, (directory, run_dir, bank_dir))
    diagnostics = json.loads((directory/'diagnostics.json').read_text())
    key = json.loads((directory/'answer_key.json').read_text())
    bank = json.loads((bank_dir/'bank.json').read_text())
    metrics = [json.loads(line) for line in (run_dir/'metrics.jsonl').read_text().splitlines()]
    entries = key['entries']
    if len(entries) != 56 or len({r['id'] for r in entries}) != 56:
        raise ValueError('Expected 56 unique blinded entries')
    conditions = ('correct', 'shuffled', 'none', 'baseline')
    for clip in range(7):
        for seed in (42, 137):
            matching = [r for r in entries if r['clip'] == clip and r['seed'] == seed]
            if {r['condition'] for r in matching} != set(conditions) or len(matching) != 4:
                raise ValueError('Incomplete paired listening group')
    for row in entries:
        for kind, samples in (('tail', 144000), ('full', 192000)):
            info = sf.info(directory/'blind'/f'{row["id"]}_{kind}.wav')
            if info.frames != samples or info.samplerate != 24000 or info.channels != 1 or info.subtype != 'FLOAT':
                raise ValueError('Wrong audio format or scoring cut')
    reel = sf.info(directory/'blind'/'reel.wav')
    if reel.frames != 56*156000 or reel.samplerate != 24000:
        raise ValueError('Wrong reel duration')
    # Convenient 26-second anonymous quartets; order stays identical to the reel.
    quartet_index = ['# Blind listening quartets', '',
                     'Each file contains four six-second continuations of the same real prompt, '
                     'in the original anonymous reel order, with half-second gaps. '
                     'Conditions remain in the separate answer key. Clips 0–2 are familiar validation excerpts; '
                     'clips 3–6 are the additional validation excerpts.', '',
                     '| Clip | Seed | Anonymous IDs in playback order | Four-continuation reel |',
                     '| --- | --- | --- | --- |']
    for clip in range(7):
        for seed in (42, 137):
            group = [r for r in entries if r['clip'] == clip and r['seed'] == seed]
            pieces = []
            for row in group:
                audio, _ = sf.read(directory/'blind'/f'{row["id"]}_tail.wav', dtype='float32')
                pieces.extend((audio, np.zeros(12000, dtype=np.float32)))
            filename = f'clip_{clip}_seed{seed}_quartet.wav'
            sf.write(directory/'blind'/filename, np.concatenate(pieces), 24000, subtype='FLOAT')
            quartet_index.append(f'| {clip} | {seed} | {", ".join(r["id"] for r in group)} | [Listen]({filename}) |')
    (directory/'blind'/'quartets.md').write_text('\n'.join(quartet_index)+'\n', encoding='utf-8')
    rows = diagnostics['metrics']
    aggregate = {}
    for condition in (*conditions, 'real_prefix2'):
        selected = [r for r in rows if r['condition'] == condition]
        aggregate[condition] = {'observations': len(selected), 'against_correct_reference': {
            name: statistics.mean(r['against_correct_reference'][name] for r in selected)
            for name in ('rms_mae_db', 'pitch_cosine')}}
        supplied = [r for r in selected if 'against_supplied_guide' in r]
        if supplied:
            aggregate[condition]['against_supplied_guide'] = {
                name: statistics.mean(r['against_supplied_guide'][name] for r in supplied)
                for name in ('rms_mae_db', 'pitch_cosine')}
    comparison = {}
    for other in ('shuffled', 'none'):
        energy_wins = pitch_wins = 0
        per_clip = []
        for clip in range(7):
            def mean(condition, metric):
                return statistics.mean(r['against_correct_reference'][metric] for r in rows
                                       if r['clip'] == clip and r['condition'] == condition)
            energy_delta = mean(other, 'rms_mae_db')-mean('correct', 'rms_mae_db')
            pitch_delta = mean('correct', 'pitch_cosine')-mean(other, 'pitch_cosine')
            energy_wins += energy_delta > 0
            pitch_wins += pitch_delta > 0
            per_clip.append({'clip': clip, 'energy_error_reduction_db': energy_delta,
                             'pitch_similarity_increase': pitch_delta})
        comparison[other] = {'clips_lower_energy_error': energy_wins,
                             'clips_higher_pitch_similarity': pitch_wins, 'per_clip': per_clip}
    validation = [{'step': r['step'], 'conditions': r['validation']} for r in metrics if 'validation' in r]
    training = [r for r in metrics if 'microstep' in r]
    allowed_training_groups = {r['group'] for r in bank['plan']['rows'] if r['split'] == 'train'}
    logged_training_groups = {d['group'] for r in training for d in r['sources']}
    if not logged_training_groups <= allowed_training_groups:
        raise ValueError('Training log includes a source outside the training bank')
    segment_times, previous_elapsed = [], 0.0
    for row in training:
        elapsed = row['elapsed_seconds']
        if elapsed < previous_elapsed:
            segment_times.append(previous_elapsed)
        previous_elapsed = elapsed
    segment_times.append(previous_elapsed)
    execution = {'updates': len(training), 'completed_microsteps': training[-1]['microstep'],
                 'training_loop_seconds': sum(segment_times), 'training_segment_seconds': segment_times,
                 'peak_allocated_mib': max(r['peak_allocated_mib'] for r in training),
                 'unique_training_sources': len(logged_training_groups),
                 'all_logged_losses_finite': all(math.isfinite(r['loss_last_microbatch']) for r in training),
                 'saved_checkpoints': sorted(p.name for p in run_dir.glob('*.pt'))}
    result = {'validation': validation, 'feature_averages': aggregate,
              'correct_vs_controls_features_only': comparison, 'bank_stats': bank['stats'],
              'training_execution': execution,
              'completed_step': max(r['step'] for r in metrics),
              'audio_verification': {'blind_entries': 56, 'reel_seconds': reel.frames/24000,
                  'all_mono_24000_float': True, 'tail_seconds': 6, 'full_seconds': 8},
              'listening_decision': 'pending user scores; no quality conclusion from features',
              'test_evaluated': False}
    (directory/'measured_summary.json').write_text(json.dumps(result, indent=2)+'\n')
    lines = [f'# Slow-guide listening checkpoint at {result["completed_step"]:,} updates', '',
             f'Training stopped at {result["completed_step"]:,} optimizer updates. '
             'No further extension or larger run has been launched. Musical-quality listening is pending.', '',
             f'The training loop took {execution["training_loop_seconds"]:.1f} seconds and reached '
             f'{execution["unique_training_sources"]:,} training sources. All logged losses were finite; '
             f'peak allocated training memory was {execution["peak_allocated_mib"]:.1f}MiB. '
             'The guide bank contains 2,575 fixed training crops and 147 validation crops; '
             'energy normalization was fitted only on the training crops.', '',
             'Listen blind before opening this report or the answer key if you want to avoid feature-result expectations. '
             'The comparison uses seven frozen validation clips, two seeds, identical two-second prompt codes, '
             'temperature 1.15, top-k 250 and the same sampling seed per condition. '
             'Only the six generated seconds are measured. The three guide conditions use one checkpoint. '
             'The preserved two-book pilot at 5,000 updates is listening context; its crop exposure differs.', '',
             '## Measured feature matching', '',
             '| Condition | Mean RMS error (dB), lower is closer | Mean pitch-class cosine, higher is closer |',
             '| --- | --- | --- |']
    for condition, values in aggregate.items():
        values = values['against_correct_reference']
        lines.append(f'| {condition} | {values["rms_mae_db"]:.3f} | {values["pitch_cosine"]:.3f} |')
    lines += ['', 'These averages compare against the correct real DAC8 reconstruction. '
              'The real two-book reconstruction gives the target-fidelity ceiling. '
              'Supplied-guide matching and per-clip paired differences are in measured_summary.json. '
              'A feature improvement cannot establish a recognizable musical continuation.', '',
              '## Routine teacher-forced continuation validation', '',
              '| Update | Correct CE | Shuffled CE | No continuation guide CE |',
              '| --- | --- | --- | --- |']
    for item in validation:
        values = item['conditions']
        lines.append(f'| {item["step"]} | {values["correct"]["ce"]:.4f} | {values["shuffled"]["ce"]:.4f} | {values["none"]["ce"]:.4f} |')
    lines += ['', '## Listening decision', '',
              'Use blind/index.md, blind/reel.wav and blind/scores.csv. The full files retain the real prompt. '
              'Score only the generated continuation; use prompt context to hear whether a pulse, pitch movement '
              'or swell carries across the boundary. The separate answer_key.json maps anonymous IDs to conditions.', '',
              'The predeclared clear-win rule requires correct to beat both shuffled and none by at least '
              'one overall rating point averaged over seeds on four of seven clips, including two additional '
              'validation clips, with recognizable boundary-carrying movement. Feature matching alone does not pass. '
              'If shuffled sounds as good, or only feature matching improves, stop before scaling.', '',
              f'Export verification passed: 56 paired entries, six-second tails, eight-second full files, '
              f'and a {reel.frames/24000:.1f}-second reel including gaps. All audio is mono 24kHz float WAV '
              'at original decode gain. No test data or old-run training resumption was used.', '',
              'Measured results are complete for this checkpoint. The musical-quality decision remains with the user.']
    (directory/'findings.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    return result['audio_verification']


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--directory', default='runs/ar_guided/listening_2000')
    p.add_argument('--run-dir', default='runs/ar_guided')
    p.add_argument('--bank', default='data/ar_guide_bank')
    a = p.parse_args()
    print(report(a.directory, a.run_dir, a.bank))


if __name__ == '__main__':
    main()
