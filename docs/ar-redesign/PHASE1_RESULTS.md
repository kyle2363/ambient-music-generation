# Phase 1 matched training results

Both fresh arms completed 5,000 updates with 20,000 completed microsteps each. All 80,000 source selections matched. Architecture, normalization, optimizer, dropout and schedule remained matched. Test sources were not accessed.

| Arm | Correct CE | Shuffled CE | Absent CE | Fixed training CE | Loop minutes | Distinct crops visited |
| --- | --- | --- | --- | --- | --- | --- |
| A | 4.2376 | 4.4284 | 4.3415 | 3.8051 | 15.80 | 2,575 |
| B | 4.1265 | 4.3323 | 4.2237 | 4.0735 | 12.79 | 20,175 |

B improves correct-guide validation CE by 0.1111 nats. This is a validation result; audible musical continuity remains unjudged. Both arms reached their best measured validation CE at 5,000. Each saw 177.78 nominal audio exposure hours; peak allocated training GPU memory was approximately 436 MiB. Loop time excludes bank loading and initial validation.

The blind comparison contains 14 paired trials: seven frozen validation passages, seeds 42 and 137. Each pair uses correct guidance in both arms, with balanced randomized playback order. Separate candidate exports contain correct/shuffled/absent controls and the historical two-book baseline. All 325 audio files passed finite-value, 24 kHz mono and exact-length checks. Checkpoint hashes are verified against the export manifests.

Start with `runs/ar_guided_phase1_pairs_5000/blind/index.md` and its scores.csv; keep answer_key.json closed until scoring. Score continuity 0–4, a boundary-carrying event and harshness separately. Average the two seeds per clip and apply the gate in GUIDED_NEXT_PLAN.md. Prior familiarity with the frozen passages exists. No training extension, second seed, lookahead experiment or feature ablation has started.
