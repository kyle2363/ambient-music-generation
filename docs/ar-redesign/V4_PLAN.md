# V4 plan: fades, structure, conditioning and data

Prepared 2026-11-09 from a review of the code, corpus v2 and the v3 run, plus the
user's listening verdict. Revised 2026-11-10 after the corpus grew to 319 unique
hours (section 1, steps 0, 1, 3 and 4, order of sessions). **Nothing in this
document is implemented.** Numbers marked *estimate* or *proposed* are not
measured. All training and corpus encoding still waits for the user's readiness
(see `AGENTS.md`).

Goal: a music generation model trained from scratch on ambient music. "From
scratch" applies to the main model only; frozen pretrained helpers (the codec,
CLAP) are acceptable.

## 1. Where v3 stands

| Item | Value |
|---|---|
| Model | width 512, 14 layers, 52.5M parameters, EnCodec-32k, 4 codebooks at 50 Hz |
| Full-validation CE (600 windows) | 3.931; per codebook 2.95 / 3.87 / 4.28 / 4.62 |
| Train CE, mean of last 1,000 updates | 3.827 (gap about 0.1 to full validation, 0.17 to the 64-window set) |
| Cost | 20k updates in about 3 h, 5.3 GB peak of 16 GB (RTX 5080 Laptop) |
| Training data | 165.6 h, about 119M tokens, seen about 10.7 times |
| Averaged checkpoint (18k–20k) | CE 3.929, and more quiet drift than `best.pt` |

Corpus v2 as v3 saw it (186.4 h, 4,039 recordings, 32 source folders): three
channels were 41% of the audio, the median track was 120 s, and 226 "slowed"
uploads totalled 10 h.

Corpus v2 now (reassembled 2026-11-10 13:14, after the mistaken duplicate folder
was removed and 579 more recordings were added, fingerprint `0c0b2277…`, no run
has started on it):

| Item | v3's corpus | Now |
|---|---|---|
| Encoded | 186.4 h, 4,039 recordings | 323.9 h, 7,402 recordings |
| Unique after exact-duplicate grouping | not measured | 319.3 h, 7,278 groups |
| Training split | 165.6 h, 119M tokens | 285.2 h, 205M tokens (6,497 groups) |
| Validation / test | | 16.2 h (383 groups) / 17.8 h (398 groups) |
| Source folders | 32 | 102 (98 hold at least one unique recording) |

Figures below count unique recordings only.

- **Exact duplicates: 124 recordings, 4.6 h** remain, the same track uploaded by
  both an artist and a channel. The trainer ignores them: each duplicate group
  is one identity read from one representative. A further 445 (24.8 h), the
  folder `dreamscape - 23;00 04⁄07` added by mistake, were removed on
  2026-11-10; see step 3.
- **Concentration fell.** dreamscape 33.8 h, dreamslow 21.5 h and Lucas King sad
  piano 20.5 h are now 24% of the audio, down from 41%.
- **Tracks are still short.** Median 123 s; 3,413 recordings (92 h) are under two
  minutes and 1,361 (128 h) are three minutes or longer. The latest 579
  recordings (19.5 h, mostly Blocktane 5.5 h and kapa boy 4.4 h) have a median
  of 114 s, so they pulled the median down.
- **The 20-minute cap discards 40.2 h from 102 recordings.** Three files in
  `train_data_over_2h` (7 h and 10 h piano mixes and one other) are unused.
- **Slowed/reverb uploads grew** to 754 recordings, 27.5 h (9%).
- **Same-title tracks in different folders:** 290 titles, at most 11.5 h. Many are
  different songs with common names, so the true near-duplicate share is lower.
  Not measured further.
- Sources are lossy rips (6,210 AAC, 1,068 Opus).

Listening verdict (user, 2026-11-09):

- **Fades are the main problem.** Unconditional samples fade out and stay silent.
- **No musical structure.** The model continues drones and drops in a pad or a
  drum at random. With a prompt it sometimes picks the pad or drum that fits.

Supporting measurements:

- Quiet audio sits mostly in the second half of unconditional samples (for
  example at 10k updates: 0.82, 1.0, 0.57, 1.0 quiet in the second half of four
  of six samples). That is a fade followed by silence, not random dropouts.
- Lower temperature makes it worse (best.pt: 0% quiet at T 1.0 / top-k 250, 33%
  at T 0.9 / top-k 100).
- Six fixed seeds are too few to steer by: the 33% → 4% swing between 10k and
  20k is mostly noise.
- Beat similarity does not discriminate on this material: 0.995 for the real
  prompt and 0.995 for a mismatched prompt.

## 2. Diagnosis

**Fades.** The model sees fade-outs in training but has no signal for how far a
frame is from the end of its track. It therefore starts a fade at the rate fades
occur in the data, and silence then predicts more silence. Edge weighting (v3)
lowers the rate but cannot remove it.

**Structure.** Two causes:

1. From nothing, the model does not know which track it is in. A drone is
   compatible with hundreds of songs, so events are drawn from the mixture of
   all of them. A prompt carries that information, which is why continuations
   sometimes pick the right instrument.
2. Crops are 20 s, so the average visible context is about 10 s. An 8-bar phrase
   at 70–90 BPM lasts 21–27 s, so the model has rarely seen a phrase repeat.

Behind both sits data size: v3's 119M tokens supported roughly that model, and
the train/validation gap grew from 0.13 (v2) to 0.19 (v3, README figure). The
corpus now gives 205M training tokens, 1.7 times as many. At v3's 20k updates
that is about 6.2 passes over the data instead of 10.7, so overfitting pressure
on the 52.5M model should drop. Whether it does is for the first run to show.

Expectation: the steps below should give a consistent palette and phrase-level
coherence. Song-level form (intro, build, section change) is unlikely at 285 h.
A separate planning stage is **not** proposed: the oracle chroma/energy guide
experiment (`docs/ar-redesign/SLOW_GUIDE.md` at
`archive/dac-guided-experiments`) gave no musical win.

## 3. Constraints

- Sessions are at most 3 hours. Longer runs are fine if spread over several
  resumed sessions (`Train_EnCodec_Burst.cmd 180`).
- A run cannot resume across a corpus update: reassembling the corpus changes
  the dataset fingerprint. **Finish gathering data before starting any
  multi-session run.**
- Change one thing per run where possible. v3 changed depth, steps and edge
  weighting together, so its −0.107 CE cannot be attributed.
- The corpus was reassembled in place, so the 186 h version v3 trained on no
  longer exists as a manifest. Every later run differs from v3 in data as well.
  Splits are a per-family title hash, so no family moved: nothing v3 trained on
  is in today's validation or test split.

## 4. Work items

### Step 0: evaluation harness (no training)

Purpose: make later comparisons meaningful beyond CE.

Status 2026-11-10 (code only, no baseline recorded yet): `bench/ar_v4_harness.py`
(fixed-seed batches, quiet statistics, codebook-0 memorisation runs that skip
windows with fewer than 16 distinct codes, since silence otherwise matches),
per-codebook temperature in `sample_codes` (`--temperature 1,0.9,0.9,0.9`), and
`src.ar.evaluate --other-dataset` (validation only). Still to do: the
temperature probe, and the CLAP metrics after step 2's embeddings exist.

**v3 `best.pt` baseline, recorded 2026-11-10 on corpus `0c0b2277…`**
(`runs/harness/v3_best_t1`, `runs/harness/v3_best_val_ce.json`):

- Validation CE **4.095** (1,149 windows, 383 groups; per codebook
  3.10 / 4.05 / 4.44 / 4.78; unigram 6.789). This replaces 4.099 as the bar.
- T 1.0 / top-k 250, seed 2026, batch 12, 20 s, 5 s prompts. Unconditional
  (48): mean quiet 6.4%, max 57.5%, 12.5% of samples above 25% quiet; second
  half mean 7.8%, max 100%. Continuations (24): mean 2.3%, max 41.7%, 4.2%
  above 25%.
- Memorisation: no generated codebook-0 window of 100 frames (16+ distinct
  codes) matches the training split.
- Cost: 103 s sampling for 72 clips, 57 s CPU for the 50.6M-window index.

**Temperature probe (v3 `best.pt`, same seeds, top-k 250), 2026-11-10:** the
hypothesis is rejected. Every cooler setting fades more.

| Temperature | Uncond. mean quiet | Uncond. > 25% | Cont. mean quiet |
|---|---|---|---|
| 1.0 | 6.4% | 12.5% | 2.3% |
| 1.0 / 0.95 ×3 | 12.6% | 16.7% | 3.3% |
| 1.0 / 0.9 ×3 | 18.9% | 33.3% | 5.5% |
| 1.0 / 0.8 ×3 | 22.0% | 35.4% | 8.1% |
| 0.9 (all) | 40.0% | 56.3% | 13.0% |

Keep T 1.0 for all codebooks.

- A bench script that generates a fixed-seed set in batches: at least 48
  unconditional samples and 24 continuations (final counts after timing it).
- Report per-sample quiet fraction (overall and second half), mean, maximum and
  the share of samples above 25% quiet.
- Embedding distance between generated audio and the validation split
  (Fréchet distance in CLAP space once step 2's embeddings exist).
- Memorisation check: nearest training track by embedding similarity, and the
  longest exact codebook-0 run shared with the training cache. Flag runs over
  about 2 s (100 frames).
- Drop beat similarity.
- Probe per-codebook temperature on v3 `best.pt`: codebook 1 at 1.0, codebooks
  2–4 cooler. Hypothesis only; it needs inference, not training.
- Record v3 `best.pt` on this harness as the baseline for everything below.
- **v3's validation CE on the 2026-11-10 midday corpus: 4.099** (1,041 windows; per
  codebook 3.10 / 4.06 / 4.45 / 4.79; next-token accuracy 28% / 17% / 13% / 11%;
  a token-frequency baseline scores 6.797). This replaces 3.931 as the figure
  later runs must beat. It is about 0.17 worse than on the old validation set,
  which now includes songs and artists v3 never trained on.
  - Measured on 2026-11-10 in a separate session with a one-off scratch script
    that loaded the checkpoint with the dataset check off (codec, model-config
    and strict-weight checks on). The script only printed the numbers; nothing
    is saved in the repo.
  - **It is stale.** It was measured on the 347-group validation split. The
    latest additions grew validation to 383 groups (16.2 h), so the windows have
    changed and the figure must be measured again before it is used as the bar
    for v4a. Measure it once more whenever the corpus is updated.
  - The harness should reproduce it through a proper evaluate-only path: the
    strict data check refuses a v3 checkpoint against a different dataset, so
    add an explicit evaluate-only override, never a permissive training load.

### Step 1 (v4a): time conditioning, the fade fix

**Result 2026-11-10 (runs/ar_v4a_a, runs/ar_v4a_b; 20k updates each, about
70 min per run including evaluation and exports, 2.6 GB peak):**

| | Full-val CE | Uncond. mean quiet | Uncond. > 25% | 2nd-half mean | Cont. mean |
|---|---|---|---|---|---|
| v3 best (52.5M, reference) | 4.095 | 6.4% | 12.5% | 7.8% | 2.3% |
| A, control (20.5M) | 4.213 | 18.7% | 27.1% | 24.1% | 7.8% |
| B, time conditioning | 4.280 | 10.8% | 18.8% | 14.8% | 4.6% |
| B with ending ramp | | 17.0% | 33.3% | 26.1% | |

- B fades less than A on the same seeds, but misses the acceptance limits
  (2% mean, no sample above 25%).
- B's CE is 0.067 worse than A's, against the expectation. Seed-to-seed spread
  at this size is not measured (B's extra tables also change the initial
  weights), so this may be noise; not yet explained.
- The ending ramp raises fades only modestly (10.8% to 17.0%), so the model uses
  the "remaining" signal weakly. Edge weighting makes near-end crops rare,
  which may starve the low "remaining" buckets.
- No memorisation flags in A or B.
- Not accepted. Step 2 should not assume this conditioning as designed.

**Diagnosis 2026-11-10 (evaluation only; `bench/ar_v4_diagnose.py`,
`runs/harness/v4a_diagnosis/report.json`).** Validation CE on 1,911 windows
(each song at 0/.1/.5/.9/1 of its range, so starts and ends are covered); the
.1/.5/.9 subset is in the "standard" column.

| Conditioning input given to B | Standard | All windows |
|---|---|---|
| A, control | 4.211 | 3.965 |
| B, true positions | 4.279 | 4.028 |
| B, "remaining" forced to 60+ | 4.278 | 4.028 |
| B, "remaining" forced to unknown | 4.279 | 4.028 |
| B, generation default (both 60+) | 4.279 | 4.028 |
| B, positions shuffled between windows | 4.279 | 4.029 |
| B, both tables replaced by their mean row | 4.280 | 4.029 |
| B, "remaining" forced to 0–5 s | 4.287 | 4.036 |
| B, both tables zeroed | 8.870 | 9.040 |

- **B does not use the time signal.** Wrong, shuffled or averaged positions cost
  at most 0.001 CE. In the last 5 s of a track, true "remaining" scores 2.777
  and "remaining 60+" scores 2.776. Only forcing "0–5 s" everywhere moves it
  (+0.008).
- **The tables became a constant offset.** Rows have norm about 0.15 and cosine
  0.96–0.99 with each other (0.75 for the 0–5 s rows); the part that differs
  between buckets has norm 0.02–0.03 (0.08 for 0–5 s), against about 0.56 for
  the token input. The model depends on the offset (zeroing it breaks the
  model) but not on which bucket is given.
- **B's CE deficit is the same everywhere:** +0.04 to +0.07 in every "remaining"
  and "elapsed" bucket, growing with codebook (+0.01, +0.05, +0.08, +0.11).
  It is not confined to track ends.
- **The deficit is in training too, from the start.** On identical batches B's
  train CE is +0.18 over updates 1–2,000, +0.12 at 10k and +0.07 at 20k
  (standard error 0.0003). A plausible cause, not tested: at initialisation the
  two tables (norm 0.55 summed) outweigh the token input (0.39), so B starts
  with a diluted input. Seed-to-seed spread is still unmeasured.
- **The fade differences are within noise.** Paired on the 48 seeds, B minus A
  is −7.9 points with a 95% bootstrap interval of −16.7 to +0.6; ramp minus
  default is +6.2 (−0.6 to +13.5). The standard error of one 48-sample mean is
  3–4 points. B's default sampling gives both tables their 60+ rows, which are
  close to the mean row, so A (18.7%) and B (10.8%) are best read as two draws
  from near-identical models, not as an effect of conditioning.
- **The ramp has a weak effect on level, through the distinct 0–5 s row.** Level
  change from the first to the last 5 s of a clip, median: B default −5.1 dB,
  B with ramp −11.4 dB (54% of samples drop 10 dB or more, against 40%). Not
  tested for significance.
- **Real audio, scored like the harness** (validation codes decoded, 20 s):

  | Real clips | Mean quiet | Over 25% quiet | Median level change | Drop 10 dB+ |
  |---|---|---|---|---|
  | Mid-song, 60 s from both edges (129) | 0.6% | 0.8% | +0.4 dB | 7% |
  | Track start (382) | 3.6% | 2.4% | +10.0 dB | 1% |
  | Track end (377) | 3.8% | 1.6% | −14.9 dB | 80% |
  | v3 unconditional samples (48) | 6.4% | 12.5% | 0.0 dB | 17% |
  | A unconditional samples (48) | 18.7% | 27.1% | −6.9 dB | 38% |

  The 2% limit is realistic: real mid-song audio passes it. Real endings are
  rarely "quiet" by the −45 dB measure, because the 40 dB edge trim removes the
  silence (12.8% quiet in the last 5 s, 0.8% before that), but 80% of them drop
  10 dB or more. So the training data holds almost no silence: generated
  silence is the model continuing a downward level trend past anything it saw.
  The ending sanity check should use level change, not quiet fraction.
- Consequence: the harness at 48 samples cannot resolve differences under
  about 10 points. Use more samples (the cost is sampling time only) before
  judging any later fade fix.
- **Larger sample set, 2026-11-10** (`runs/harness/v4a_a_t1_n144`,
  `v4a_b_t1_n144`; 144 unconditional and 48 continuations per run, same
  settings, no memorisation check; the first 48 unconditional seeds reproduce
  the earlier figures exactly):

  | | Uncond. mean quiet | Uncond. > 25% | 2nd-half mean | Cont. mean (48) |
  |---|---|---|---|---|
  | A, control | 13.4% | 20.8% | 19.0% | 4.0% |
  | B, time conditioning | 9.3% | 13.9% | 13.3% | 4.2% |

  Paired B minus A, unconditional: −4.1 points, 95% bootstrap interval −8.6 to
  +0.5 (B better on 46 seeds, worse on 35, tied on 63). Continuations: +0.2
  (−3.7 to +4.1). The gap halved from the 48-sample figure and still includes
  zero. By block of 48 seeds A scores 18.7%, 12.8%, 8.6% and B 10.8%, 9.4%,
  7.6%, so the first 48 seeds were an unlucky draw for A. Standard error of a
  144-sample mean is about 2 points. Cost: about 3–4 minutes per run on the
  GPU. (The 144 continuation prompts are a different, denser set of validation
  songs than the earlier 24, so those figures are not comparable with the
  earlier table.)
- Why CE training ignores the signal (interpretation): with the preceding audio
  given, position adds almost nothing to next-token prediction, so the tables
  get almost no gradient. Fades at sampling time are a compounding-error
  effect that teacher-forced CE does not see.

**Follow-up, run C: no track endings in training (started 2026-11-10,
`configs/ar_v4a_c.json`, `runs/ar_v4a_c`).** Run A's recipe, seed and schedule
with one change: the soft end ramp (`edge_end_seconds` 20) is replaced by a hard
cutoff, `exclude_end_seconds` 30, so no training crop reaches the last 30 s of
its recording. Run A is the control.

- Hypothesis: the model learns "a falling level keeps falling" from real
  endings, and generation has no track end to stop it. Without endings in
  training, unconditional fades should drop well below A's 13.4%.
- Why 30 s. Level in the last 60 s of 323 validation tracks (90 s or longer,
  uncapped), relative to their level 60–40 s before the end: the median track
  is 1 dB down at 20 s, 6 dB at 10 s and 28 dB at 1 s before the end. The
  final decline starts more than 20 s before the end in 24% of tracks and more
  than 30 s before it in 6%.
- Cost in data: 54.0 h of the 285.2 training hours (18.9%) are never seen (the
  30 s tails, plus 67 recordings under 50 s, 0.4 h). A 20 s cutoff would cost
  36.1 h (12.6%).
- Run A already saw few endings: 10.9% of its crops ended within 20 s of a
  track end and 1.3% within 5 s.
- Judge on the harness at 144 unconditional samples, against A's 13.4% (standard
  error about 2 points). Validation CE near track ends is expected to be worse
  than A's and is not the criterion.
- The model cannot produce endings; a fade-out is applied afterwards.
- **Result 2026-11-11** (`runs/harness/v4a_c_t1_n144`; 20k updates in 58 min of
  training, 2.8 GB peak; 144 unconditional samples, 48 continuations, same
  seeds as the A and B n144 sets):

  | Unconditional (144) | A | B | C |
  |---|---|---|---|
  | Mean quiet | 13.4% | 9.3% | 12.5% |
  | Over 25% quiet | 20.8% | 13.9% | 20.1% |
  | Second-half mean quiet | 19.0% | 13.3% | 13.6% |
  | Fades to quiet (last 5 s mostly quiet, first 5 s not) | 16.7% | 11.8% | 7.6% |
  | Level drops 10 dB+ from first to last 5 s | 29.2% | 30.6% | 13.2% |
  | Median level change, first to last 5 s | −4.0 dB | −4.2 dB | +1.0 dB |
  | Starts quiet (first 2 s mostly quiet) | 1.4% | 2.1% | 7.6% |
  | Quiet share by 5 s quarter | 5 / 11 / 20 / 19% | 4 / 7 / 11 / 15% | 10 / 13 / 15 / 13% |

  - **Fade-outs roughly halved.** Paired C minus A: fades to quiet −9.0 points
    (95% bootstrap interval −16.0 to −2.1); 10 dB drops −16.0 points (−25.0 to
    −6.9); mean level change +7.9 dB (+4.9 to +11.1). C's level no longer
    trends down across a clip.
  - **Mean quiet did not improve** (C minus A −0.8 points, −5.2 to +3.6),
    because C has more clips that are quiet from the first seconds and stay
    quiet (7.6% against 1.4%). Cause not investigated. So the plain quiet
    fraction hides the change; report fades and quiet starts separately.
  - Still above the limits (2% mean, none above 25%).
  - Full-validation CE 4.223 against A's 4.213 (per codebook 3.17 / 4.17 /
    4.60 / 4.96). Validation includes endings C never trained on, so a small
    loss was expected.
  - Continuations: 3.6% mean quiet against A's 4.0% (no difference). No
    memorisation flags.
  - Reading: track endings in the training data cause about half of the
    fade-outs at this size. The rest, and the quiet starts, have another
    cause.
- **Quiet starts checked 2026-11-11: sampling noise, not an effect of the
  cutoff.** A second set of 144 unconditional samples per run with seed 5000
  (`runs/harness/v4a_a_t1_seed5000`, `v4a_c_t1_seed5000`) reverses it: A starts
  quiet in 7.6% and C in 3.5%. Pooled over 288 samples per run:

  | Unconditional (288) | A | C | C minus A, 95% interval |
  |---|---|---|---|
  | Mean quiet | 17.5% | 11.1% | −6.4 (−9.8 to −3.1) |
  | Over 25% quiet | 28.5% | 17.0% | −11.5 (−17.4 to −5.6) |
  | Fades to quiet | 20.1% | 7.6% | −12.5 (−18.1 to −6.9) |
  | Level drops 10 dB+ | 31.9% | 14.9% | −17.0 (−23.6 to −10.4) |
  | Starts quiet | 4.5% | 5.6% | +1.0 (−1.7 to +4.2) |
  | Median level change | −4.6 dB | 0.0 dB | |

  - With 288 samples C is better than A on mean quiet as well as on fades.
  - Training crops open quiet equally rarely under both schedules (first 2 s
    mostly below −45 dB in 0.9% of A's crops and 0.8% of C's; 2,000 decoded
    crops each), and crops starting within 5 s of a track start are 1.7% (A)
    and 2.4% (C).
  - Generated clips start quiet about five times as often as training crops do
    (about 5% against 0.9%), in both runs, and open quieter overall (median
    first 2 s −21 to −24 dB against −16 dB for real crops). Most quiet-start
    clips are not silent in the first 0.25 s; they collapse within 2 s, and
    about half recover later. This looks like the same collapse as the fades,
    happening early. Cause not established.
  - **Sample sets vary more than their standard error suggests:** A's mean
    quiet is 13.4% on seed 2026 and 21.7% on seed 5000 (144 each, standard
    error about 2 points each). Treat single 144-sample figures with caution
    and compare runs paired on the same seeds, pooling several seed sets.

**Run D, hybrid end weighting (coded 2026-11-11, not trained;
`configs/ar_v4a_d.json`, `Train_V4a_D.cmd`, `runs/ar_v4a_d`).** Run A's recipe
with `exclude_end_seconds` 15, then an S-curve (`edge_end_seconds` 20) rising
from `edge_end_floor` 0.05 at the cutoff to full weight 35 s before the track
end. `edge_end_floor` is new: the end ramp's own floor, defaulting to
`edge_floor`. Purpose: keep most of C's fade reduction at about half its data
cost.

| Share of training crops ending within | 10 s | 15 s | 20 s | 25 s | 30 s | 35 s of the track end |
|---|---|---|---|---|---|---|
| A (soft ramp, floor 0.25) | 3.4% | 6.7% | 10.8% | 15.2% | 19.5% | 23.9% |
| C (hard cutoff 30 s) | 0 | 0 | 0 | 0 | 0 | 6.1% |
| D (hybrid) | 0 | 0 | 0.6% | 2.7% | 6.5% | 11.7% |

(20,000 simulated crops per schedule.) D never sees the last 15 s: 27.1 h of
the 285.2 training hours (9.5%), against C's 54.0 h (18.9%); 54 recordings
drop out. The 15–35 s zone is seen, but less often than in A. Untested: whether
the early part of a fade, seen rarely, brings fades back. Judge against A and C
on the same seed sets (2026 and 5000, 144 unconditional each).

**Next session: A2 and D on the grown corpus (planned 2026-11-11, not started;
`configs/ar_v4a_a2.json`, `configs/ar_v4a_d.json`, `Train_V4a_A2_D.cmd`).**

Corpus for this session (reassembled 2026-11-11, fingerprint `d41d74aa…`):
382.0 unique hours in 7,616 groups; training 341.7 h (6,810 groups, about 246M
tokens), validation 19.0 h (394), test 21.3 h (412). Changes since runs A to C
(285.2 training hours): 201 chillstep recordings added (the `chillstep` folder
is now 26.6 h, 7%), and the length cap raised from 20 to 60 minutes with 18
loops and self-repeating mixes held at 20 minutes or one playlist pass
(`configs/encodec_v2_cap_overrides.json`); 45 recordings remain capped. Section
1's corpus table predates this.

Why two runs: A and C trained on the old corpus, so D alone could not separate
the end weighting from the data change.

- **A2, control:** run A's config unchanged except the output folder
  (`runs/ar_v4a_a2`). Same model, seed and schedule.
- **D:** as described above (cutoff 15 s, S-curve from 0.05 over the next 20 s).
- Same 20.5M model for both, 20k updates each. *Estimate* from A and C: about an
  hour of training per run, under 3 GB peak. 20k updates is about 5.2 passes
  over the 341.7 training hours (6.2 on the old corpus).
- `Train_V4a_A2_D.cmd` runs A2 then D, at most 90 minutes each per launch, and
  resumes either if run again. It waits for the user's readiness.

After training (short announced GPU checks, no training):

1. Harness on both `best.pt` files, T 1.0 / top-k 250, 144 unconditional and 48
   continuations, seeds 2026 and 5000, memorisation check on the 2026 set:
   `python -m bench.ar_v4_harness --checkpoint runs/ar_v4a_<run>/best.pt --out
   runs/harness/v4a_<run>_t1_n144 --unconditional 144 --continuations 48`
   (add `--seed 5000 --no-memorisation` and a `_seed5000` folder for the second
   set). About 3–4 minutes per set.
2. Full-validation CE for both from their `selection.json`. For reference only,
   re-measure v3 `best.pt` and the old A on the new validation split with
   `src.ar.evaluate --other-dataset`; 4.095 and 4.213 were measured on the
   383-group split and are stale.

How to read it:

- **D against A2**, paired on the same seeds and pooled over both seed sets:
  fades to quiet, level drops of 10 dB or more, median level change, mean quiet,
  quiet starts. D is worth keeping if it holds most of C's reduction (C minus A
  was −12.5 points on fades to quiet, 288 samples); the old C is only an
  indirect reference because its corpus differs.
- **A2 against the old A** is a rough read on the data change, including
  whether unconditioned chillstep raises out-of-place drum events. That part is
  judged by listening to the exported samples; the harness does not measure it.
  CE is not comparable between them unless both are scored on the same
  validation split (step 2 above).
- Neither run is a model to keep.

**Result 2026-11-11** (`runs/ar_v4a_a2`, `runs/ar_v4a_d`; harness folders
`runs/harness/v4a_{a2,d}_t1_n144` and `_t1_seed5000`). Both finished 20k updates
and selected step 20k. Full-validation CE (1,182 windows): A2 **4.229**, D
**4.232**. Neither flagged memorisation. Pooled over both seed sets (288
unconditional, 96 continuations per run); "fade to quiet" here means more than
25% quiet in the second half, and level change is the last 5 s minus the first
5 s after the prompt:

| Unconditional | A2 | D |
|---|---|---|
| Mean quiet | 7.0% | 8.9% |
| Fades to quiet | 11.1% | 12.8% |
| Drops of 10 dB or more | 22.6% | 13.2% |
| Median level change | −1.8 dB | −0.9 dB |
| Any quiet | 33.0% | 26.4% |

Continuations: fades 3.1% vs 6.3%, drops of 10 dB or more 22.9% vs 15.6%,
median −3.2 vs −2.1 dB, mean quiet 1.8% vs 2.8%. Paired unconditional fades:
25 only in A2, 30 only in D, 7 in both.

Reading: D halves gradual level drops but does **not** reduce fades to silence,
so it does not hold C's −12.5-point reduction. End weighting alone is not the
fix; the fades that reach silence appear unaffected by how much the last 35 s
are weighted. Not yet done: listening to the samples, and re-scoring v3 and the
old A on the new validation split.

**Full-size rerun of v3's recipe on this corpus, 2026-11-11** (`configs/ar_v3r.json`,
`Train_V3r.cmd`, `runs/ar_v3r`; harness `runs/harness/{v3,v3r}_t1_n144` and
`_t1_seed5000`; v3 re-scored in `runs/harness/v3_best_val_ce_d41d.json`). v3's
config unchanged except the output folder, so only the data differs (341.7 h
against 165.6 h). 20k updates in 2 h 7 min, 5.35 GB peak; selected step 20k.

| | v3 `best.pt` | v3r |
|---|---|---|
| Full-validation CE (1,182 windows, this split) | 4.103 | **4.033** |
| Per codebook | 3.11 / 4.06 / 4.45 / 4.79 | 3.02 / 3.99 / 4.39 / 4.74 |
| Train CE, last 1,000 updates | 3.827 | 4.023 (train/val gap about 0.01) |
| Uncond. mean quiet (288) | 6.3% | 5.2% |
| Uncond. fades to quiet | 10.8% | 8.0% (−2.8, −7.3 to +1.7) |
| Uncond. drops of 10 dB+ | 17.4% | 9.4% (−8.0, −13.2 to −2.8) |
| Uncond. median level change | −1.6 dB | −0.5 dB |
| Continuations (96): mean quiet / 10 dB drops | 4.6% / 18.8% | 2.0% / 9.4% |
| Memorisation flags | 0 | 0 |

Same seeds, paired, intervals are 95% bootstrap. Level is power over the 5 s
segments after the prompt (this counts A2's 10 dB drops as 18.8% where the
earlier table says 22.6%). Reading: more data alone lowers CE by 0.07 on the
same split and removes the overfitting gap, so this model size is no longer
data-limited at 20k updates; gradual level drops roughly halve, fades to
silence fall only within noise. The codec check in `src.ar.evaluate
--other-dataset` and the harness now ignores the corpus length cap
(`max_seconds_after_trim`), which differs between v3 and this corpus.

Listening verdict (user, 2026-11-12): v3r's continuations sound good and it is
slowly learning structure; random drum/pad drop-ins no longer happen. So CLAP
conditioning (step 2) is no longer needed as a fix and becomes optional
steering. Next: continue v3r on 30 s crops (explicit warm start, new run
folder), then the larger model.

**30 s continuation of v3r, 2026-11-12** (`configs/ar_v3r_30s.json`,
`Train_V3r_30s.cmd`, `runs/ar_v3r_30s`; new `init_from` config field: explicit
warm start, fresh optimizer, strict model/codec/dataset match). 8k updates from
v3r `best.pt`, 300 warmup, peak LR 1e-4 to 1e-5, 30 s crops; 7.1 GB peak, about
0.53 s per update. Selected step 8k.

Validation CE by 5 s position in the window (1,182 windows each;
`runs/harness/v3r_vs_30s_position_ce.json`):

| | Overall | 0–5 | 5–10 | 10–15 | 15–20 | 20–25 | 25–30 s |
|---|---|---|---|---|---|---|---|
| v3r, 20 s windows | 4.033 | 4.064 | 4.034 | 4.034 | 3.998 | | |
| 30 s model, 20 s windows | **3.964** | 4.002 | 3.965 | 3.963 | 3.925 | | |
| v3r, 30 s windows | 4.212 | 4.049 | 4.039 | 4.075 | 4.078 | 4.180 | 4.847 |
| 30 s model, 30 s windows | 3.978 | 3.986 | 3.969 | 4.002 | 4.003 | 3.983 | 3.924 |

- On 20 s windows the gain (−0.069) is even across positions, so it comes from
  the extra 8k updates, not from longer context.
- The 30 s model handles 20–30 s positions (v3r breaks down past 25 s), but
  late positions are only slightly better than early ones (20–30 s about 3.95
  against 10–20 s about 4.00). Evidence that the extra context is used is weak.
- Harness at 20 s, paired with v3r on both seed sets: unconditional mean quiet
  5.2% → 8.1% (+3.0, +0.8 to +5.2), fades to quiet 8.0% → 12.5% (+4.5, 0.0 to
  +9.0), drops of 10 dB+ 9.4% → 17.0% (+7.6, +2.1 to +13.2). Continuations
  unchanged (2.0% → 2.2% mean quiet). No memorisation flags. Interpretation, not
  tested: a 30 s crop of a short track reaches a track end more often, so the
  model sees more endings.

**Large model, 2026-11-13** (`configs/ar_v4_large.json`, `Train_V4_Large.cmd`,
`runs/ar_v4_large`). 125.9M parameters (width 768, 16 layers, 12/6 heads, FF
2304), 30 s crops, `exclude_end_seconds` 30, otherwise v3's recipe; 20k updates
from scratch over three launches, about 0.94 s per update, 12.0 GB peak.
Selected step 20k (candidates 17.5k–20k within 0.006).

| Validation CE (1,182 windows) | 20 s windows | 30 s windows | 0–5 / … / 25–30 s |
|---|---|---|---|
| v3r (52.5M, 20 s) | 4.033 | 4.212 | 4.05 / 4.04 / 4.08 / 4.08 / 4.18 / 4.85 |
| 30 s continuation of v3r | 3.964 | 3.978 | 3.99 / 3.97 / 4.00 / 4.00 / 3.98 / 3.92 |
| Large | **3.945** | **3.958** | 3.97 / 3.95 / 3.98 / 3.98 / 3.96 / 3.90 |

- Train CE, last 1,000 updates: 3.712, so the train/validation gap is about
  0.25 (v3r: 0.01). The larger model is data-limited again.
- Fades, paired over both seed sets (288 unconditional): against v3r no
  difference (mean quiet 5.2% → 5.6%, fades 8.0% → 8.3%, 10 dB drops 9.4% →
  12.5%, all intervals include zero); against the 30 s continuation, mean quiet
  8.1% → 5.6% (−2.5, −4.9 to −0.2). So the 30 s end cutoff cancels the extra
  fades that 30 s crops brought, but does not go below v3r.
- Continuations: 1.7% mean quiet. No memorisation flags.
- Reading: 2.4× the parameters bought 0.02 CE over the 30 s continuation of
  v3r, with a growing overfitting gap. More data, not size, is again the limit.

Not covered by this session: step 2 (CLAP conditioning) is still unwritten, and
step 4's gate is 18 unique hours away.

One session holding a small A/B pair, on the current corpus (revised 2026-11-10;
the earlier draft proposed a single full-size run).

Why a pair: the data also changed (285 h against 165.6 h), so a full-size v4a
could not be compared cleanly with v3. Fades come from the missing position
signal, not from capacity, so a small model can answer the question, and two
small runs fit in the time of one full-size run.

- **Model for both runs** (*proposed*): width 384, 8 layers, about 20M
  parameters (*estimate*, not computed from the layer shapes). Head counts and
  FF width to be set when the config is written. Everything else as the v3
  recipe: 20 s crops, 20k updates, edge weighting.
- **Run A, control:** unconditioned.
- **Run B:** time conditioning as described below. Same seed, data and
  schedule as run A.
- *Estimate*: a bit over an hour each, so both fit in one 3-hour session. Time
  the first 500 updates of run A before committing to the pair; if the pair
  does not fit, run B takes a second session.
- Each run is a new config and a separate run directory. Neither replaces the
  full-size recipe.
- Limits: neither run is comparable with v3's CE, and neither is a model to
  keep. A fix proven at this size could behave differently at full size; step
  2's harness results are the check on that.
- No full-size v4a run follows. Step 2 (v4b) includes time conditioning and is
  the first full-size model on the new corpus.

The conditioning itself:

- For each input step, compute seconds since the track start and seconds until
  the track end from the crop descriptor (`start`, group `frames`).
- Bucket both, proposed: 0–5, 5–15, 15–30, 30–60, 60+ s. "Remaining" gets one
  extra bucket, *unknown*, for the 102 capped recordings, whose true end was cut
  off.
- Two small embedding tables, summed and added to the input through the existing
  `input_bias` argument of `AudioAR.forward` (`src/ar/model.py`). The shared
  forward stays the only predictor.
- Generation default: "remaining" held at 60+, "elapsed" starting mid-song. An
  explicit option ramps "remaining" down to zero to produce a real ending.
- Checkpoints: a new model-config field, strict loading as today. v3 checkpoints
  keep loading as unconditional models.
- Tests: bucket boundaries, capped recordings map to *unknown*, cached and
  noncached equivalence with conditioning, prompt coordinates still forced,
  validation uses true positions.

Proposed acceptance on the step 0 harness, T 1.0 / top-k 250, "remaining" 60+:

- run B: mean unconditional quiet fraction at most 2%, no sample above 25%, and
  clearly below run A on the same seeds;
- run B's full-validation CE no worse than run A's (some gain is expected simply
  because the model is given more information);
- with the ending ramp, run B's samples do fade (sanity check that the signal is
  used).

v3 `best.pt` re-measured on the current validation split (4.099 on the previous
one) stays the bar for the full-size model in step 2, not for this pair.

### Step 2 (v4b): track-level CLAP conditioning with guidance, longer crops

Two sessions (*estimate*: 30 s crops cost about 1.5× per update, so 20k updates
is roughly 4.7 h).

What CLAP is: a pretrained model with an audio encoder and a text encoder that
map into one space, so a clip and its description land close together.

- **Embeddings.** One 512-number vector per recording: the normalised mean over
  10 s windows. Candidate: the LAION-CLAP music checkpoint (exact file name and
  licence to be verified). Stored as a sidecar file that references the dataset
  fingerprint; the code cache is not rewritten. Embedding the corpus is a
  one-off GPU job to be announced. The trainer reads cached vectors only, so
  CLAP stays out of the trainer dependency graph.
- **Model.** A bias-free linear projection from 512 to the model width, added at
  every step alongside the time conditioning. A learned "none" vector replaces
  it for about 15% of training examples. Small Gaussian noise on the vector
  during training, so text embeddings (which sit slightly apart from audio
  embeddings) are tolerated.
- **Guidance at sampling.** Two forward passes with separate caches:
  `logits = none + g × (with − none)`, `g` tuned in roughly 1.5–3. Sampling
  speed halves.
- **Use.** A reference track ("more like this"), a text description, or "none"
  for unconditional sampling. Text prompts will be less precise than audio
  references and will only work for descriptions resembling the corpus.
- **Crops.** 30 s (1,500 frames; the context limit of 2,304 allows up to 46 s).
  Also evaluate on the existing 20 s validation windows so CE stays comparable.
- **Reporting.** Validation CE with the true vector and with "none". The "none"
  figure is the one that compares with v3 and v4a.
- **Tests.** `g = 1` equals the conditional pass; cached/noncached equivalence
  for both branches; "none" is used whenever no vector is supplied.

Proposed acceptance (revised: there is no full-size v4a to compare with):

- with "none", full-validation CE below v3 `best.pt` re-measured on the current
  validation split, and the step 1 fade limits met at full size;
- with a reference vector, listening judges palette consistency (fewer
  out-of-place events) better than the same seeds sampled with "none".

Small models may also be used here for cheap choices such as the guidance
scale range or the "none" rate, on the same pair pattern as step 1.

### Step 3: data

Target: 400–500 unique hours or more before any larger model. Count unique
hours (the manifest's groups), not the encoded total in `complete.json`, which
includes exact duplicates.

Where that stands: 319 unique hours, 81 short of the gate. Recovering capped
audio would close up to 40 h of that without new downloads, leaving roughly 40 h
or more to collect.

Cleanup of the mistaken folder (done 2026-11-10):

- The user moved `dreamscape - 23;00 04⁄07` out of `train_data` and the same
  `src.ar.encode` command was rerun. It reported 445 sources removed, reused all
  6,823 finished recordings, encoded nothing and reassembled the manifest.
- Unique hours (300.0 at the time), the 6,704 groups and the split sizes were
  unchanged by it. The encoded total dropped from 329.2 h to 304.4 h.
- The 890 orphaned per-recording files it left in
  `data/encodec_corpus_v2/songs` (445 arrays and their records, 34.5 MB) were
  deleted afterwards. `cache.bin` and `cache.index.json` still match the
  manifest's hashes.
- The user then added 579 recordings (19.5 h, 19.3 h unique) and re-ran the
  encoder, giving the figures in section 1.

Changes to the existing corpus:

- **Recover capped audio.** Replace the 20-minute truncation with a
  sampling-weight cap (weight proportional to min(duration, 20 min), crops drawn
  from the whole recording). Up to 40.2 h comes back without long mixes
  dominating. Detect true loops first (code self-similarity at a lag) and keep
  those capped. This changes the encoder settings, so it needs a new corpus
  directory or a per-recording override; decide before encoding.
- **Prefer longer tracks.** The median is still 124 s after the new material, so
  a large share of each track is intro or fade. Tracks of 3–6 minutes and
  long-form albums give more body and more sections. This should steer the
  remaining 40–80 h.
- **Slowed/reverb uploads.** Now 27.5 h, 3 h of it from the latest additions. Where the original is also present the
  slowed copy is a near-duplicate the exact-duplicate grouping cannot see.
  Proposed: stop adding them; whether to drop the existing ones is an open
  question.
- **Source balance (optional).** Temper per-source sampling so one uploader does
  not set the style. To be decided; it is a sampling change, not a cache change.

New sources (licences to be checked per release; none verified here):

- Internet Archive netlabels, often lossless and bulk-downloadable: Earth
  Mantra, Treetrunk, Webbed Hand, Dark Winter, Kahvi Collective, Free Floating
  Music.
- Creative Commons artists: Stellardrone, Chris Zabriskie, Kai Engel, Scott
  Buckley, Lee Rosevere, Kevin MacLeod.
- Tagged sets: MTG-Jamendo and Free Music Archive have ambient, chillout,
  downtempo and drone tags. The full archives are hundreds of GB; download by
  tag.
- The user's own collecting: dark ambient, drone, space ambient, psybient,
  future garage, wave, calm game soundtracks. Favour original uploads over
  slowed/reverb re-uploads.

**Chillstep.** Add it, but only together with step 2. Unconditioned, it would
make the random-drum problem worse. Conditioned, it adds music with clear bar
structure in a nearby sound world, and beatless ambient can still be requested.
Future garage is the natural bridge (82 øneheart tracks are already present).
Proposed: keep it under about a third of total hours. Creative Commons
chillstep is thin, so it will mostly come from the user's side.

**Augmentation (later).** Varispeed of ±1–2 semitones written to a separate
train-only cache. The manifest already supports train-only variants.

### Step 4: larger model, only with more data

- Gate: corpus at 400 unique hours or more (319 on 2026-11-10), steps 1 and 2
  accepted.
- Proposed: width 768, 16 layers, about 126M parameters (computed from the
  layer shapes), dropout 0.1.
- *Estimate*: about 2.4× v3's cost per update; with 30 s crops, 20k updates is
  roughly 11 h, four sessions.
- **Memory is unverified.** v3 peaked at 5.3 GB. Scaling by width, depth and
  crop length suggests 13–14 GB of the 16 GB (*estimate*). Measure the peak in a
  short announced check before the first session. If it does not fit, use a
  smaller batch with more accumulation and the same effective batch, decided
  before the run starts, never changed on OOM.
- No EMA: the averaged checkpoint gave 3.929 against 3.931.

### Step 5: long-form generation (inference only)

- Sliding-window sampling for multi-minute output: carry the last seconds over
  as the prompt for the next window.
- Keep each window no longer than the training crop; positions beyond it were
  never trained.
- Time conditioning makes this natural: "elapsed" keeps counting, and
  "remaining" ramps down only at the very end.

### Later bets

- **Stereo.** Matters a lot for ambient; EnCodec-32k is mono.
- **Codec ceiling.** Listen to codec-only reconstructions of sustained pads. If
  the codec is the weakest link, modelling gains will not be audible.

## 5. Order of sessions

1. Remove the mistaken duplicate folder and reassemble. Done 2026-11-10.
2. Step 0 harness and the v3 baseline (short announced GPU checks, no
   training). v3's CE was 4.099 on the previous validation split and needs
   re-measuring on the current one.
3. **Session 1:** the small A/B pair (control and time conditioning) on the
   319 h corpus. Judge fades on the harness. It is a single session, so a later
   corpus update does not strand it.
4. In parallel: gather the remaining 40–80 h (longer tracks first), decide the
   cap change, run the CLAP embedding pass.
5. Re-encode and reassemble the corpus once gathering is finished. The corpus is
   then frozen for the multi-session runs.
6. **Sessions 2–3:** v4b on the grown corpus (CLAP, guidance, 30 s crops). It can
   start on the 319 h corpus if gathering stalls, but then the corpus must stay
   frozen until v4b finishes.
7. **Sessions 4+:** the larger model, once the corpus passes about 400 unique
   hours.

Time budget (all scaled from v3's 20k updates in about 3 h; only that figure is
measured):

| Part | GPU time | Sessions |
|---|---|---|
| Step 0 harness and v3 baseline | under an hour (*guess*; sampling speed not measured) | none, short checks |
| Step 1 small A/B pair | about 3 h (*estimate*) | 1 |
| CLAP embedding pass | under an hour (*guess*, not timed) | none |
| Cap-change re-encode | short for the 102 capped recordings; a full pass over about 360 h if a new directory is used | none |
| Step 2, v4b | about 4.7 h (*estimate*) | 2 |
| Step 4, larger model | about 11 h (*estimate*) | 4 |

About 19 h of training in seven sessions. Training time depends on the number
of updates, not on corpus size. At 20k updates the model now sees the data
about 6.2 times; if validation CE is still falling at 20k, extending a run costs
half its figure per extra 10k updates. Calendar time is set by gathering the
remaining music and by the coding between runs, not by the GPU.

## 6. Rules to update when implementing

These lines in `AGENTS.md` and `README.md` describe v2/v3 and must be revised in
the same change that implements the corresponding step, not before:

- "unconditional delayed-parallel AR runtime" (steps 1 and 2 add conditioning);
- "No artist CFG, EMA, melody loss, smoothing, or curriculum in v2" (step 2 adds
  guidance; EMA, melody loss, smoothing and curriculum stay out);
- "first 20 minutes" in the corpus description (step 3, if the cap changes).

## 7. Open questions

- Is solo piano in scope? Lucas King alone is 20.5 h, 6% of the corpus.
- Keep or drop the 27.5 h of slowed/reverb uploads?
- Size of the small model for the step 1 pair (proposed width 384, 8 layers).
- How much chillstep relative to ambient?
- Corpus size target, and whether source balancing is wanted.
- New corpus directory or per-recording override for the cap change.
