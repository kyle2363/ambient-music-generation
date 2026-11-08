# Oracle slow-guide continuation experiment

Status: the authorized 5,000-update ceiling and blind exports are complete.
At 2,000 the user found the audio hard to judge and described someone smashing
a piano; this was not a clear musical win. At the user's request, the same
experiment resumed for 3,000 more updates. Training is now stopped at 5,000.
Correct guidance still improves feature matching versus controls, but its
feature matching did not improve from 2,000 to 5,000. Musical quality remains
a human listening decision. Reference audits are real DAC reconstructions and
synthetic guide sketches, not model continuations.

Latest results: `runs/ar_guided/listening_5000/findings.md`; anonymous playback:
`blind/index.md`, `blind/quartets.md` and `blind/reel.wav` inside that directory.
Keep `answer_key.json` and the feature report closed until scoring if listening
blind. The final checkpoint is `runs/ar_guided/last.pt` or `step_005000.pt`;
`step_002000.pt` and the first listening panel are preserved. Training loops
took 329.0 seconds initially and 438.8 seconds for the extension, used 435.9MiB
peak allocated GPU memory and reached all 2,575 training sources. Each listening
panel has 56 entries at two seeds. `runs/ar_guided/progress_2000_5000/blind/`
adds 14 blind, order-balanced A/B pairs of the correct-guide outputs; only the
checkpoint changes. Its `index.md` links tails and prompt-plus-continuation files.

Correct-guide continuation CE improved from 4.604 to 4.242, but generated-tail
RMS error was 2.023 then 2.096dB, and pitch-class similarity was .775 then .739.
The unchanged baseline exports match bit for bit across all 14 observations.
These measurements cannot establish or replace the user's musical-quality verdict.

The user's listening verdict supersedes the pending line in the prefix-two
review: neither earlier pilot produced a clear musical improvement, including
Snowfall. Snowfall is training material and is not used in this experiment's
held-out panel. Existing runs and checkpoints remain preserved.

## Question and controlled change

Does a correct rough future pitch/energy guide make a six-second continuation
carry a recognizable pulse, pitch movement, or swell across a two-second real
prompt? Matching supplied features alone does not establish this.

`src/ar_guided/` is a separate experiment and checkpoint type. It starts from
scratch, using the two-book pilot's width 256, six layers, eight query/four KV
heads, FF width 768, dropout .05, batch four and accumulation four. It predicts
only the first two DAC books. This is a deliberately limited audio-fidelity
ceiling; a negative result cannot rule out every possible guided architecture.

The only added trainable component is a bias-free linear projection of the
per-head aligned guide into the input embedding sum: 7,168 additional parameters,
5,778,176 total. The existing shared forward, delayed pattern, structural pads,
causal cache, sampler, prompt handling, losses and frozen codec are reused.
The unconditional forward's optional input bias defaults to absent; its state
dictionary and existing checkpoint loader remain unchanged. Guided checkpoints
have their own strict loader and cannot enter the unconditional loader.

This minimal change offers the current 250ms guide observation to each target
frame and lets causal attention retain previous observations. It does not expose
the entire future guide through a new cross-attention stack. Future information
inside the current bin is intentional oracle conditioning.

## Extraction, normalization, alignment

The reference is the original cache's eight-book, 24kHz mono DAC reconstruction,
without gain normalization. This avoids reimplementing uncertain old source
preprocessing. No continuation code is supplied to the generator.

* Divide each eight-second excerpt into 32 nonoverlapping 6,000-sample bins.
* Within each bin only, take a Hann STFT (FFT 2048, hop 256, centered with zero
  padding). Average power over time, retain 110–2200Hz, assign each FFT frequency
  to its nearest MIDI pitch class, sum power into C through B, then L1 normalize.
  This is a coarse spectral pitch-class profile, not melody transcription or F0.
  Silent bins have zero pitch profile. No STFT window crosses a guide-bin boundary.
* Energy is `20*log10(RMS)`, floored at -80dBFS. Subtract the training-bank mean
  and divide by training-bank standard deviation (minimum 1dB). Validation never
  contributes fitted statistics. Chroma is normalized separately per bin and
  has no fitted statistics. Append a presence bit; missing guide is all zeros.
* At input delayed row r, head k predicts raw frame r-k. Its guide is bin
  `floor(4*(r-k)/75)`. Invalid frame coordinates receive zero conditioning.
  In particular, row 150 gives book zero continuation bin 8 and book one prompt
  bin 7. Bins alternate 19/18 DAC frames as required by 75Hz versus 4Hz.

Training independently drops the whole guide with probability .25, drops just
bins 8–31 with probability .25, and retains it with probability .50. Choices
depend deterministically on seed, completed microstep and batch slot. There is
no guidance scaling, CFG, guide prediction, melody loss, or change to targets.

## Fixed bank and panel, frozen before outputs

`data/ar_guide_bank/plan.json` records the existing corpus fingerprint, codec,
recipe and every descriptor. One centered eight-second original crop per source
gives 2,575 training crops and 144 validation crops; three familiar validation
offsets are added, for 147 validation crops. Test crops are never decoded or
used. The original cache is read only. Corpus integrity hashing still covers the
existing whole cache file. No augmentation is used.

Training samples bank sources uniformly; descriptors and guide dropout are
deterministic. This fixed 5.72-hour training bank limits preparation cost but
reduces crop diversity versus earlier pilots. The old two-book pilot is listening
context, not an exposure-matched causal control. The three same-checkpoint guide
conditions are the causal comparison. Claims should stay within this bank and
model size. Bank items and metadata are hashed; checkpoints bind bank, codec,
data, config, implementation, optimizer, RNG and completed accumulation counters.

Before generating outputs, the CPU reference audit selected 12 additional
validation sources using seed 20261105, excluding the familiar sources. It chose
four by `continuation energy range / 6 + mean adjacent chroma L1 movement`.
All candidate diagnostics and the frozen seven descriptors are in
`data/ar_guide_bank/listening.json`. This selection sees reference features only.
It deliberately favors movement; it is not a random-corpus quality estimate.

`data/ar_guide_bank/audit/clip_N_reference.wav` and `clip_N_guide.wav` let the user
check the seven real excerpts against the extracted sketch. The sketch mixes
C4–B4 sine tones according to chroma and matches bin RMS, with 10ms edge fades.
It loses octaves, timbre and fine rhythm and is not a model output. `report.json`
contains every raw 250ms observation. Clips 0–2 are familiar; 3–6 are additional.
Measured movement is verified; audible usefulness remains a human check.

## Resource coordination and exact foreground commands

The user authorized these first-stage commands, which have now completed.
Any further sustained stage still requires resource coordination and the
listening gate. Run commands separately in the foreground; successful
preparation never launches training. Use only `.venv-ar`. For a fresh
reproduction, change the output directory in a copied config and use a fresh
listening directory; existing checkpoint/output guards deliberately reject
overwriting this run. `runs/ar_guided/experiment_source.zip` preserves the first
stage; `experiment_source_5000.zip` preserves the final code, configuration,
requirements and protocol.

```powershell
# Already completed: 15 bounded reference decodes on CPU; safe to repeat.
.\.venv-ar\Scripts\python.exe -m src.ar_guided.prepare --preview --device cpu

# Completed after readiness: resumable guide extraction, no training.
.\.venv-ar\Scripts\python.exe -m src.ar_guided.prepare --device cuda

# Completed after readiness: fresh experiment, stop at 2,000 for listening.
.\.venv-ar\Scripts\python.exe -m src.ar_guided.train --config configs/ar_guided.json --bank data/ar_guide_bank --device cuda --stop-after 2000 --max-wall-seconds 1800

# Explicit inference after training; a fresh output directory is required.
.\.venv-ar\Scripts\python.exe -m src.ar_guided.listen --checkpoint runs/ar_guided/last.pt --bank data/ar_guide_bank --out-dir runs/ar_guided/listening_2000 --device cuda
```

The actual RTX 5080 Laptop (16GB) calibration decoded two training crops and ran
two finite optimizer updates in 25.7 seconds. Codec peak allocation was 914MiB;
training peak was 436MiB, and cold throughput was .612s/update. No checkpoint
was retained. `runs/ar_guided_checks/gpu_smoke.json` contains measurements.
CUDA reservation/process memory exceeds allocated tensor memory. Budget roughly
2–4GB VRAM and 4–8GB host RAM; these are planning allowances, not measured peaks.
Allow 10–45 minutes for 2,722 bank decodes, up to 30 training-loop minutes for
the first review, and several minutes for the explicit listening export. These
are estimates from a short cold check, not sustained-throughput measurements.

The training deadline is checked at optimizer boundaries; it excludes initial
validation, bank verification and final serialization and can overrun by one
update plus periodic validation/save work. No background process or automatic
next stage is used. Preparation writes each crop atomically and is resumable.
Checkpoints save every 500 updates, at initial step zero and invocation exit;
three-condition teacher-forced continuation validation runs every 250 updates.
Ctrl+C or failure during accumulation leaves the latest saved completed boundary;
partial gradients are never resumed. OOM/nonfinite values fail without changing
batch size or architecture. Expect about 70MB per optimizer checkpoint and
roughly 150MB of listening WAVs per review; allow 1GB free disk.

If interrupted, explicitly resume **only this new experiment**, after readiness:

```powershell
.\.venv-ar\Scripts\python.exe -m src.ar_guided.train --config configs/ar_guided.json --bank data/ar_guide_bank --device cuda --resume runs/ar_guided/last.pt --stop-after 2000 --max-wall-seconds 1800
```

`--stop-after` means additional updates. Stop the initial review at 2,000 total,
adjusting this argument downward when resuming. Configured 5,000 is an absolute
ceiling, not authorization to continue. Review at 2,000; an inconclusive early
result may justify a separately coordinated extension to at most 5,000. No
extension or scaling occurs automatically, even if validation improves.

## Listening controls and outputs

All conditions preserve the same real first 150 code frames. Correct, shuffled,
and none preserve the same first eight guide bins. Correct gets the real tail;
shuffled permutes the same 24 joint pitch/energy observations in time (seeded,
nonidentity permutation); none zeros the continuation guide. Thus the shuffled
control preserves the tail's guide-value distribution, but loses chronology.
An abrupt shuffled guide can itself be disruptive; its result should be read
alongside the no-guide control, not as a standalone musical-quality measure.

At seeds 42 and 137 every clip uses temperature 1.15, top-k 250, top-p 1.0.
The same sampler seed is reset for every condition. All generate the same
coordinates with the same number of random draws and the same decode gain.
The frozen old two-book checkpoint at 5,000 is a fourth condition. No prompt-free
outputs or Snowfall samples enter this held-out decision.

The export writes:

* `blind/reel.wav`: 56 six-second tails with .5s gaps, anonymous IDs in order.
* `blind/NNN_tail.wav` and `NNN_full.wav`: generated six seconds and the full
  two-second-prompt-plus-six-second-continuation, respectively.
* `blind/scores.csv` and `instructions.txt`: score tails first, then use the full
  files to judge whether generated movement carries across the boundary.
* `answer_key.json`: separate condition mapping and reel cue offsets. Keep it
  closed until scoring. `diagnostics.json` is also unblinded and kept outside
  the blind directory.
* `references/`: matched real two-book and eight-book reconstructions.

Pitch cosine and RMS MAE are calculated over generated seconds 2–8 against both
the correct reference and the supplied guide, when present. Real two-book decoding
provides a feature-fidelity ceiling. Teacher-forced CE and feature metrics are
diagnostics; none decide whether audio sounds musical.

Predeclared practical listening gate: correct must beat **both** shuffled and
none by at least one overall rating point averaged across the two seeds on at
least four of seven clips, including two additional validation clips, with
recognizable boundary-carrying movement in those wins. Pulse, pitch movement,
swell and boundary carry use absent/uncertain/clear ratings; overall uses 0–4.
This is a small listening decision, not a significance claim. If the user hears
only feature imitation, or shuffled sounds as good, stop without scaling.

Only after a clear audible win, propose a separate small prompt-to-guide predictor:
freeze the audio generator, use the prompt's eight feature observations to
predict 24 future observations with a small GRU, and compare its guide against
oracle, shuffled and absent guide on the same fixed validation prompts. Predicting
the guide is not implemented or authorized by completing this experiment.

## Verification and remaining decisions

The full CPU AR suite passed 153 tests after adding guide tests; focused checks
also cover the final blind file packaging. Fixtures verify synthetic A-to-C pitch
and RMS changes, bin isolation, delayed boundary alignment, structural slots,
guide-control invariants, deterministic dropout, cached/full greedy equivalence,
causality, exact prompt coordinates, exact interrupted/resumed tiny training,
fresh-process safe checkpoint loading, bank tamper rejection, paired blinding,
and exact six/eight-second export cuts. The isolated `uv pip check` passed.
The short GPU check established finite plumbing only. No test-set evaluation or
old-run resumption was performed.

Completed: full bank extraction, new training through 5,000, both blind reels,
anonymous quartets, matched checkpoint A/B pairs and exact audio-format/duration
verification. The 2,000-update user assessment did not find a clear musical win.
Still pending: the user's final musical-quality decision at 5,000. No
prompt-to-guide predictor, further extension or larger run follows automatically.
