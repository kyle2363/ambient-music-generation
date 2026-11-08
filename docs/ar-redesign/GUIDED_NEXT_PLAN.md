# Next guided-model experiments

Prepared November 6, 2026. Status is planning only.

## Decision and evidence

The user reports that the guided model at 10,000 updates failed to improve audibly over 5,000. Treat that as a failed listening gate for the existing recipe. Retain the 5,000 checkpoint as the primary historical listening reference.

The extension used the same crop bank and architecture with a constant learning rate of 3e-5. Correct-guide validation CE was 4.2420 at 5,000, 4.2405 at 6,000, 4.2694 at 8,000 and 4.3000 at 10,000. Shuffled and absent-guide losses also rose. This is consistent with worsening generalization on the fixed validation windows. Inspect fixed training-window loss alongside validation in the next experiment to distinguish that from optimization problems.

Two concrete limitations motivate the changes.

- The guide bank contains one fixed eight-second training crop per source, totaling 2,575 crops or 5.72 hours. Additional updates repeatedly revisit this small portion of the available recordings.
- The model receives only the quarter-second guide bins aligned to the codes currently being predicted. It can use past states through its cache, but it cannot inspect upcoming guide bins. Its chroma features also collapse octaves and average timing within each quarter-second.

The guide already improves pitch and energy matching. Its ability to improve coherent music remains the experiment's open question. The plan below changes one factor at a time and uses generated audio to make the decisions.

## Phase 1 — Broaden training coverage

Implement a versioned bank with up to eight distinct, dispersed eight-second crops per training source. Include the existing center crop. Choose the additional positions deterministically using the source identity and a fixed preparation seed. Deduplicate positions and allow fewer crops for short recordings. Report both nominal crop hours and distinct covered audio duration because excerpts can overlap.

At eight crops per eligible source the upper bound is 20,600 training crops, or 45.78 nominal hours. Preserve the existing source identities and splits. Keep all existing validation and listening descriptors fixed, including their order. Prepare guides from the existing DAC8 cache with the same decoder and feature recipe.

Select a source uniformly first, then select one of its prepared crops. Use separate deterministic random streams for source selection and crop selection, keyed by seed, completed microstep and batch slot. The old-bank and expanded-bank arms must choose the same source at every slot. Additional crops must not increase a source's sampling weight.

Preparation must be foreground, explicit, resumable and atomic. Version the bank metadata, record per-item hashes and source/crop descriptors, and publish a complete bank only after all items verify. Use a fresh output directory. A changed crop list or feature recipe requires a different bank fingerprint. Do a short preparation throughput measurement before preparing all crops and report the measured time estimate.

### Matched training comparison

| Arm | Training crops | Guide | Model |
| --- | --- | --- | --- |
| A | Existing single crop per source | Current chroma and energy | Current guided architecture |
| B | Up to eight crops per source | Same features | Same architecture |

Train both arms fresh with identical initial weights, source sequence, batch four, accumulation four, optimizer, dropout, precision, seed and learning-rate schedule. Use the existing training-derived normalization constants for both arms so normalization is held fixed. Bank B metadata must identify the statistics' training provenance separately from its expanded crop list.

Use a 5,000-update horizon with the existing initial learning rate, warmup and floor. Review at 2,000 and 5,000. The old 5,000 checkpoint is a historical reference. A fresh arm A controls for changes introduced while implementing the new preparation and sampling paths. Report updates, audio exposure, wall time and peak GPU memory for both arms.

A win means B improves audible musical continuity over A on the frozen panel. If B improves validation only, record that narrower result. A failure of B leaves the separate guide-context hypothesis open.

## Phase 2 — Let the model see the approaching guide

Use the stronger data arm from Phase 1. If they tie, use B for its broader coverage and explicitly record that choice as unproven for quality.

Compare current-bin guidance against current plus four future guide bins, giving approximately one second of lookahead. Keep the chroma/energy features, audio model width/depth, two output codebooks, data and training budget fixed.

For each delayed head, derive the raw frame as r-k and guide bin as floor(4*(r-k)/75), using the same coordinate rules as the existing model. Concatenate five guide slots with explicit validity/presence masking, then project to the model input width. Give both arms the same projection shape. Mask the four future slots in the current-only control. Match initial weights and random streams.

Mask invalid raw coordinates and out-of-range guide slots to zero. Never replicate the last guide bin into missing future positions. During the two-second prompt, mask slots that would expose the continuation guide, so all conditions share the same guide information while consuming the prompt.

Apply correct, shuffled and absent controls to the complete guide before constructing context windows. Shuffling permutes whole continuation bins, preserving each bin's joint pitch/energy values. Absent guidance must hide continuation values in every slot, including lookahead. Retain the existing whole-tail guide dropout during training, with identical draws across paired arms.

This is an oracle experiment. Future guide features are deliberately supplied from the real continuation. Success establishes that a richer view of a supplied guide helps the generator. A future guide predictor will require its own evaluation.

Use the same 2,000/5,000 review points and paired audio design as Phase 1. If lookahead helps, repeat the winning comparison with a second training seed before committing to a larger run.

## Phase 3 — Add missing information only when needed

Advance here if Phase 2 still produces isolated notes or unstable movement.

First audit register on the reference passages. Add a small octave-aware spectral-energy representation while retaining chroma and RMS. Start with five octave bands covering MIDI 36–95, with explicit frequency boundaries and training-only normalization. This represents spectral register; harmonics mean it is an imperfect estimate of played-note register. Verify it on octave-shifted synthetic tones and real source/DAC reconstructions before training.

Compare register added versus the accepted guide from Phase 2 with matched data, budget and controls. Only after that comparison consider an onset feature. The proposed onset signal is positive spectral change at a finer sub-bin resolution, retained as four timing values within each 250 ms guide bin. Audit sustained tones, impulses, repeated attacks and real passages before freezing its exact extraction recipe. Its value must be demonstrated on two-codebook reference audio as well as the original DAC8 reconstruction.

Run register and onset as separate ablations. Feature reconstruction error alone cannot justify either change. If the reference two-codebook audio itself lacks the detail the user needs, revisit the output representation before additional model training.

## Listening and stopping rules

Keep the seven frozen validation passages and sampling seeds 42 and 137. Use temperature 1.15, top-k 250 and top-p 1.0 in every compared condition. Decode two books from all models. Export six-second continuations and eight-second prompt-plus-continuation versions with original gain, exact lengths and separate answer keys.

For each paired training comparison, first present balanced blind A/B files using correct guides. Then inspect correct, shuffled and absent guides within the candidate checkpoint. Use the preserved two-book pilot and guided 5,000 checkpoint as contextual references, with the matched fresh control as the causal comparison.

Record overall musical continuity from 0–4 and whether an identifiable pulse, pitch movement or swell carries across the prompt boundary. Average the two sampling seeds per clip. The provisional listening gate requires:

1. The candidate exceeds its matched control by at least one overall point on at least four of seven clips, including two of the four additional validation passages.
2. Correct guidance exceeds absent guidance on the same criterion and also exceeds shuffled guidance. Shuffled guides can introduce conflicting changes, so correct beating shuffled alone is insufficient.
3. The user can identify an audible event that continues coherently. Also score harshness/noise separately so a cleaner isolated note cannot stand in for improved continuity.

These are project decision thresholds, not statistical claims. If blinding has already been broken for old exports, create a fresh randomized order and record that prior familiarity exists.

Stop a training arm early for nonfinite values or invalid state. After 2,000 updates, three consecutive validation checks worse than the best CE by at least 0.02 nats trigger a completed-boundary stop and listening review. This threshold is a proposed operational default, not an established quality threshold. Preserve the best validation checkpoint and the planned review checkpoint when reached.

At 5,000, a failed listening gate ends that arm. Avoid automatic extensions based solely on loss or feature matching. If expanded data, lookahead and justified feature ablations all fail, stop this model family for a deliberate representation/capacity review. Evaluate a learned music representation as a separate proposal before implementing a guide predictor.

## Implementation scope and compatibility

| Area | Planned work |
| --- | --- |
| src/ar_guided/prepare.py | Versioned multi-crop plan, resumable atomic extraction, coverage audit, reuse frozen validation descriptors |
| src/ar_guided/train.py | Source-first crop sampling, explicit normalization provenance, fixed train diagnostics, paired configs and completed-boundary stopping |
| src/ar_guided/guide.py | Context alignment/masking and separate versioned feature recipes |
| src/ar_guided/model.py | Optional five-slot guide projection for the matched context experiment |
| src/ar_guided/listen.py and bench/ar_guided_progress.py | Paired-arm blind exports, controls, stable audio validation and source manifests |
| tests/ar/test_guided.py | Targeted correctness and compatibility checks |
| configs/ | Separate explicit configurations for each approved arm |

Before changing guided modules, inspect their implementation hash checks. Existing checkpoints bind to source hashes. Preserve an executable, verified v1 loading/generation path using the already saved source snapshots or a frozen versioned implementation. Test that path against the historical checkpoint and saved sample. Avoid broadening strict loading to accept arbitrary implementation hashes. New experiment checkpoints must record the recipe, context window, bank, statistics provenance, configuration and implementation fingerprints.

Reuse the existing AR predictor and sampler. Keep structural padding, delayed masks, prompt coordinates and exact decode length behavior intact. New banks/configurations/checkpoints live in separate paths.

## Required verification

- Deterministic source/crop sampling and exact completed-boundary resumption, including short recordings and uneven crop counts.
- No test-source access, validation drift or source-split reassignment.
- Atomic preparation recovery, corrupt-item rejection and strict bank/normalization/recipe mismatch rejection.
- Delayed guide alignment at every head and at the prompt boundary. Future guide slots follow their explicit bounds while future audio tokens remain causally masked.
- Correct/shuffled/absent masks agree between cached and full forward passes. Cached and noncached greedy generation match and every supplied prompt coordinate is preserved.
- Historical checkpoint loading and sample reproduction through the preserved v1 path.
- All comparison audio has the expected sample rate, exact duration, finite values, valid codes and verified source checkpoints.

Run the repository-required CPU suite with .venv-ar/Scripts/python.exe -m pytest tests/ar -q and uv pip check with the isolated interpreter. A separately announced short GPU smoke check must verify the new training/sampling path before any pilot.

## Resource and execution handoff

Implementation, CPU verification and bank preview can proceed as the next engineering task. Announce short GPU tests with time/resource bounds. Measure bank preparation throughput before scheduling full preparation. Present the exact foreground commands and measured resource estimates before sustained training, and wait for machine-readiness confirmation under AGENTS.md.

Stage execution one comparison at a time. Preparation and tests must never launch training automatically. A second architecture or feature arm is contingent on reviewing the preceding result.

The next concrete deliverable is Phase 1's verified preparation/sampling implementation, two matched run configurations, coverage report and ready-to-run commands. The present document creates the plan only.
