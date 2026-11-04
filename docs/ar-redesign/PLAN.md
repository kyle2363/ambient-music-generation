# AR music generator redesign

Prepared November 4, 2026. Updated status: AR-only runtime implemented, 39 regression tests and two bounded production memorization checks passed. Eight-clip memorization, listening review, pilot/main training, and final quality evaluation remain pending. See `IMPLEMENTATION.md` for delivered work and resource coordination.

## Recommendation and preserved baseline

Build a clean, unconditional AR model using **four delayed parallel codebook streams**. Keep the frozen DAC codec and reuse the encoded corpus. Establish correct training, validation, and generation before adding artist guidance or other modeling changes.

The current model flattens all codebooks into one token stream. The replacement uses one transformer step to predict four delayed streams with separate output heads. It remains autoregressive across steps. Separate codebook embedding tables preserve codebook identity. This is the approach described in [MusicGen's documentation](https://github.com/facebookresearch/audiocraft/blob/main/docs/MUSICGEN.md?plain=1) and [pattern implementation](https://facebookresearch.github.io/audiocraft/api_docs/audiocraft/modules/codebooks_patterns.html), rather than the legacy project's coarse-to-fine two-stage model.

- Repository: `music-gen-2`.
- Existing Git history was retained. Baseline commit: `7e07be4`, tag: `baseline/pre-ar-redesign-2026-11-04`.
- Planning branch: `plan/ar-v2-2026-11-04`. No remote is configured; nothing was published.
- The snapshot includes the previously uncommitted implementation, requirements, and useful benchmark scripts. Audio, datasets, caches, environments, weights, generated output, IDE settings, and profiler traces are ignored. Previously tracked IDE settings and the profiler trace were removed from the new snapshot's index, but remain on disk and in older history.
- Preserve the legacy production modules during implementation. Add the new runtime under `src/ar/`; make it the documented default after the gates below pass. The Git baseline is the reference for old behavior.
- New training starts from fresh weights. No old-weight conversion or legacy checkpoint loading in the new runtime. Diffusion, latent AE, coarse-to-fine training, text conditioning, and stereo are outside this iteration.

## Evidence collected

### Training/generation consistency probe

Three small models memorized the same four-second excerpt from the existing cache. Seed 42; four transformer layers, width 128; AdamW at 0.001; no smoothing, dropout, artist dropout, EMA, or curriculum; maximum 600 steps. Models stopped after training loss fell below 0.01. This is a correctness/feasibility experiment, not a fair architecture-quality comparison: parameter counts differ, the current path retains its existing inference inconsistencies, and only one clip/seed was tested.

| Path | Parameters | Steps | Training CE | Teacher-forced accuracy | Free-generation token accuracy |
|---|---:|---:|---:|---:|---:|
| Current production flat AR | 1.64M | 140 | 0.00981 | 100% | 5.08% |
| Corrected flat AR | 1.25M | 188 | 0.00986 | 100% | 100% |
| Delayed parallel prototype | 2.03M | 308 | 0.00990 | 100% | 100% |

The current production path's validation CE was 0.20427 on that same excerpt despite its training CE of 0.00981. Its train/validation/inference functions do not implement the same predictor. The parallel prototype's full-sequence and cached logits differed by at most `8.59e-6`; greedy predictions matched. Exact reconstruction of memorized tokens proves neither generalization nor novel music quality. No listening assessment was performed.

Reproduce from the repository root with the existing interpreter:

```powershell
.\.venv\Scripts\python.exe -B -m bench.ar_redesign_probe --out work/ar_probe --steps 600
.\.venv\Scripts\python.exe -B -m bench.ar_capacity_probe --out work/ar_capacity.json
```

Raw results are committed beside this plan as `probe_results.json` and `capacity_results.json`. Timing comparisons between the three tiny runs are intentionally not used: execution order and GPU warmup differ.

### Hardware and data checks

- GPU: RTX 5080 Laptop GPU, approximately 16 GiB. Python 3.13.7, PyTorch `2.13.0+cu130`, TorchAudio `2.11.0+cu130`, DAC package 1.0.0.
- A 41,964,032-parameter parallel prototype completed 12 training microsteps at each length, batch four, bf16 autocast, eager mode. At eight seconds: about 1,740 MiB peak allocated and 49 ms median warm microstep. At twenty seconds: about 3,146 MiB and 98 ms. These short measurements exclude a production loader, evaluation, sustained thermal effects, checkpointing, and codec decoding; production throughput is not established. The twenty-second probe continued the eight-second weights, so its loss is not an independent learning result.
- Cached DAC weights confirm 24,000 Hz mono, hop length 320, 75 frames/second, 1,024 entries per codebook. One second encoded to exactly 75 frames using four codebooks. Retain those four codebooks initially.
- Cache offsets and byte size are consistent: 63,597,528 frames, 5,690 entries, approximately 235.55 hours. Exact hashing of encoded song payloads found 5,668 unique payloads and 22 redundant entries, approximately 234.82 hours after exact deduplication. This does not detect all acoustic duplicates or alternate encodings.
- The old split leaks 24 song stems across training and validation through collaboration entries. The unknown artist is ID 58, while hard-coded null ID 0 is `$werve`.
- Existing delay/generation tests: 13 passed in this turn, despite the reproduced failures. Add semantic tests described below rather than relying on shape tests.
- The current `.venv` is a junction into the sibling project. Leave it untouched. `pip check` reports a `descript-audiotools`/protobuf constraint conflict. TorchAudio 2.11 with Torch 2.13 is supported by the [official stable-ABI compatibility guidance](https://docs.pytorch.org/audio/stable/installation.html); their different version numbers are not themselves a defect.

## Target implementation

### 1. Codec, data, and reproducibility

- Create an independent `.venv-ar` and a minimal pinned AR dependency set. Start with the tested Python 3.13/PyTorch 2.13 CUDA 13/TorchAudio 2.11/DAC 1.0 stack. Resolve declared dependency constraints in that isolated environment; require imports, CUDA forward/backward, codec round trip, and `pip check` to pass. Do not upgrade or repair the shared junction environment. Keep plotting, GUI, and perceptual metrics optional and out of training imports.
- Read the current cache without rewriting it. Create a versioned manifest recording cache/index hashes, dtype, layout, codebooks, codec weight hash, frame rate, and the fact that original encoding provenance is unverified for this imported cache. Reject invalid ranges, offsets, and codebook counts. No silent truncation, clamping, or repair.
- Hash each song's encoded payload once. Use one representative for exact duplicates; merge its artist labels. Split groups, before any artist expansion, into 90% train/5% validation/5% test: sort group hashes, shuffle with seed 42, take floor(0.90*N) for train and floor(0.05*N) for validation, remainder for test. Persist the assignments. Exact duplicates and collaboration labels must never cross splits. Acoustic near-duplicate detection remains a documented limitation.
- Sample training songs uniformly, then choose a uniform valid crop within the chosen song. Remove loudness-biased sampling and duplicated collaboration entries. Return codes `[B,T,4]`, lengths `[B]`, and optional labels. Track actual non-padding token counts and sampled source descriptors.
- Use fixed-length crops per run: eight seconds for the pilot, twenty seconds for the main run. Use deterministic padded examples for shorter songs and explicit lengths. Derive sampling descriptors from seed/global microstep/batch slot so resumption and worker-count changes do not change the sampling schedule.
- Freeze validation crops at 10%, 50%, and 90% of each song's available crop-start range. Use the first 64 descriptors in sorted `(group_hash, crop_fraction)` order for routine evaluation; run the full validation set for final checkpoint selection. Keep test data unused until the selected model is frozen.
- Before training, export codec-only reconstructions for at least five varied excerpts and verify that recognizable music survives the four-codebook codec. If it does not, stop and revise the codec/cache choice before training a language model.

### 2. One delayed-pattern contract

- Keep code IDs `0..1023`. Use input-only special ID `1024` for BOS and forced padding. Output heads have exactly 1,024 classes, so the model cannot sample a special token. Fixed-duration generation needs no EOS token.
- For codes `C[b,t,k]`, build `Q[b,s,k]` with `S=T+4` rows. Initialize all entries to the special ID, then assign `Q[b,1+t+k,k]=C[b,t,k]`. Row zero is all BOS. The codebook delays are `[0,1,2,3]`.
- Train with `Q[:,:-1]` as input and `Q[:,1:]` as target. A target is valid only when it maps to a real frame before that example's length. Mask loss by that mapping, not merely by a padded tensor's outer dimensions. Reject zero-length training examples and all-masked batches with a clear error. Reverse the same mapping for decoding.
- Generation iterates `T+3` steps. At output row `s`, sample codebook `k` only if `0 <= s-1-k < T`; otherwise force the special ID before any feedback. Learn and generate the first actual code instead of seeding it with token 512.
- Expose one shared predictor for training, validation, prompt continuation, and cached sampling. No extra conditioning added outside it, no alternate validation head, no auxiliary melody head, and no curriculum weights.
- Prompt continuation fills known code coordinates in this same target-length pattern and generates the rest. Do not append after a separately flushed prompt pattern: that would introduce incorrect padding at the continuation boundary. Preserve every prompt code and cover zero-length prompts and partially flushed boundary rows in tests.

### 3. Model and training defaults

- Add the AR-only implementation under `src/ar/` with independent model, pattern, data, training, generation, and checkpoint components. Reuse the frozen codec wrapper after verifying its contract; do not import the legacy multi-backend trainer or GUI loader into the new engine.
- Main model: width 512, 12 layers, eight attention heads, four KV heads, **SwiGLU hidden width 1,536** (not the legacy ambiguous `d_ff` multiplier), pre-RMSNorm, RoPE theta 10,000, maximum 2,304 delayed steps. Four independent 1,025-entry embeddings, summed and divided by sqrt(4); four independent 1,024-class heads. Untied input/output weights. Approximately 42M parameters.
- Use standard GQA head grouping, causal SDPA, and explicit cache position tracking. Full-sequence attention and cached multi-token chunks must apply the same causal visibility; a chunk with a prefix cannot attend to future tokens in that chunk. Compute normalization/RoPE arithmetic safely under bf16. Start with residual/feed-forward dropout 0.05 and attention dropout zero; overfit tests disable all dropout. Use normal initialization at std 0.02 and scale residual output projections by `1/sqrt(2*layers)`.
- Loss: plain masked CE, mean per codebook, then equal mean across the four heads. Log each codebook's unsmoothed CE and accuracy. No label smoothing, auxiliary losses, repetition penalties, dynamic codebook weighting, EMA, or scheduled sampling in the baseline.
- Main optimizer: AdamW, LR `3e-4`, betas `(0.9,0.95)`, weight decay `0.01` on matrix weights only; exclude biases and normalization scales. Global gradient clipping 1.0. Use bf16 autocast with fp32 parameters/optimizer state. Compute CE in fp32.
- Main run: twenty-second crops, microbatch four, eight accumulation steps (effective batch 32), 20,000 optimizer updates, 1,000-update linear warmup, cosine decay to `3e-5`. A successful final warmup step reaches the peak; schedule and resume counters count optimizer updates, not microsteps. Reject nonfinite loss/gradients before updating weights.
- Default eager mode and zero loader workers on Windows. Enable compilation/workers only after correctness gates; record any throughput change. If OOM occurs, stop with the batch size and peak memory recorded instead of silently changing effective batch or retrying indefinitely.
- Use a single structured JSONL metrics stream with fixed keys for train/validation loss, per-head CE, accuracy, LR, gradient norm, elapsed time, valid tokens, throughput, memory, and run ID. Optional plots consume this stream separately and cannot crash training.

### 4. Interfaces, checkpoints, and user workflow

- Public model contract: delayed inputs `[B,S,4]` -> logits `[B,S,4,1024]`; cached calls return logits plus an explicit KV cache. The pattern adapter owns the relationship to original `[B,T,4]` codes and valid lengths.
- New commands: `python -m src.ar.train --config configs/ar_pilot.json`, `python -m src.ar.train --config configs/ar_base.json`, and `python -m src.ar.generate --checkpoint <path> --seconds 20 --seed 42 --out <path>`. Generation also supports `--prompt <audio>`, `--prompt-seconds`, `--temperature`, `--top-k`, and `--top-p`. `--seconds` is total duration including the prompt. Reject invalid sampling values and requests exceeding 30 seconds or the checkpoint's context limit.
- Default generation: temperature 1.0, top-k 250, top-p 1.0, seed 42 in evaluation fixtures. Provide greedy temperature-zero mode for regression checks. Repetition penalty stays 1.0. Return sample-rate-correct audio trimmed to the requested sample count; validate code ranges before DAC decoding.
- Version checkpoints with `format_version=2`, `model_type=delayed_parallel_ar`, plain configuration dictionaries, model/optimizer/scheduler states, completed update and microstep counters, RNG state, sampler state or schedule identifiers, dataset/split/codec fingerprints, metrics, and source commit. Store tensors and weights-only-loadable primitive containers; never pickle a `__main__.TrainConfig` instance.
- Atomically write `last.pt`, periodic checkpoints every 500 updates, and `best.pt` selected by fixed-window validation CE. Evaluate every 250 updates during the pilot and every 500 in the main run. Select the final candidate by full validation CE among the retained five best routine checkpoints, then assess generated audio; a metric win alone does not satisfy the musical-quality gate.
- Load new checkpoints strictly and fail clearly on wrong format/model type or mismatched codec/split/config. Resume restores the entire optimization/sampling state and continues the saved schedule. Changing architecture or dataset requires a fresh run. Generation only loads the model and codec metadata it needs.
- After CLI acceptance, simplify the existing GUI to the new AR loader and the same generation function. Display checkpoint-derived limits; omit diffusion/AE controls and the artist selector until conditioning is implemented. CLI and GUI must return the same codes for the same checkpoint, seed, prompt, and sampling settings.
- Rewrite the active README and relevant AGENTS instructions around the new commands, setup, checkpoint incompatibility, evidence, and limits. Label historical architecture/diffusion documents as legacy rather than presenting conflicting defaults.

## Delivery sequence and acceptance gates

1. **Data and codec gate.** Implement the isolated environment, imported-cache manifest, grouped splits, deterministic crops, and codec reconstruction report. Require zero exact-payload overlap among splits, exact cache size/range validation, and recognizable codec-only audio. Do not rebuild the corpus unless this gate shows a concrete incompatibility.
2. **Correctness gate.** Implement pattern/model/shared predictor/cached sampler and portable checkpoints. Test first/last frames, one-frame clips, K=1 and K=4 pattern helpers, unequal lengths, all-masked loss handling, prompt boundaries, context limits, and special-token exclusion. Test future-token perturbation for causality, cache equivalence for single tokens and chunks, and train/validation/sampler logits under identical histories. Test masked targets cannot affect CE and checkpoint round trips work from a fresh interpreter.
3. **Memorization gate.** Through the new production CLI and sampler, use width 128/four layers, dropout and weight decay zero, LR 0.001, no warmup, maximum 1,000 updates. Require CE below 0.02 and at least 99.9% exact code accuracy when freely generating the full four-second training clip from BOS, for seeds 42 and 43. Then overfit eight distinct four-second clips in a fixed batch with two-second prompt continuation; require at least 99% continuation token accuracy by 3,000 updates. On failure, save diagnostics and stop before scaling. Decode references and generated codes for an auditable comparison.
4. **Pilot gate.** Unconditional model, width 256/six layers/eight query heads/four KV heads/SwiGLU hidden 768, eight-second crops, microbatch four/accumulation four, 2,000 updates, 100 warmup updates, otherwise the main optimizer defaults. Checkpoint every 500 and evaluate every 250. Require finite gradients, validation CE improvement over initialization and a train-only per-codebook unigram baseline on the same fixed windows. Save 12 fixed-seed unconditional samples and eight prompt continuations at updates 500/1,000/2,000. Review for recognizable musical texture or phrases, persistent single-code/low-entropy collapse, clipping, and gross codec artifacts. If samples remain uniformly noise or sustained unrelated tones, stop and investigate; do not launch the main run on loss alone.
5. **Main AR gate.** Run the specified 42M/twenty-second/20,000-update recipe only after the pilot passes. At each evaluation, generate four fixed-seed twenty-second samples and four five-second-prompt continuations. Track code occupancy/entropy/repetition per head alongside audio RMS, clipping, and spectral summaries; these are collapse diagnostics, not substitutes for listening. At the end, export 12 unconditional samples and eight held-out prompt continuations for review. Success means multiple examples with recognizable musical texture/phrasing, no systematic collapse, and continuations that retain the input's musical character. Freeze the candidate before the one-time test evaluation. No fixed CE threshold is claimed to guarantee music, and full-song structure is not a goal for this iteration.
6. **GUI and optional artist conditioning.** Ship the AR GUI only after the main gate. Artist guidance is a separate follow-on experiment, disabled in all recipes above: explicitly reserve null ID 0, assign sorted real labels IDs 1+, persist the mapping in the checkpoint, sample a collaborator label after choosing a song, use 10% null dropout, and always apply the same embedding for null inference. Guidance 1 must still honor a selected artist; CFG must combine two calls to the same predictor with separate caches. Add boundary/null-ID/cache tests and compare against the unconditional baseline before making it a default. Avoid broader optimizer, architecture, or codec changes until this comparison has evidence.

Implementation is complete for this iteration when the AR CLI, strict checkpoints/resume, data isolation, correctness/memorization/pilot/main gates, simplified GUI, and active documentation are delivered. Artist conditioning remains a separately gated follow-on. The probes establish feasibility and expose the current failure; the pilot and main runs are still required to establish useful music generation.
