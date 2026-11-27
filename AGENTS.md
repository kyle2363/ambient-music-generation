# Working on AR v2

## Resource and environment rules

- The user does other work on this computer. Do not start pilot, main, full,
  corpus-scale, or other sustained training without notifying them and waiting
  until they say the computer is ready. Short tests are authorized. Announce brief
  GPU tests and their time/resource bounds before launching them.
- No background training or automatic pilot/main launch after tests pass.
- Use .venv-ar/Scripts/python.exe. It is independent. The old .venv is a junction
  into a sibling project and must not be modified.
- Pins are in requirements/ar-windows-py313.lock, with core/dev/GUI inputs under
  requirements/. Run uv pip check with the isolated interpreter. Optional GUI and
  plotting imports must not enter the trainer dependency graph.

## Active implementation

- src/ar/ is the delayed-parallel AR runtime, unconditional except for optional
  V4 time conditioning (src/ar/conditioning.py: bucketed elapsed/remaining
  seconds; `time_conditioning` model-config field, absent = unconditional). Legacy flat AR, AE,
  and diffusion remain unchanged. New module commands are src.ar.data,
  src.ar.encode (EnCodec corpus v2), src.ar.train, src.ar.generate, src.ar.evaluate,
  src.ar.export_samples, src.ar.gui. DAC/guided experiment code was removed after
  the `archive/dac-guided-experiments` snapshot; recover it from history rather
  than re-deriving it.
- src/ld/ is a separate latent-diffusion side package (not the legacy src/dit.py).
  So far src/ld/vae.py, a frozen Stable Audio Open VAE wrapper (stereo
  44.1 kHz, hop 2048, 64-channel latents), bench.ld_vae_recon, an announced
  inference-only GPU check, and src.ld.encode, the resumable latent corpus
  (data/sao_latents_v1: corpus v2's groups, spans and splits, stereo, float16
  posterior means). The encode is corpus-scale and foreground-only (needs the
  user's readiness) and never writes data/encodec_corpus_v2. First diffusion
  window: 640 latents (29.7 s); configs/ld_v1_base_60s.json warm-starts 1,292
  latents (60 s) from it (init_from: weights only, fresh optimizer). Use
  --memory-fraction on the GPU so overflow fails instead of spilling into shared
  memory. src.ld.memorisation is the copy check for generated samples. src.ld.train/src.ld.generate: rectified-flow
  transformer with clean-prefix training; EMA is allowed in src/ld only;
  checkpoints are plain dicts with weights_only=True and strict config/corpus
  checks on resume; draws are a function of (seed, update) so resume is exact. diffusers is imported only when a VAE is built and
  must not enter any trainer's imports. The weights are gated: the user accepts
  the licence and downloads them; code never downloads them. Tests: tests/ld.
- Frozen codecs (registry in src/ar/codecs.py): DAC 24 kHz/hop 320/75 Hz with two,
  four or eight 1024-entry books, or EnCodec-32k (active direction since 2026-11-07):
  32 kHz/hop 640/50 Hz, four 2048-entry books.
- Raw codes [B,T,K]. Pattern Q[B,T+K,K]: row zero all special, code (t,k) is at
  row 1+t+k. Input Q[:,:-1], target Q[:,1:], coordinate-derived validity mask.
- Input-only BOS/PAD equals the codec vocab size (1024 DAC, 2048 EnCodec); output
  heads have exactly vocab-size classes. Never sample a
  special token, clamp invalid codes, seed frame zero with arbitrary code 512, or
  feed invented tokens into structural padding slots.
- Independent embeddings/heads per codebook, pre-RMSNorm/RoPE/SwiGLU. Main model: width
  512, 12 layers, eight query/four KV heads, FF hidden width 1536.
- Shared forward is the only predictor for training, validation, and sampling.
  Preserve cached/noncached greedy equivalence, causal cached chunks, and every
  supplied prompt code coordinate, including the delayed continuation boundary.
- No artist CFG, EMA, melody loss, smoothing, or curriculum in v2.

## Data and state

- Importer audits/fingerprints but never rewrites the cache. Exact duplicates and
  repeated source-stem variants form one identity before 90/5/5 splitting.
  No loudness-biased sampling. Deterministic source descriptors depend on seed,
  completed microstep, and batch slot.
- Corpus encoding is explicit, foreground-only and corpus-scale (needs the user's
  readiness). Rerunning the same src.ar.encode command resumes per-recording
  atomic outputs with plan fingerprint and array hash checks. No automatic
  training follows. Corpus v2 (data/encodec_corpus_v2): 40 dB edge trim, first
  20 minutes, boost-only gain toward -16 LUFS (never turned down, -1 dBTP
  ceiling, max +30 dB, no limiter), splits over
  song families (title with artist/bitrate/variant annotations removed, unioned
  with exact duplicates; unknown exact duplicates are reconciled at assembly).
  Inventory = data/encodec_corpus plus files in train_data it lacks; unreadable
  sources are skipped and reported, never silently dropped. Splits are a per-family
  title hash, so adding files never moves existing families; rerunning encode
  after adding files reuses finished recordings and reassembles the manifest.
  The length cap (--max-minutes, per-file --cap-overrides) is outside the job
  identity: a finished recording is redone only when its own kept length would
  change. Never write into
  data/encodec_corpus (v1, the inventory and the first run's data). Augmentation, if added, writes a separate
  cache; variants share source identity and split and never augment validation/test.
- Validation windows stay fixed. Test data is not used by training or selection.
  Near-duplicate audio with different IDs and codes remains a known limitation.
- Checkpoint v2 uses plain dictionaries/tensors and weights_only=True, strict
  model/codec/data checks, optimizer/RNG state and completed sampling counters.
  Never inject __main__ pickles or permissively load legacy weights.
- Partial accumulation is not resumable. Save atomic completed-boundary states.
  Fail before optimizer updates for nonfinite loss/gradients; do not silently
  change batch size, effective batch, or architecture on OOM.
- DAC's odd decoder stride loses eight samples before boundary extension. The
  wrapper extends continuous latents, then trims exactly. Do not add silence or
  change discrete codebook tokens to repair output length.

## Checks

Run .venv-ar/Scripts/python.exe -m pytest tests/ar -q. These CPU fixtures/tiny
updates test masks, chunked caching, causality, prompts, deduplication, strict
fresh-process loading, exact resumption, audio duration, and GUI construction.

bench.ar_v2_smoke is a separately announced check: two width-128 models on one
four-second clip, at most 45 training seconds per seed (frames derive from the
config's codec frame rate). It must never launch full configs.
configs/ar_encodec.json and configs/ar_encodec_v2.json require the user's
readiness before any sustained training run.

Historical instructions are in docs/legacy/AGENTS_PRE_AR_V2.md and apply only when
maintaining legacy modules. README.md is the active command reference. Passing
memorization proves consistency, not useful new music. Quality gates and resource
coordination remain required.
