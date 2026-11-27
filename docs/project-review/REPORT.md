# What my music generator learned

I wanted to see how far I could take a music generator with the audio I could collect. The most convincing thing it learned was a drone. Starting from a drum or pad prompt, it sometimes carried the sound forward, but I rarely heard it develop the idea. That listening judgment drove the decision to stop. More data and larger training runs were becoming expensive ways to ask the same question.

[Listen to the 60-second Oscar generation](media/ld-oscar.mp3) · [Open the six-clip gallery locally](listen.html)

## Starting with one clip

The first project, archived locally as `music gen`, used a frozen DAC codec. Its design included a transformer with parallel codebook heads, a coarse-to-fine alternative, and a learned autoencoder feeding a diffusion transformer. A useful early test was small enough to understand end to end. The diffusion benchmark repeated one ten-second clip with different noise at each step, then saved both a generated waveform and the autoencoder reconstruction. Hearing the reconstruction alongside the generation could help locate where the sound changed.

The archive still contains both outputs under `results/`, plus 25 benchmark WAVs. The benchmarks compared original audio with DAC and DAC-plus-autoencoder round trips, varied diffusion noise limits, and tested whether ending the sampler early reduced a wind-like artifact. These files document debugging experiments. A model trained on one clip says little about its ability to write new music. The [original architecture notes](../legacy/architecture.md) give the design context.

## Moving to a larger library

The later AR model used four EnCodec codebooks at 50 frames per second. It staggered the books so that a later book could use earlier predictions for the same moment. The loader, trainer and sampler shared that alignment, including the awkward point where a real prompt ends and predictions take over.

| Experiment | Audio entering the model | What the generator learns |
|---|---|---|
| Early DAC experiments | Mono DAC codes, with an optional learned bottleneck | Parallel or coarse-to-fine token prediction, or denoising the learned latents |
| EnCodec AR | Four discrete codes per 20 ms of 32 kHz mono audio | Predict each delayed codebook from the preceding sequence |
| Stereo latent diffusion | 64 continuous values per 2,048 samples of 44.1 kHz stereo audio | Learn a flow from noise toward audio latents, optionally with a clean prefix |

```mermaid
flowchart LR
    A[Training audio] --> B[EnCodec encoder]
    B --> C[Four staggered token streams]
    C --> D[Train next-token predictor]
    D --> E[Sample tokens]
    E --> F[EnCodec decoder · mono]
    A --> G[Stereo VAE encoder]
    G --> H[Continuous latent windows]
    H --> I[Train rectified-flow transformer]
    I --> J[Integrate from noise]
    J --> K[VAE decoder · stereo]
```

The first EnCodec cache holds 181.30 hours across 2,850 group IDs. The later cache holds **506.29 hours across 9,983 IDs**, with 8,958 assigned to training, 536 to validation, and 489 to test. These are encoded durations and manifest IDs. They include related recordings and should not be interpreted as 9,983 independently composed songs. Long loops can contribute many training windows while adding little musical variety. The pipeline capped long recordings, grouped title variants for splitting, and retained per-recording length overrides. The stereo cache holds 501.57 hours. A later validation manifest excludes 19 validation IDs. See the [manifest measurements](evidence/corpora.csv) and [encoding design](../ar-redesign/ENCODING.md).

## Two ways to hear progress

**Hold the seed fixed.** These two 20-second clips come from the same AR run, with seed 42 and no prompt. Listen to the first few seconds of each, then listen through the ending. Does the later checkpoint hold a texture longer? Does it introduce a second idea? The pair was selected for comparability, without a listening-based ranking. [Update 2,500](media/ar-early.mp3) · [Update 20,000](media/ar-late.mp3)

**Look beyond the training window.** On a saved 1,182-window evaluation, the AR model trained on 20-second crops reached a cross-entropy of 4.85 in seconds 25–30. The model trained on 30-second crops reached 3.92 in that interval. Both were evaluated on 30-second windows. This is evidence that training context mattered for predicting later tokens. The listening question is whether that extra context produced a phrase worth following. The source is the archived evaluation `runs/harness/v3r_vs_30s_position_ce.json`.

![Cross-entropy by five-second interval for the two AR checkpoints](media/context.png)

The AR harness also measured quiet output. In the seed-2026 V4-large audit, 11 of 144 unconditional samples spent more than a quarter of the clip below the quiet threshold. One of 48 continuations crossed the same threshold. A sustained drone can easily pass this test. The [audit table](evidence/quiet-audits.csv) preserves both generation modes across the archived reports.

## Taking stereo diffusion to Oscar

A ten-clip reconstruction benchmark helped evaluate the change in audio representation. Its reported mean mel-spectrum error was 2.18 dB for the VAE round trip evaluated in 32 kHz mono and 2.66 dB for EnCodec at the same output format. The VAE also preserved stereo information. This benchmark measured the codec stage, before any generator had to invent the next sound. The local source is `runs/ld_vae_recon/report.json`.

Diffusion training began with roughly 30-second windows and expanded to 60 seconds. The 157.5M-parameter, 20-layer run completed 16,000 updates in 3 hours 39 minutes on an A40. A later 383M-parameter run trained on an L40S for 24,000 updates and ended at 0.9956 EMA validation flow loss. Its sample set includes one-minute generations and two-minute extended exports. [Wide-model excerpt](media/ld-wide.mp3) · [383M model, full minute](media/ld-oscar.mp3) · [Compute record](../../OSCAR.md)

![Training and validation curves for the Oscar AR and diffusion runs](media/validation.png)

The Oscar AR checkpoint reached **4.039 cross-entropy across 1,608 validation windows**, against 6.881 for the unigram baseline. Accuracy ranged from 29.4% on the first book to 12.0% on the fourth. The plotted AR curve uses the smaller routine validation panel. The full-validation figure comes from a separate pass in `runs/oscar/ar401-30s/full_val.json`. Diffusion uses a different objective and scale. Neither curve directly measures rhythm, arrangement, or listening preference.

## Where the experiment ended

Across the project, drones were the result I felt worked best. Drums and pads were a harder test because a continuation has to do something with the prompt. The [25-second continuation excerpt](media/ld-continuation.mp3) starts nine seconds into an output conditioned on eight seconds of real audio. For a private A/B, the original output and its reference sit beside each other in the Oscar sample directory listed in the [listening manifest](evidence/listening-set.csv).

Four saved diffusion copy checks cover 46 sample entries. None crossed the configured 0.25 error threshold in the 9.98-second window search. The validation-to-training baseline did include a near-zero distance, consistent with the project's concern about near-duplicate recordings. The check only covers the indexed material, candidate retrieval and windows it examined. [Copy-check measurements](evidence/copy-checks.csv)

I stopped because the gains I could hear from scaling fell short of what I wanted, given the data available. There was no controlled listener study or fixed-data scaling law here. The evidence supports a narrower conclusion that matters to me as the builder. Predicting later audio got measurably better in some experiments, while making a drum or pad idea go somewhere remained unreliable.

## Archive guide

- [Run summary](evidence/run-summary.csv), [213,194 training observations (compressed CSV)](evidence/training.csv.gz) and [validation observations](evidence/validation.csv) cover 15 local metric logs and two Oscar console logs. The [saved configurations](evidence/run-configs.csv) record model width, depth, crop, batch size and learning rate where available. Steps refer to the last recorded metric. Other artifacts, including the 16,000-update deep run, survive as checkpoints, sample sets or runbook entries.
- [Audio counts by location](evidence/audio-counts.csv) cover 4,849 WAV and MP3 files across current outputs and working audio plus the earlier benchmark and results folders. Counts include references, repeated exports and harness samples. The full local filename, duration, rate and channel inventory is in `work/project-audio-inventory.csv`.
- [Listening-set provenance](evidence/listening-set.csv) gives the source WAV and excerpt boundaries for each MP3. The spectrogram uses the stereo channels averaged to mono from the original Oscar diffusion WAV. Bright bands indicate more energy at that frequency and time.
