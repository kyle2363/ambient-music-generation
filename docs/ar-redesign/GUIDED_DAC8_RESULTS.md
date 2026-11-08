# Single large guided DAC8 result

One model completed 5,000 updates / 20,000 microsteps. Architecture: width 512, 12 layers, 8 query/4 KV heads, FF1536, eight delayed DAC heads; 46,211,584 parameters. Expanded training crops, chroma/energy guides and training-only normalization were reused. No second model was trained. No lookahead or extra features were added.

The loop took 24.14 minutes excluding bank loading and initial validation, with 177.78 nominal hours of audio exposure and 2,014.87 MiB peak allocated GPU memory. All update losses and gradients were finite. Best and final validation mean CE was 5.9761 (correct), versus 6.0338 (shuffled) and 6.0145 (absent). Fixed training correct CE was 5.9629. Eight-book mean CE includes additional targets and is not directly comparable to the prior two-book mean CE. The later detail books still have relatively high prediction loss; clean eight-book source reconstructions do not guarantee clean generated eight-book audio. Audible quality remains unjudged.

Strict checkpoint loading and implementation/source hashes verified. The historical two-book checkpoint still loads unchanged. The CPU suite passed 162 tests; uv pip check passed for 123 packages. A bounded GPU smoke checked finite updates, cached/noncached greedy equality, every supplied prompt book, valid codes and exact decode length.

The seven frozen validation passages and seeds 42/137 were exported with correct, shuffled and absent guides. All 161 WAV files passed finite, mono, 24 kHz and exact-length checks. The GUI contains 14 balanced blind correct-versus-absent pairs from this one model. Shuffled controls are retained in the conditions directory for follow-up. Original gain is preserved. No test split was accessed.

Open Listen_Guided8.cmd or http://127.0.0.1:7863 while the local server is running. Score musical continuity separately from harshness; the guide-control key remains separate. No automatic training extension or further experiment follows this run.
