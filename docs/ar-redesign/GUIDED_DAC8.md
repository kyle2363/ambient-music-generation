# Single guided DAC8 run

The user judged two-book reconstruction unacceptable, four books marginal, and eight books decent. The output representation is therefore eight books for this run. Exactly one fresh model is authorized, with a 5,000-update ceiling. No matched second model or later architecture/feature arm is launched.

The user selected the original 512-wide, 12-layer AR core (eight query/four KV heads, FF width 1536). The chroma/energy guide recipe, current-bin alignment, train-derived normalization, 20,599 prepared training crops, source-first sampling, batch four, accumulation four, seed 42 and learning-rate schedule remain the same. Eight embeddings, eight output heads and the per-head guide projection predict the complete DAC8 codes. The original DAC8 manifest is used directly; the existing guide bank and frozen validation/listening descriptors are reused unchanged.

Commands:

```powershell
.venv-ar/Scripts/python.exe -m src.ar_guided8.train --config configs/ar_guided8.json --bank data/ar_guide_bank_phase1_b_final --device cuda --stop-after 5000
.venv-ar/Scripts/python.exe -m src.ar_guided8.listen --checkpoint runs/ar_guided8/last.pt --out-dir runs/ar_guided8/listening_5000 --device cuda
```

The separate src/ar_guided8 package binds checkpoints to its own source plus the shared AR/guided runtime sources. The earlier guided runtime is untouched; its trained two-book checkpoint still strictly loads. New checkpoints, logs and exports use runs/ar_guided8. A source snapshot and execution manifest are retained in runs/ar_guided8_execution.

The required CPU suite passed 162 tests, including the new eight-book exact-resume and source-provenance cases. Dependency checking passed for 123 installed packages. The separately announced GPU smoke check is limited to two updates and 45 GPU seconds; it also checks cached/noncached greedy equality, every supplied prompt book, valid output codes and exact DAC decode length. It never launches training automatically.

Eight-book mean CE includes six additional targets and must not be treated as directly comparable to two-book mean CE. Per-book CE is retained. Listening determines whether the eight-book run improves audible quality and musical movement; this single run cannot isolate architecture effects through a matched fresh control. Correct, shuffled and absent-guide controls are generated from the same trained model, with the seven frozen validation passages and seeds 42 and 137. They do not involve a second trained model.

The initial stopping rules remain: reject nonfinite/invalid state; keep completed-boundary checkpoints, best validation and 2,000/5,000 review states. Three consecutive validation checks at least 0.02 nats worse than best after 2,000 trigger an early completed-boundary stop for review. No automatic extension follows 5,000.
