Completed: bank preparation took 39.6 minutes. All 20,746 item hashes verified; 20,599 training crops and 147 unchanged validation items. Both seeds matched source selection across 8,000 checked slots. No training started. Final bank fingerprint: 297cde44f4eb2f1c1e5faebd3ce6ab0516c9f6d4b2dbf02462546d00f2005917.

Latest user instruction: finish preparation and verification, then stop. No training this session. Future matched runs are planned for 5,000 updates when separately resumed.

# Phase 1 engineering handoff — November 6, 2026

Phase 1 implementation passed verification. The user subsequently authorized full GPU use and readiness to start; expanded-bank preparation is now running in the foreground. The user subsequently requested both arms run directly to 5,000 updates, retaining the 2,000 checkpoint without a listening pause. Phases 2 and 3 remain contingent on the listening decisions in GUIDED_NEXT_PLAN.md.

## Coverage and resources

The deterministic expanded plan contains 2,575 training sources and 20,599 crops: 45.7756 nominal hours, 41.3787 distinct covered hours. One duplicate position is omitted. Existing validation descriptors and listening order are preserved. Statistics are reused from the original bank with separate provenance.

A 40-item CUDA measurement used batches of eight and four CPU threads. Total time was 24.149 seconds, including 19.570 seconds of codec/kernel startup; 35 new crops were extracted and five reused. Extraction took 0.10585 seconds per new crop. 2,722 original training/validation items can be reused. The compute projection is 32.1 minutes; budget roughly 35–45 minutes including writes and verification. This is a small-sample estimate, not a guaranteed runtime. Batch-eight GPU decoding peaked at 3,326.7 MiB allocated. CPU feature extraction kept up with four threads.

The earlier 39-hour estimate used serial two-thread CPU decoding and incorrectly extrapolated startup overhead. Do not use it for scheduling. The first CUDA decode also has substantial lazy initialization; the measurement path now warms it up before estimating throughput.

The separately bounded GPU training smoke completed two updates in 28.7 seconds including startup, with 436 MiB peak training allocation. This is a plumbing check, not a quality result or reliable full-run estimate. No automatic training follows preparation.

## Foreground commands

Run from the repository root. The measurement bank contains only measured items and is not published. Use a fresh final directory to prepare and verify all items:

```powershell
.venv-ar/Scripts/python.exe -m src.ar_guided.prepare --frozen-bank data/ar_guide_bank --out-dir data/ar_guide_bank_phase1_b_final --device cuda --batch-size 8 --cpu-threads 4
```

After machine-readiness confirmation, run one arm at a time. Both configurations use the same model, seed, source sequence, optimizer and 5,000-update schedule. Current user authorization is to run each arm directly to 5,000 updates. Keep the 2,000 review checkpoint but do not pause there for listening.

```powershell
.venv-ar/Scripts/python.exe -m src.ar_guided.train --config configs/ar_guided_phase1_a.json --bank data/ar_guide_bank --device cuda --stop-after 5000
.venv-ar/Scripts/python.exe -m src.ar_guided.train --config configs/ar_guided_phase1_b.json --bank data/ar_guide_bank_phase1_b_final --device cuda --stop-after 5000
```

Continuation commands, only following the review:

```powershell
.venv-ar/Scripts/python.exe -m src.ar_guided.train --config configs/ar_guided_phase1_a.json --bank data/ar_guide_bank --device cuda --resume runs/ar_guided_phase1_a/last.pt --stop-after 3000
.venv-ar/Scripts/python.exe -m src.ar_guided.train --config configs/ar_guided_phase1_b.json --bank data/ar_guide_bank_phase1_b_final --device cuda --resume runs/ar_guided_phase1_b/last.pt --stop-after 3000
```

Export each arm with `src.ar_guided.listen`, its corresponding bank and a fresh output directory, then compare the two export directories:

```powershell
.venv-ar/Scripts/python.exe -m bench.ar_guided_progress --earlier runs/ar_guided_phase1_a/listening_2000 --later runs/ar_guided_phase1_b/listening_2000 --out-dir runs/ar_guided_phase1_pairs_2000 --paired-arms
```

The paired exporter permits different bank fingerprints only when the frozen panel, descriptors, seeds and sampling settings match. A/B order is balanced. Score continuity and harshness separately, average seeds per clip, and apply the listening gate from the plan. Original gain and six/eight-second durations are preserved.

## Compatibility and verification

New checkpoints are explicitly v2 and strictly bind to the implementation, bank, dataset, codec, recipe and statistics provenance. The original 5,000-update source archive is preserved under frozen_guided_v1 with a SHA256 source manifest. `bench.ar_guided_v1` verifies that manifest and runs the historical command in a separate process. For example:

```powershell
.venv-ar/Scripts/python.exe -m bench.ar_guided_v1 src.ar_guided.listen --checkpoint runs/ar_guided/step_005000.pt --bank data/ar_guide_bank --out-dir runs/ar_guided/historical_reexport --device cuda
```

Historical 5,000 checkpoint strict loading passed. A 90-second-bounded retry reproduced the saved 192,000-sample/24 kHz passage with a measured maximum absolute waveform error of 0.000318259; it is not bit-exact. The frozen 5,000 source is not a loader for the 10,000 extension checkpoint. No historical hash acceptance was added to the new loader.

CPU checks cover source/crop determinism, exact trainer resumption, uneven crop counts, short sources, frozen validation, preparation recovery, item corruption and training-statistics reuse. The final standard suite passed all 157 tests (three existing library warnings). All 12 guided tests passed. `uv --cache-dir .cache/uv pip check --python .venv-ar/Scripts/python.exe` passed for 123 installed packages. A workspace-local pytest `--basetemp` is needed in this sandbox because the default Windows temp directory is not writable.

Preparation remains explicit, foreground, atomic per item, and publishes bank.json only at completion. Changing the plan or preparation implementation rejects a partially prepared directory. No test split is accessed. Neither preparation nor tests launch training.
