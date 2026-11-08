# Controlled DAC-8 pilot

Config: `configs/ar_pilot_dac8.json`. Expanded original-only dataset; fresh run
`runs/ar_pilot_dac8`. Width 256, six layers, eight heads/four KV heads, FF 768,
dropout 0.05, eight-second clips, batch four/accumulation four, bf16. Inherited
AdamW and 100-update warmup; 10,000-update cosine horizon. Two routine exports
every 500 updates. Validation every 250; resumable checkpoints every 500.

Start manually when the machine is available. First listening gate:

```powershell
.\.venv-ar\Scripts\python.exe -m src.ar.train --config configs/ar_pilot_dac8.json --device cuda --stop-after 2000 --no-finalize
```

On interruption, rerun with `--resume runs/ar_pilot_dac8/last.pt` and set
`--stop-after` to the number of additional updates remaining to the next gate.
Partial accumulated gradients are discarded; only saved completed boundaries
resume. Do not use `--extend-steps`: the 10,000-update schedule is already fixed.

At 2,000, 5,000 and 10,000, export the same listening panel:

```powershell
.\.venv-ar\Scripts\python.exe -m bench.ar_dac8_listen --checkpoint runs/ar_pilot_dac8/last.pt --out-dir runs/ar_pilot_dac8/listening_10000 --device cuda
# Frozen DAC-4 baseline, exported once with the identical panel/settings:
.\.venv-ar\Scripts\python.exe -m bench.ar_dac8_listen --checkpoint runs/ar_pilot/best.pt --out-dir runs/ar_pilot_dac8/dac4_reference --device cuda
```

Change the listening output directory for later gates. The panel in
`configs/ar_dac8_listening.json` fixes three shared validation source identities,
ten-second crop starts, two-second prompts, seed 42, temperature 1/top-k 250/
top-p 1. It exports only six generated seconds for scoring, with separate prompt
and reference files, and generated-only repetition/entropy per codebook. The
earlier failure passage remains unidentified. Old preprocessing provenance and
augmented-source leakage limit claims about matching and old validation scores.

After listening approval, resume to 5,000:

```powershell
.\.venv-ar\Scripts\python.exe -m src.ar.train --config configs/ar_pilot_dac8.json --device cuda --resume runs/ar_pilot_dac8/last.pt --stop-after 3000 --no-finalize
```

After the next review, finish to 10,000 with full candidate selection:

```powershell
.\.venv-ar\Scripts\python.exe -m src.ar.train --config configs/ar_pilot_dac8.json --device cuda --resume runs/ar_pilot_dac8/last.pt --stop-after 5000
```

Compare per-codebook validation CE rather than eight/four-stream averages.
Cleaner sound plus stronger musical continuity across prompts warrants considering
a larger run. Cleaner drones/screeches warrant investigating coarse-token
prediction first. No test split is used for these decisions. No training was
started while preparing this configuration.
