@echo off
rem Latent diffusion on 60 s windows (1,292 latents): warm start from
rem runs/ld_v1_base/step_030000.pt (init_from in the config), fresh optimizer,
rem batch 16, the same latents per update as the 30 s run (14.1 GB allocated,
rem 14.6 GB reserved with EMA: it needs the GPU to itself). --memory-fraction 0.95
rem turns any overflow into an error instead of a crawl through shared memory.
rem Plug the laptop in: on battery the GPU throttles.
rem At most MINUTES (default 170) per invocation; run again to resume.
rem Ctrl+C is safe: at most the last 500 updates are lost.
cd /d "%~dp0"
set MINUTES=%1
if "%MINUTES%"=="" set MINUTES=170
if exist "runs\ld_v1_base_60s\last.pt" (
  ".venv-ar\Scripts\python.exe" -m src.ld.train --config configs/ld_v1_base_60s.json --device cuda --resume runs/ld_v1_base_60s/last.pt --max-minutes %MINUTES% --memory-fraction 0.95
) else (
  ".venv-ar\Scripts\python.exe" -m src.ld.train --config configs/ld_v1_base_60s.json --device cuda --max-minutes %MINUTES% --memory-fraction 0.95
)
