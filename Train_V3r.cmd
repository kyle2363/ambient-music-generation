@echo off
rem Full-size rerun of the v3 recipe (52.5M, 14 layers, 20k updates, seed 42,
rem soft edge weighting) on the current corpus. Only the data differs from v3.
rem At most MINUTES (default 170) per invocation; run again to resume.
rem Ctrl+C is safe: at most the last 500 updates are lost.
cd /d "%~dp0"
set MINUTES=%1
if "%MINUTES%"=="" set MINUTES=170
set /a WALL=%MINUTES%*60
if exist "runs\ar_v3r\selection.json" (
  echo run v3r already finished
  goto :eof
)
if exist "runs\ar_v3r\last.pt" (
  ".venv-ar\Scripts\python.exe" -m src.ar.train --config configs/ar_v3r.json --device cuda --resume runs/ar_v3r/last.pt --max-wall-seconds %WALL%
) else (
  ".venv-ar\Scripts\python.exe" -m src.ar.train --config configs/ar_v3r.json --device cuda --max-wall-seconds %WALL%
)
