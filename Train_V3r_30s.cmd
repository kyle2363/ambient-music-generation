@echo off
rem Continue v3r on 30 s crops: explicit warm start from runs/ar_v3r/best.pt
rem (init_from in the config), fresh optimizer, 8k updates, peak LR 1e-4.
rem At most MINUTES (default 170) per invocation; run again to resume.
rem Ctrl+C is safe: at most the last 500 updates are lost.
cd /d "%~dp0"
set MINUTES=%1
if "%MINUTES%"=="" set MINUTES=170
set /a WALL=%MINUTES%*60
if exist "runs\ar_v3r_30s\selection.json" (
  echo run v3r_30s already finished
  goto :eof
)
if exist "runs\ar_v3r_30s\last.pt" (
  ".venv-ar\Scripts\python.exe" -m src.ar.train --config configs/ar_v3r_30s.json --device cuda --resume runs/ar_v3r_30s/last.pt --max-wall-seconds %WALL%
) else (
  ".venv-ar\Scripts\python.exe" -m src.ar.train --config configs/ar_v3r_30s.json --device cuda --max-wall-seconds %WALL%
)
