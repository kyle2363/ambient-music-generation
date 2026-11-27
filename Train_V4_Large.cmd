@echo off
rem V4 large model: 125.9M (width 768, 16 layers), 30 s crops, no training crop
rem reaching the last 30 s of a recording, 20k updates. About 0.94 s per update
rem and 11.9 GB peak, so about three sessions. Do not change the corpus until it
rem finishes: a reassembled corpus cannot be resumed.
rem At most MINUTES (default 170) per invocation; run again to resume.
rem Ctrl+C is safe: at most the last 500 updates are lost.
cd /d "%~dp0"
set MINUTES=%1
if "%MINUTES%"=="" set MINUTES=170
set /a WALL=%MINUTES%*60
if exist "runs\ar_v4_large\selection.json" (
  echo run v4_large already finished
  goto :eof
)
if exist "runs\ar_v4_large\last.pt" (
  ".venv-ar\Scripts\python.exe" -m src.ar.train --config configs/ar_v4_large.json --device cuda --resume runs/ar_v4_large/last.pt --max-wall-seconds %WALL%
) else (
  ".venv-ar\Scripts\python.exe" -m src.ar.train --config configs/ar_v4_large.json --device cuda --max-wall-seconds %WALL%
)
