@echo off
rem V4 step 1 follow-up, run C: run A's recipe with no training crop reaching the
rem last 30 s of a recording (exclude_end_seconds). Compare with run A.
rem At most MINUTES (default 90) per invocation; run again to resume.
rem Ctrl+C is safe: at most the last 500 updates are lost.
cd /d "%~dp0"
set MINUTES=%1
if "%MINUTES%"=="" set MINUTES=90
set /a WALL=%MINUTES%*60
if exist "runs\ar_v4a_c\selection.json" (
  echo run C already finished
  goto :eof
)
if exist "runs\ar_v4a_c\last.pt" (
  ".venv-ar\Scripts\python.exe" -m src.ar.train --config configs/ar_v4a_c.json --device cuda --resume runs/ar_v4a_c/last.pt --max-wall-seconds %WALL%
) else (
  ".venv-ar\Scripts\python.exe" -m src.ar.train --config configs/ar_v4a_c.json --device cuda --max-wall-seconds %WALL%
)
