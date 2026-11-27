@echo off
rem V4 step 1 follow-up, run D (hybrid): run A's recipe with no training crop
rem reaching the last 15 s of a recording, then an S-curve from 5 percent to full
rem weight over the 20 s before that. Compare with runs A and C.
rem At most MINUTES (default 90) per invocation; run again to resume.
rem Ctrl+C is safe: at most the last 500 updates are lost.
cd /d "%~dp0"
set MINUTES=%1
if "%MINUTES%"=="" set MINUTES=90
set /a WALL=%MINUTES%*60
if exist "runs\ar_v4a_d\selection.json" (
  echo run D already finished
  goto :eof
)
if exist "runs\ar_v4a_d\last.pt" (
  ".venv-ar\Scripts\python.exe" -m src.ar.train --config configs/ar_v4a_d.json --device cuda --resume runs/ar_v4a_d/last.pt --max-wall-seconds %WALL%
) else (
  ".venv-ar\Scripts\python.exe" -m src.ar.train --config configs/ar_v4a_d.json --device cuda --max-wall-seconds %WALL%
)
