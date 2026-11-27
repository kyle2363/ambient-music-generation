@echo off
rem V4 step 1 on the 382 h corpus (fingerprint d41d74aa): run A2 (run A's recipe
rem again, the control on this corpus) then run D (hybrid end weighting).
rem Each run gets at most MINUTES (default 90) per invocation; run again to resume.
rem Ctrl+C is safe: at most the last 500 updates of the current run are lost.
cd /d "%~dp0"
set MINUTES=%1
if "%MINUTES%"=="" set MINUTES=90
set /a WALL=%MINUTES%*60
for %%R in (a2 d) do call :run %%R
goto :eof

:run
if exist "runs\ar_v4a_%1\selection.json" (
  echo run %1 already finished
  goto :eof
)
if exist "runs\ar_v4a_%1\last.pt" (
  ".venv-ar\Scripts\python.exe" -m src.ar.train --config configs/ar_v4a_%1.json --device cuda --resume runs/ar_v4a_%1/last.pt --max-wall-seconds %WALL%
) else (
  ".venv-ar\Scripts\python.exe" -m src.ar.train --config configs/ar_v4a_%1.json --device cuda --max-wall-seconds %WALL%
)
goto :eof
