@echo off
rem One training burst on corpus v2 (default 90 minutes). Usage: Train_EnCodec_Burst.cmd [minutes]
rem Ctrl+C is safe: at most the last 500 updates are lost. Run again to continue.
rem Requires data/encodec_corpus_v2 (Encode_EnCodec.cmd). Earlier runs stay in runs/ar_encodec (v1) and runs/ar_encodec_v2.
cd /d "%~dp0"
set MINUTES=%1
if "%MINUTES%"=="" set MINUTES=90
set /a WALL=%MINUTES%*60
if exist "runs\ar_encodec_v3\last.pt" (
  ".venv-ar\Scripts\python.exe" -m src.ar.train --config configs/ar_encodec_v3.json --device cuda --resume runs/ar_encodec_v3/last.pt --max-wall-seconds %WALL%
) else (
  ".venv-ar\Scripts\python.exe" -m src.ar.train --config configs/ar_encodec_v3.json --device cuda --max-wall-seconds %WALL%
)
pause
