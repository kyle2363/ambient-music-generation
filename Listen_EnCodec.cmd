@echo off
rem Listening room for the EnCodec AR samples (no model or GPU is loaded).
cd /d "%~dp0"
start "" http://127.0.0.1:7865/
".venv-ar\Scripts\python.exe" -m http.server 7865 --bind 127.0.0.1 --directory runs/ar_encodec/listening_final
pause
