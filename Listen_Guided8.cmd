@echo off
cd /d "%~dp0"
".venv-ar\Scripts\python.exe" -m src.listening_gui --panel runs/ar_guided8/listening_5000 --port 7863 --open
pause
