@echo off
cd /d "%~dp0"
".venv-ar\Scripts\python.exe" -m src.listening_gui --panel runs/ar_reference_ceiling --port 7862 --open
pause
