@echo off
cd /d "%~dp0"
".venv-ar\Scripts\python.exe" -m src.listening_gui --open
pause
