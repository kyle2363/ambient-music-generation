@echo off
cd /d "%~dp0"
start "" http://127.0.0.1:7864/
".venv-ar\Scripts\python.exe" -m http.server 7864 --bind 127.0.0.1 --directory runs/codec_compare
pause
