@echo off
rem Loudness review page (before/after excerpts). No model or GPU is loaded.
cd /d "%~dp0"
start "" http://127.0.0.1:7867/
".venv-ar\Scripts\python.exe" -m http.server 7867 --bind 127.0.0.1 --directory runs/loudness_review
pause
