@echo off
rem Encode the corpus with EnCodec-32k. Ctrl+C to stop; run again to resume.
cd /d "%~dp0"
".venv-ar\Scripts\python.exe" -m src.ar.encode_encodec --out-dir data/encodec_corpus --device cuda
pause
