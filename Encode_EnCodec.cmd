@echo off
rem Encode corpus v2 with EnCodec-32k (loudness-normalized, 60-minute cap, song-family splits).
rem Loops and self-repeating mixes stay at 20 minutes (configs/encodec_v2_cap_overrides.json).
rem Ctrl+C to stop; run again to resume. Never starts training.
cd /d "%~dp0"
".venv-ar\Scripts\python.exe" -m src.ar.encode --out-dir data/encodec_corpus_v2 --device cuda --max-minutes 60 --cap-overrides configs/encodec_v2_cap_overrides.json
pause
