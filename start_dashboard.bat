@echo off
cd /d "%~dp0"
echo Starting Live Video Transcriber Dashboard on http://127.0.0.1:8765 ...
start "" "http://127.0.0.1:8765"
".\.venv\Scripts\python.exe" cli.py web --host 127.0.0.1 --port 8765
pause
