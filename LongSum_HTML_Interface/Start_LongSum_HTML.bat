@echo off
title LongSum - HTML Interface
cd /d "%~dp0"
echo Starting LongSum browser interface...
where py >nul 2>nul
if %errorlevel%==0 (
  start "" http://127.0.0.1:8765
  py -3 server.py
) else (
  start "" http://127.0.0.1:8765
  python server.py
)
pause
