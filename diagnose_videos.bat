@echo off
set PYTHONUTF8=1
cd /d "%~dp0"
call .venv\Scripts\activate.bat
python diagnose_videos.py
pause
