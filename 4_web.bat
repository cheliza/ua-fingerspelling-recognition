@echo off
set PYTHONUTF8=1
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe ( echo Run 1_setup.bat first & pause & exit /b 1 )
call .venv\Scripts\activate.bat
echo Opening http://127.0.0.1:5000 - keep this window open while using the app
start "" http://127.0.0.1:5000
python web_app.py
pause
