@echo off
set PYTHONUTF8=1
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe ( echo Run 1_setup.bat first & pause & exit /b 1 )
call .venv\Scripts\activate.bat
echo Experiments for the report. The working model is NOT changed. Takes 15-30 min.
python run_experiments.py %*
pause
