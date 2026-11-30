@echo off
set PYTHONUTF8=1
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe ( echo Run 1_setup.bat first & pause & exit /b 1 )
call .venv\Scripts\activate.bat
echo Picking one typical example frame per letter for the web "Alphabet" tab...
python make_alphabet.py %*
pause
