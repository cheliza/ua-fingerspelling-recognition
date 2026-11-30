@echo off
set PYTHONUTF8=1
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe ( echo Run 1_setup.bat first & pause & exit /b 1 )
call .venv\Scripts\activate.bat
rem Without arguments uses datasets\frame data. Another path: 2_prepare_data.bat "C:\...\frame data"
echo === Checking dataset (nothing is processed yet) ===
python extract_frame_dataset.py %* --check
if errorlevel 1 ( pause & exit /b 1 )
echo.
choice /m "Start extracting hand landmarks"
if errorlevel 2 exit /b 0
python extract_frame_dataset.py %*
if errorlevel 1 ( pause & exit /b 1 )
python make_alphabet.py %*
echo.
echo Next: 3_train.bat
pause
