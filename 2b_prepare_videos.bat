@echo off
set PYTHONUTF8=1
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe ( echo Run 1_setup.bat first & pause & exit /b 1 )
call .venv\Scripts\activate.bat
rem Videos must be unpacked into datasets\videos_part1 ... datasets\videos_part5
echo === Step 1: checking videos and verifying letter labels (3-10 min) ===
python extract_video_dataset.py %* --verify
if errorlevel 1 ( pause & exit /b 1 )
echo.
echo Read the result above. Continue only if it says the hypothesis is CONFIRMED.
choice /m "Start extracting hand landmarks from videos (takes 20-60 min)"
if errorlevel 2 exit /b 0
python extract_video_dataset.py %*
if errorlevel 1 ( pause & exit /b 1 )
python make_alphabet.py
echo.
echo Next: 3_train.bat
pause
