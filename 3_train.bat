@echo off
set PYTHONUTF8=1
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe ( echo Run 1_setup.bat first & pause & exit /b 1 )
call .venv\Scripts\activate.bat
echo === Part 1: comparing 4 classifiers on static letters (single frames) ===
python train.py --only-static %*
if errorlevel 1 ( pause & exit /b 1 )
if exist data\videos\videos.npz (
  echo.
  echo === Part 2: full system - hand shape + motion, missing letters from videos ===
  python train_full.py
)
echo.
echo Charts and metrics are in the reports folder. Next: 4_web.bat
pause
