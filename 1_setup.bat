@echo off
set PYTHONUTF8=1
cd /d "%~dp0"

echo === Step 1/4: checking Python ===
set "PY="
where py >nul 2>&1 && set "PY=py"
if not defined PY ( where python >nul 2>&1 && set "PY=python" )
if not defined PY (
  echo ERROR: Python not found. Install it from https://www.python.org/downloads/windows/
  pause
  exit /b 1
)
%PY% --version

echo === Step 2/4: creating virtual environment .venv ===
if not exist .venv\Scripts\python.exe %PY% -m venv .venv
if not exist .venv\Scripts\python.exe (
  echo ERROR: could not create .venv - copy the text above into the chat
  pause
  exit /b 1
)
call .venv\Scripts\activate.bat
python --version

echo === Step 3/4: installing libraries (a few minutes) ===
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
if errorlevel 1 (
  echo.
  echo ERROR while installing libraries - copy the text above into the chat
  pause
  exit /b 1
)
python -c "import mediapipe, cv2, sklearn, flask; print('Libraries OK, mediapipe', mediapipe.__version__)"
if errorlevel 1 ( pause & exit /b 1 )

echo === Step 4/4: downloading MediaPipe model ===
python download_model.py
if errorlevel 1 ( pause & exit /b 1 )

echo.
echo ==========================================
echo  DONE! Next: 2_prepare_data.bat
echo ==========================================
pause
