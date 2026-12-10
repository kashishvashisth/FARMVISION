@echo off
REM ============================================================
REM  Crop Yield Predictor - One-click launcher (Windows)
REM  Double-click this file to install dependencies and run
REM  the app. Open http://127.0.0.1:5000 in your browser.
REM ============================================================

title Crop Yield Predictor

echo.
echo  ================================================
echo    Crop Yield Predictor - Starting up...
echo  ================================================
echo.

REM --- Check Python is installed ---
where python >nul 2>nul
if %errorlevel% neq 0 (
    echo  [ERROR] Python is not installed or not in PATH.
    echo  Please install Python 3.10+ from https://www.python.org/downloads/
    echo  IMPORTANT: tick "Add python.exe to PATH" during installation.
    echo.
    pause
    exit /b 1
)

echo  [1/4] Python found:
python --version
echo.

REM --- Create virtual environment (first run only) ---
if not exist ".venv\Scripts\python.exe" (
    echo  [2/4] Creating virtual environment...
    python -m venv .venv
    if %errorlevel% neq 0 (
        echo  [ERROR] Failed to create virtual environment.
        pause
        exit /b 1
    )
) else (
    echo  [2/4] Virtual environment already exists. Skipping.
)
echo.

REM --- Install / update dependencies ---
echo  [3/4] Installing dependencies (this may take a few minutes on first run)...
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip >nul 2>nul
pip install -r requirements.txt
if %errorlevel% neq 0 (
    echo  [ERROR] Dependency installation failed. Check your internet connection.
    pause
    exit /b 1
)
echo.

REM --- Check the trained model file exists ---
echo  [4/4] Checking for trained model file...
if not exist "downloads\crop_rnn_model (3).h5" (
    echo.
    echo  [WARNING] Model file not found: downloads\crop_rnn_model (3).h5
    echo  The app needs this trained model to start.
    echo  Place your trained model file at:
    echo      %CD%\downloads\crop_rnn_model (3).h5
    echo  ...and run this file again.
    echo.
    pause
    exit /b 1
)
echo  Model file found. Starting the server...
echo.
echo  ================================================
echo    App is running at:  http://127.0.0.1:5000
echo    Press Ctrl+C to stop the server.
echo  ================================================
echo.

python app.py

echo.
echo  Server stopped.
pause
