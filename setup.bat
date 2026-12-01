@echo off
setlocal
cd /d "%~dp0"

echo ==================================================
echo  Fastener Inspector - Environment Setup and Launch
echo ==================================================

where python >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python was not found in PATH.
    echo Please install Python 3.10 - 3.12 and check "Add Python to PATH".
    pause
    exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
    echo [1/3] Creating virtual environment in .venv ...
    python -m venv .venv
    if errorlevel 1 (
        echo [ERROR] Failed to create virtual environment.
        pause
        exit /b 1
    )
) else (
    echo [1/3] Existing .venv detected.
)

echo [2/3] Installing dependencies from requirements.txt ...
".venv\Scripts\python.exe" -m pip install --upgrade pip
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 (
    echo [ERROR] Dependency installation failed.
    pause
    exit /b 1
)

echo [3/3] Starting Fastener Inspector at http://127.0.0.1:8000
echo Press Ctrl+C in this window to stop the server.
start "" http://127.0.0.1:8000
".venv\Scripts\python.exe" app.py

endlocal
