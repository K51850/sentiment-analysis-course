@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [ERROR] .venv not found. Create it first:
    echo     py -3.11 -m venv .venv
    echo     .venv\Scripts\python -m pip install -r requirements.txt
    pause
    exit /b 1
)

echo Starting demo server: http://127.0.0.1:8765
echo Press Ctrl+C to stop.
echo.
".venv\Scripts\python.exe" "src\demo_server.py"
pause
