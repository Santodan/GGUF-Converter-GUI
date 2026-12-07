@echo off
setlocal
set PYTHONUTF8=1
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" web_ui.py %*
) else if exist "venv\Scripts\python.exe" (
    "venv\Scripts\python.exe" web_ui.py %*
) else (
    python web_ui.py %*
)
if errorlevel 1 pause
