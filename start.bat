@echo off
cd /d "%~dp0"
if not exist "venv\Scripts\python.exe" (
  echo Python virtual environment not found. Create it and install requirements.txt first.
  pause
  exit /b 1
)
"venv\Scripts\python.exe" app.py
pause
