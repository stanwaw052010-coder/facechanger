@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Visage Live is not installed yet - run install.bat first.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" download_models.py %*
pause
