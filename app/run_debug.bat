@echo off
rem Runs Visage Live with a console window so log messages are visible.
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Visage Live is not installed yet - run install.bat first.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" "%~dp0run.py"
pause
