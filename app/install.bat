@echo off
setlocal EnableExtensions
cd /d "%~dp0"
title Visage Live - installer
echo.
echo  ==============================================================
echo    Visage Live - installer
echo    Options: install.bat [--cpu ^| --directml ^| --cuda] [--skip-models]
echo  ==============================================================
echo.

set "PYEXE="
call :findpy 3.12
if not defined PYEXE call :findpy 3.11
if not defined PYEXE call :findpy 3.13
if not defined PYEXE call :findpy_path
if not defined PYEXE goto :nopython
echo  Using Python: %PYEXE%

if exist ".venv\Scripts\python.exe" goto :havevenv
echo  Creating a private Python environment in .venv ...
"%PYEXE%" -m venv .venv
if errorlevel 1 goto :fail

:havevenv
".venv\Scripts\python.exe" -m pip install --upgrade pip --disable-pip-version-check --no-cache-dir --quiet
if errorlevel 1 goto :fail
".venv\Scripts\python.exe" scripts\install_helper.py %*
if errorlevel 1 goto :fail

echo.
echo  ==============================================================
echo    Installation finished.
echo    Start Visage Live from the desktop shortcut or with run.bat
echo  ==============================================================
echo.
pause
exit /b 0

:findpy
for /f "delims=" %%P in ('py -%1 -c "import sys; print(sys.executable)" 2^>nul') do set "PYEXE=%%P"
exit /b 0

:findpy_path
for /f "delims=" %%P in ('python -c "import sys; print(sys.executable) if (3,11) <= sys.version_info[:2] <= (3,13) and sys.maxsize > 2**32 else None" 2^>nul') do set "PYEXE=%%P"
if "%PYEXE%"=="None" set "PYEXE="
exit /b 0

:nopython
echo.
echo  64-bit Python 3.11, 3.12 or 3.13 was not found.
echo.
echo  Install Python 3.12 from https://www.python.org/downloads/windows/
echo  (tick "Add python.exe to PATH"), or run:  winget install Python.Python.3.12
echo  Then run install.bat again.
echo.
pause
exit /b 1

:fail
echo.
echo  Installation failed - see the messages above.
echo  Tip: run check_system.bat for a diagnosis, or install.bat --cpu for a CPU-only setup.
echo.
pause
exit /b 1
