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

rem The official Python package for Windows (python.org publishes it on nuget.org).
rem Used only when this PC has no suitable Python. It needs no administrator
rem rights and changes nothing outside this folder.
set "PYVER=3.12.10"
set "PYSHA=0eb85c2dfccccf1b17352de4c397f69194035b7d37149eacc16f1147d93de3b8"
set "SYS=%SystemRoot%\System32"
rem A folder name that the console cannot show must not stop Python or pip.
set "PYTHONIOENCODING=:replace"

set "PYEXE="
if exist "python\python.exe" set "PYEXE=%~dp0python\python.exe"
if not defined PYEXE call :findpy 3.12
if not defined PYEXE call :findpy 3.11
if not defined PYEXE call :findpy 3.13
if not defined PYEXE call :findpy_path
if not defined PYEXE call :getpython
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
for /f "delims=" %%P in ('py -%1 -c "import sys; print(sys.executable) if sys.maxsize > 2**32 else None" 2^>nul') do set "PYEXE=%%P"
if "%PYEXE%"=="None" set "PYEXE="
exit /b 0

:findpy_path
for /f "delims=" %%P in ('python -c "import sys; print(sys.executable) if (3,11) <= sys.version_info[:2] <= (3,13) and sys.maxsize > 2**32 else None" 2^>nul') do set "PYEXE=%%P"
if "%PYEXE%"=="None" set "PYEXE="
exit /b 0

:getpython
echo  Python was not found on this PC.
echo  Downloading a private copy of Python %PYVER% (14 MB) into this folder ...
if exist "python.tmp" rmdir /s /q "python.tmp"
"%SYS%\curl.exe" -fL --ssl-no-revoke --retry 3 --connect-timeout 20 -o python.download "https://api.nuget.org/v3-flatcontainer/python/%PYVER%/python.%PYVER%.nupkg"
if errorlevel 1 goto :getpython_failed
set "HASH="
for /f "skip=1 delims=" %%H in ('%SYS%\certutil.exe -hashfile python.download SHA256') do if not defined HASH set "HASH=%%H"
if not defined HASH goto :getpython_failed
set "HASH=%HASH: =%"
if /i "%HASH%"=="%PYSHA%" goto :getpython_unpack
echo  The downloaded file is damaged - it was not used.
goto :getpython_failed

:getpython_unpack
mkdir "python.tmp"
"%SYS%\tar.exe" -xf python.download -C python.tmp tools
if errorlevel 1 goto :getpython_failed
move "python.tmp\tools" "python" >nul
if errorlevel 1 goto :getpython_failed
rmdir /s /q "python.tmp"
del /q python.download
if exist "python\python.exe" set "PYEXE=%~dp0python\python.exe"
exit /b 0

:getpython_failed
if exist python.download del /q python.download
if exist "python.tmp" rmdir /s /q "python.tmp"
exit /b 0

:nopython
echo.
echo  Python could not be downloaded automatically. Check the internet connection
echo  and run install.bat again.
echo.
echo  Or install it yourself: Python 3.12 from https://www.python.org/downloads/windows/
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
