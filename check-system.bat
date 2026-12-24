@echo off
rem ===========================================================================
rem Model Breeder - system check
rem
rem Looks at this PC (Python, disk space, memory, graphics card, internet) and
rem says what to fix BEFORE anything is downloaded. It changes nothing.
rem The report is also saved to model_breeder_data\logs\system_check.txt
rem ===========================================================================
setlocal EnableExtensions DisableDelayedExpansion
chcp 65001 >nul 2>&1
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
if exist "webui-user.bat" call "webui-user.bat"
if not exist "tools\check_system.py" goto :incomplete

if defined PYTHON goto :run
set "PYTHON=py -3"
%PYTHON% -c "import sys" >nul 2>&1
if not errorlevel 1 goto :run
set "PYTHON=python"
%PYTHON% -c "import sys" >nul 2>&1
if not errorlevel 1 goto :run
set "PYTHON=python3"
%PYTHON% -c "import sys" >nul 2>&1
if not errorlevel 1 goto :run
echo.
echo Python was not found. Install Python 3.11 or newer from https://www.python.org/downloads/
echo and tick "Add python.exe to PATH" during setup, then run this file again.
echo.
pause
exit /b 1

:run
%PYTHON% tools\check_system.py --save %*
echo.
pause
exit /b 0

:incomplete
echo ERROR: tools\check_system.py is missing - this is not a complete Model Breeder folder.
pause
exit /b 1
