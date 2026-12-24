@echo off
rem ===========================================================================
rem Model Breeder - Windows launcher
rem
rem Deliberately tiny and free of multi-line blocks: it only finds a suitable
rem Python and runs tools\launcher.py, which creates the virtual environment,
rem installs the dependencies and starts the app. Change settings in
rem webui-user.bat, not here.
rem
rem   webui.bat                  start - the first run installs everything
rem   webui.bat --reinstall      force a dependency reinstall
rem   webui.bat --skip-venv      use the current Python instead of a venv
rem   webui.bat --doctor         check this PC and say what to fix
rem   webui.bat --test           run the self-tests
rem   webui.bat --check          system check only (same as check-system.bat)
rem   webui.bat --skip-check     skip the automatic check before the first install
rem   webui.bat --shortcuts      (re)create the icon shortcuts
rem ===========================================================================
setlocal EnableExtensions DisableDelayedExpansion
chcp 65001 >nul 2>&1
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
set "HF_HUB_DISABLE_SYMLINKS_WARNING=1"

echo ############################################################
echo   Model Breeder - Gradio Edition
echo ############################################################

if exist "webui-user.bat" call "webui-user.bat"

if not exist "tools\launcher.py" goto :incomplete
if not exist "tools\check_system.py" goto :incomplete
if not exist "core\app.py" goto :incomplete
if not exist "requirements.txt" goto :incomplete
if not exist "core\setup_workspace.py" goto :incomplete

rem ---- find a working Python 3.11 or newer (the Microsoft Store stub fails the test and is skipped) ----
if defined PYTHON goto :have_python
set "PYTHON=py -3"
call :try_python
if not errorlevel 1 goto :have_python
set "PYTHON=python"
call :try_python
if not errorlevel 1 goto :have_python
set "PYTHON=python3"
call :try_python
if not errorlevel 1 goto :have_python
set "PYTHON="
goto :no_python

:try_python
%PYTHON% -c "import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)" >nul 2>&1
exit /b %errorlevel%

:have_python
%PYTHON% -c "import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)" >nul 2>&1
if errorlevel 1 goto :bad_python
echo Folder:  "%CD%"
echo.
%PYTHON% tools\launcher.py %*
set "RC=%errorlevel%"
if "%RC%"=="0" goto :done
echo.
echo Model Breeder stopped with error code %RC% - see the messages above.
echo If you cannot tell why, run   webui.bat --doctor   and read the report.
pause
:done
exit /b %RC%

:no_python
echo.
echo ERROR: Python 3.11 or newer was not found.
echo        Install 64-bit Python 3.12 from https://www.python.org/downloads/
echo        and tick "Add python.exe to PATH" in the installer. If typing python
echo        opens the Microsoft Store, switch off the App execution aliases for
echo        python.exe in Windows Settings under Apps, Advanced app settings.
goto :fail

:bad_python
echo.
echo ERROR: the Python chosen in webui-user.bat is not a working Python 3.11 or newer.
echo        Its value is: %PYTHON%
goto :fail

:incomplete
echo.
echo ERROR: this is not a complete Model Breeder folder - a required file is missing.
echo        Extract the WHOLE zip file first - do not run webui.bat from inside the zip -
echo        and run it from the extracted folder.
goto :fail

:fail
echo.
pause
exit /b 1
