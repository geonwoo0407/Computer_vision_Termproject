@echo off
setlocal
cd /d "%~dp0" || exit /b 1

if not exist ".venv\Scripts\python.exe" (
    echo Run setup_windows.cmd first.
    pause
    exit /b 1
)

if not "%~1"=="" goto explicit_args

".venv\Scripts\python.exe" main.py --dual-realsense
if not errorlevel 1 exit /b 0
pause
exit /b 1

:explicit_args
".venv\Scripts\python.exe" main.py %*
exit /b %errorlevel%
