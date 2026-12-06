@echo off
setlocal
cd /d "%~dp0" || exit /b 1

if not exist ".venv\Scripts\python.exe" (
    py -3.12 -m venv .venv
    if errorlevel 1 goto failed
)

".venv\Scripts\python.exe" -m pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision
if errorlevel 1 goto failed

".venv\Scripts\python.exe" -m pip install -r requirements.txt -r ..\requirements.txt
if errorlevel 1 goto failed

echo Setup complete. Run run_windows.cmd to open two RealSense RGB-D cameras.
exit /b 0

:failed
echo Setup failed. Check the error above and confirm 64-bit Python 3.12 is installed.
exit /b 1
