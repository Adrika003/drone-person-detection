@echo off
rem One-time setup: makes a private copy of Python for this project and installs the libraries.
rem Downloads about 3 GB. If it stops (for example the internet drops), run it again: it continues.
cd /d "%~dp0"
title Setup - drone person detection

py -3.12 --version >nul 2>&1
if errorlevel 1 (
    echo Python 3.12 was not found on this computer.
    echo Install it from https://www.python.org/downloads/windows/
    echo   ^(pick a Python 3.12 "Windows installer (64-bit)"^), then run setup.bat again.
    pause
    exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
    echo Creating the project's own Python ...
    py -3.12 -m venv .venv || goto :error
)

echo.
echo Installing libraries. This downloads about 3 GB and can take 10 to 30 minutes ...
".venv\Scripts\python.exe" -m pip install --upgrade pip || goto :error
".venv\Scripts\python.exe" -m pip install -r requirements.txt --resume-retries 10 || goto :error

rem Keep everything on this computer: turn off Ultralytics usage statistics.
".venv\Scripts\yolo.exe" settings sync=False >nul 2>&1

echo.
".venv\Scripts\python.exe" -I scripts\check_env.py
echo.
echo Setup finished. To start, double-click app\start_app.bat
pause
exit /b 0

:error
echo.
echo Setup stopped with an error. Scroll up to see why, then run setup.bat again.
pause
exit /b 1
