@echo off
rem Starts the detection web page and opens it in the browser. Close this window to stop it.
cd /d "%~dp0.."
title Drone person detection - web page
if not exist ".venv\Scripts\python.exe" (
    echo This copy is not set up yet.
    echo First double-click setup.bat in the main folder ^(one time only, downloads about 3 GB^).
    echo Then double-click app\start_app.bat again.
    echo.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" -I app\app.py %*
pause
