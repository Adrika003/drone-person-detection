@echo off
rem Double-click to start training, or to continue it from the last saved epoch.
powershell.exe -NoExit -ExecutionPolicy Bypass -File "%~dp0scripts\run_training.ps1"
