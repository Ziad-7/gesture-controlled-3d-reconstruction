@echo off
cd /d "%~dp0"
".venv-static\Scripts\python.exe" -m gestures.demo %*
if errorlevel 1 pause
