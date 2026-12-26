@echo off
rem Opens the 3D viewer with hand control on. Extra arguments go to the viewer.
cd /d "%~dp0"
set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=..\.venv\Scripts\python.exe"
if not exist "%PY%" (
    echo No Python environment found. Create .venv here and install requirements.txt first.
    pause
    exit /b 1
)
set "RESULTS=results\reconstruction\synthetic"
if exist "results\models" set "RESULTS=results\models"
if exist "results\jobs" set "RESULTS=results\jobs"
if exist "results\jobs\accurate" set "RESULTS=results\jobs\accurate"
"%PY%" -m app --gestures --results "%RESULTS%" %*
if errorlevel 1 pause
