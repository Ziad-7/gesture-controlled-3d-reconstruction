@echo off
cd /d "%~dp0"
if not exist ".venv-static\Scripts\python.exe" (
    echo First run: follow the Windows setup in docs\static-gestures.md.
    pause
    exit /b 1
)
if not exist "gestures\gesture_v4_bundle\hand_landmarker.task" (
    echo Missing gestures\gesture_v4_bundle\hand_landmarker.task. Restore it from Git.
    pause
    exit /b 1
)
".venv-static\Scripts\python.exe" -m gestures.demo %*
if errorlevel 1 (
    pause
    exit /b 1
)
