@echo off
rem Opens the 3D viewer with hand control on. Extra arguments go to the viewer.
rem The first run installs what it needs into .venv-viewer (Python 3.12 or newer required).
setlocal
cd /d "%~dp0"
set "CHECK=import sys, importlib.util as u; sys.exit(any(u.find_spec(m) is None for m in ('polyscope', 'mediapipe', 'cv2', 'scipy', 'trimesh', 'PIL')))"

rem An environment you already set up is used as it is.
set "PY=.venv\Scripts\python.exe"
if exist "%PY%" "%PY%" -c "%CHECK%" && goto run
set "PY=..\.venv\Scripts\python.exe"
if exist "%PY%" "%PY%" -c "%CHECK%" && goto run

rem The copy of the lock file is written last, so an interrupted or outdated install is repeated.
set "PY=.venv-viewer\Scripts\python.exe"
if exist "%PY%" fc /b requirements-lock.txt .venv-viewer\installed.txt >nul 2>&1 && goto run

set "BASE="
for %%V in (3.14 3.13 3.12) do if not defined BASE py -%%V -c "" >nul 2>&1 && set "BASE=py -%%V"
if not defined BASE python -c "import sys; sys.exit(not (3, 12) <= sys.version_info[:2] <= (3, 14))" >nul 2>&1 && set "BASE=python"
if not defined BASE goto nopython

echo First run: installing the viewer. This needs internet and can take several minutes.
if not exist "%PY%" %BASE% -m venv .venv-viewer
if errorlevel 1 goto failed
"%PY%" -m pip install --disable-pip-version-check -r requirements-lock.txt
if errorlevel 1 goto failed
copy /y requirements-lock.txt .venv-viewer\installed.txt >nul
echo Installed.

:run
set "RESULTS=results\reconstruction\synthetic"
if exist "results\models" set "RESULTS=results\models"
if exist "results\jobs" set "RESULTS=results\jobs"
if exist "results\jobs\accurate" set "RESULTS=results\jobs\accurate"
"%PY%" -m app --gestures --results "%RESULTS%" %*
if errorlevel 1 goto stopped
exit /b 0

:nopython
echo Python 3.12, 3.13 or 3.14 (64-bit) was not found.
echo Install it from https://www.python.org/downloads/ and open this file again.
goto stopped

:failed
echo.
echo The installation did not finish. Check the internet connection and open this file again.

:stopped
pause
exit /b 1
