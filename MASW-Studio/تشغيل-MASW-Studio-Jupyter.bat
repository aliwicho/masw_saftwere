@echo off
setlocal
cd /d "%~dp0"
where conda >nul 2>&1
if errorlevel 1 (
  echo Open Anaconda Prompt, activate masw-env, then run this file.
  pause
  exit /b 1
)
conda run --no-capture-output -n masw-env python -m jupyterlab "????-MASW-Studio.ipynb"
if errorlevel 1 pause
endlocal
