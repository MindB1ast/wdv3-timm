@echo off
setlocal
pushd "%~dp0" || exit /b 1
set "PYTHONHOME="
set "PYTHONPATH="
set "PYTHON_MANAGER_AUTOMATIC_INSTALL=false"
set "VIRTUAL_ENV="
set "RUN="
py -3.12 -V >nul 2>&1 && set "RUN=py -3.12"
if not defined RUN uv run --offline --no-project --python 3.12 python -V >nul 2>&1 && set "RUN=uv run --offline --no-project --python 3.12 python"
if not defined RUN python -c "import sys;sys.exit(sys.version_info[:2]!=(3,12))" >nul 2>&1 && set "RUN=python"
if not defined RUN (
  echo Python 3.12 is required. Install from python.org or run: uv python install 3.12
  popd
  if not defined WDV3_NO_PAUSE pause
  exit /b 1
)
%RUN% -B manager_launcher.py %*
set "RESULT=%errorlevel%"
popd
if not "%RESULT%"=="0" if not defined WDV3_NO_PAUSE pause
exit /b %RESULT%
