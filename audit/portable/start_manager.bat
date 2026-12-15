@echo off
setlocal
pushd "%~dp0" || exit /b 1
set "PYTHONHOME="
set "PYTHONPATH="
set "PYTHONNOUSERSITE=1"
set "MODE=--launch --no-vocab"
if /i "%~1"=="--retry-vocab" set "MODE=--install"
"python\python.exe" -B -m manager %MODE% %*
set "RESULT=%errorlevel%"
popd
if not "%RESULT%"=="0" if not defined WDV3_NO_PAUSE pause
exit /b %RESULT%
