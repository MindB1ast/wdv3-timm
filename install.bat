@echo off
call "%~dp0start_manager.bat" --install %*
exit /b %errorlevel%
