REM The production launcher lives at the project root, because that is where
REM the virtual environment, the requirements and app.py live.  This entry
REM point only forwards to it, keeping the arguments and the exit code.
setlocal

call "%~dp0..\..\start_project_prod.bat" %*
exit /b %ERRORLEVEL%
