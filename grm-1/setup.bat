@echo off
rem GRM-1 setup: brain.exe (prebuilt, rebuilt only if missing) + worker.med + model.wmm
cd /d "%~dp0"
where py >nul 2>&1 && (set PY=py -3) || (set PY=python)
if not exist brain\grm1_brain.exe %PY% grm1.py build-brain || goto :err
%PY% grm1.py build || goto :err
%PY% grm1.py train || goto :err
%PY% grm1.py selftest || goto :err
echo.
echo Done. Run chat.bat
goto :eof
:err
echo.
echo Setup failed - see README_WINDOWS.md
exit /b 1
