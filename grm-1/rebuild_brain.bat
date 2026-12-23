@echo off
rem Re-assemble brain\grm1_brain.exe from brain\grm1_brain_win64.asm (needs NASM + MinGW-w64 gcc, or MSVC link)
cd /d "%~dp0"
where py >nul 2>&1 && (set PY=py -3) || (set PY=python)
%PY% grm1.py build-brain
