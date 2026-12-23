@echo off
rem Rend la video explicative GRM-1 en MP4 (1080p). Options: --preview --lang en --prompt "..." --speed 1.2
cd /d "%~dp0"
where py >nul 2>&1 && (set PY=py -3) || (set PY=python)
%PY% -m pip install --quiet pillow numpy imageio-ffmpeg
%PY% make_video.py %*
