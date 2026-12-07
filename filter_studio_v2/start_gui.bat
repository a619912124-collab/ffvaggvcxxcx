@echo off
REM Filter Studio v2 launcher - diplexer GUI on http://127.0.0.1:8766/
REM Double-click to start; the browser opens automatically.
REM -X frozen_modules=off is REQUIRED on this machine's Python runtime.
title Filter Studio v2 (diplexer GUI, port 8766)
setlocal
set PY=C:\Users\arisp\.workbuddy\binaries\python\envs\clean\Scripts\python.exe
set OMP_NUM_THREADS=1
set OPENBLAS_NUM_THREADS=1
set MKL_NUM_THREADS=1
cd /d "%~dp0"
echo Starting Filter Studio v2 on http://127.0.0.1:8766/ ...
echo (close this window to stop the GUI)
REM open the browser once the server is up
start "" /min cmd /c "timeout /t 3 /nobreak >nul & start http://127.0.0.1:8766/"
"%PY%" -X frozen_modules=off -m filtersyn.gui_server --port 8766
echo.
echo Server exited. If it failed, read the error above.
pause
