@echo off
REM Filter Studio launcher - starts the synthesis GUI on http://127.0.0.1:8765/
REM -X frozen_modules=off is REQUIRED on this machine's Python runtime.
setlocal
set PY=C:\Users\arisp\.workbuddy\binaries\python\envs\clean\Scripts\python.exe
set OMP_NUM_THREADS=1
set OPENBLAS_NUM_THREADS=1
set MKL_NUM_THREADS=1
cd /d "%~dp0"
echo Starting Filter Studio on http://127.0.0.1:8765/ ...
"%PY%" -X frozen_modules=off -m filtersyn.gui_server
pause
