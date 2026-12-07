@echo off
REM PZ Studio 启动器 - 零极点综合 http://127.0.0.1:8770/
REM 双击启动；启动前会关掉上一次的 8770 实例（否则 Windows 允许双 LISTEN，
REM 浏览器可能连到旧进程，看到旧界面）。
title PZ Studio (零极点综合, port 8770)
setlocal
set PY=C:\Users\arisp\.workbuddy\binaries\python\envs\clean\Scripts\python.exe
set OMP_NUM_THREADS=1
set OPENBLAS_NUM_THREADS=1
set MKL_NUM_THREADS=1
cd /d "%~dp0"

echo Stopping previous instance on port 8770 ...
for /f "tokens=5" %%a in ('netstat -ano ^| findstr "LISTENING" ^| findstr ":8770"') do taskkill /F /PID %%a >nul 2>&1

echo Starting PZ Studio on http://127.0.0.1:8770/ ...
start "" /min cmd /c "timeout /t 2 /nobreak >nul & start http://127.0.0.1:8770/"
"%PY%" -X frozen_modules=off -m pzsyn.web 8770
echo.
echo Server exited. If it failed, read the error above.
pause
