@echo off
rem tqstudio: starts the web app on this pc with the first Python that exists and has the app's packages
rem (tensorquant, fastapi, uvicorn), then opens it in the browser. Close this window to stop the app.
rem A new pc: add its interpreter to the list below (or set TQSTUDIO_PYTHON).
setlocal EnableDelayedExpansion
set PORT=8080
set TF_ENABLE_ONEDNN_OPTS=0
set PYTHONIOENCODING=utf-8
cd /d "%~dp0"

set PY=
for %%P in (
    "%TQSTUDIO_PYTHON%"
    "%LOCALAPPDATA%\Programs\tqenv\Scripts\python.exe"
    "C:\Users\S542279\AppData\Local\Programs\tqenv\Scripts\python.exe"
    "C:\dev\virtual_envs\tqenv\Scripts\python.exe"
    "%~dp0.venv\Scripts\python.exe"
) do (
    if not defined PY if not "%%~P"=="" if exist "%%~P" (
        "%%~P" -c "import importlib.util as u, sys; sys.exit(0 if all(u.find_spec(m) for m in ('tensorquant', 'fastapi', 'uvicorn')) else 1)" >nul 2>&1
        if !errorlevel! equ 0 (set "PY=%%~P") else (echo   no packages: %%~P)
    )
)
if not defined PY (
    echo No Python with tensorquant, fastapi and uvicorn found: add this pc's interpreter to tqstudio.cmd
    pause
    exit /b 1
)
echo Python: %PY%

rem an app already listening on the port (an older tqstudio, started before a pull) would keep the port and serve the
rem old code: a Python process there is stopped; any other program is left alone (stop it, or change PORT above)
for /f "tokens=5" %%I in ('netstat -ano ^| findstr /r /c:":%PORT% .*LISTENING"') do call :stop_old %%I
if defined BLOCKED (
    echo Port %PORT% is used by !BLOCKED!: close it or change PORT in tqstudio.cmd.
    pause
    exit /b 1
)
for /l %%W in (1,1,10) do (
    netstat -ano | findstr /r /c:":%PORT% .*LISTENING" >nul && timeout /t 1 /nobreak >nul
)

rem the browser once the app answers (TensorFlow loads first: up to 90 s)
start "" /min powershell -NoProfile -WindowStyle Hidden -Command "for ($i = 0; $i -lt 90; $i++) { try { Invoke-WebRequest -UseBasicParsing -TimeoutSec 2 http://localhost:%PORT% | Out-Null; Start-Process http://localhost:%PORT%; break } catch { Start-Sleep 1 } }"

"%PY%" -m tqstudio --port %PORT% --data live
pause
exit /b

:stop_old
set "NAME="
for /f "tokens=1 delims=," %%N in ('tasklist /fi "PID eq %1" /fo csv /nh') do set "NAME=%%~N"
if /i "%NAME%"=="python.exe" goto kill_old
if /i "%NAME%"=="pythonw.exe" goto kill_old
if defined NAME set "BLOCKED=%NAME% (pid %1)"
exit /b
:kill_old
echo Stopping the app already running on port %PORT% (%NAME%, pid %1)
taskkill /PID %1 /T /F >nul 2>&1
exit /b
