@echo off
set TF_ENABLE_ONEDNN_OPTS=0
set VENV=C:\Users\S542279\AppData\Local\Programs\tqenv
cd /d "%~dp0"
"%VENV%\Scripts\python.exe" -m tqstudio --port 8080 --data live
pause
