@echo off
rem Starts the Room Scan server for the phone app. The dashboard opens in the browser and shows the pairing code.
title Room Scan server
cd /d "%~dp0"
set "PY=%USERPROFILE%\roomscan\venv\Scripts\python.exe"
if not exist "%PY%" set "PY=%~dp0.venv\Scripts\python.exe"
if not exist "%PY%" (
  echo The Python environment is missing. See docs\SERVER.md, section Setup.
  pause
  exit /b 1
)
"%PY%" -m server %*
if errorlevel 1 pause
