@echo off
chcp 65001 >nul
cd /d "%~dp0"
if "%~1"=="" if exist "%~dp0桌面版\海报拾光.exe" (
  set "ELECTRON_RUN_AS_NODE="
  start "" /d "%~dp0桌面版" "%~dp0桌面版\海报拾光.exe"
  exit /b 0
)
set "PYTHONHOME="
set "PYTHONPATH="
set "TEMP=%~dp0outputs\temp"
set "TMP=%~dp0outputs\temp"
if not exist "%~dp0outputs\temp" mkdir "%~dp0outputs\temp"
"%~dp0runtime\python.exe" -I -B -X utf8 -m poster_downloader.server %*
if errorlevel 1 pause
