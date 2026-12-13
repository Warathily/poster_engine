@echo off
chcp 65001 >nul
cd /d "%~dp0"
set "ELECTRON_RUN_AS_NODE="
if not exist "%~dp0桌面版\海报拾光.exe" (
  echo 尚未生成桌面版，请先完成打包。
  pause
  exit /b 1
)
start "" /d "%~dp0桌面版" "%~dp0桌面版\海报拾光.exe"
