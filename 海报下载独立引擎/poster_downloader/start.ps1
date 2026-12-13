param([string]$PythonPath = '')
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
if (-not $PythonPath) { $PythonPath = Join-Path (Split-Path -Parent $PSScriptRoot) 'runtime\python.exe' }
& $PythonPath -X utf8 (Join-Path $PSScriptRoot 'launch.py')
if ($LASTEXITCODE -ne 0) {
    Write-Host '启动失败。请确认 Python 环境已安装 requirements.txt 中的依赖。'
    Read-Host '按 Enter 关闭'
}
