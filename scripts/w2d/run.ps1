$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$python = Join-Path $projectRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $python)) {
    throw 'Create this project environment with python -m venv .venv, then install requirements-windows.txt.'
}
Push-Location -LiteralPath $projectRoot
try {
    & $python (Join-Path $PSScriptRoot 'run_w2d_correlation.py')
    if ($LASTEXITCODE -ne 0) { throw "Analysis failed: exit code $LASTEXITCODE" }
} finally {
    Pop-Location
}
