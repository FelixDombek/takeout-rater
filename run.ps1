# takeout-rater launcher for Windows (PowerShell)
# Usage: .\run.ps1  (or .\run from PowerShell in the repository root)

$ErrorActionPreference = 'Stop'

Write-Host '[launcher] Locating Python ...'
$python = Get-Command python -ErrorAction SilentlyContinue
if (-not $python) {
    Write-Error 'Error: Python not found. Install Python 3.12+ from https://www.python.org/downloads/'
    exit 1
}

Write-Host '[launcher] Starting Python launcher ...'
& $python.Source -u (Join-Path $PSScriptRoot 'scripts\launcher.py') @args
exit $LASTEXITCODE
