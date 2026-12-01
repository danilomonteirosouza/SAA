# One-command, resumable execution of the v0.4.0 revision protocol (Windows PowerShell 5.1+).
# Usage:  .\scripts\run_revision.ps1 --profile full --seeds 30
#         .\scripts\run_revision.ps1 --profile demo
#         .\scripts\run_revision.ps1 --help
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$py = Join-Path $root ".venv\Scripts\python.exe"
if (-not (Test-Path $py)) { $py = "python" }
Push-Location $root
try {
    & $py (Join-Path $root "scripts\run_revision.py") @args
    $code = $LASTEXITCODE
} finally {
    Pop-Location
}
exit $code
