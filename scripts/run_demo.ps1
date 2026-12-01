$ErrorActionPreference = "Stop"
# v0.4.0 DEMO: minimal end-to-end check of every stage (CPU).
& (Join-Path $PSScriptRoot "run_revision.ps1") --profile demo @args
exit $LASTEXITCODE
