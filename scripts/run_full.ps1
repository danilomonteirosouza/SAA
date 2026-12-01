$ErrorActionPreference = "Stop"
# v0.4.0: the FULL is executed through the resumable orchestrator (seeds 1..30, all stages).
& (Join-Path $PSScriptRoot "run_revision.ps1") --profile full --seeds 30 @args
exit $LASTEXITCODE
