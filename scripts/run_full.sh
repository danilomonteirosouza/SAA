#!/usr/bin/env bash
set -euo pipefail
# v0.4.0: the FULL is executed through the resumable orchestrator (seeds 1..30, all stages).
exec "$(cd "$(dirname "$0")" && pwd)/run_revision.sh" --profile full --seeds 30 "$@"
