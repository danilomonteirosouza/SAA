#!/usr/bin/env bash
set -euo pipefail
# v0.4.0 DEMO: minimal end-to-end check of every stage (CPU).
exec "$(cd "$(dirname "$0")" && pwd)/run_revision.sh" --profile demo "$@"
