#!/usr/bin/env bash
# One-command, resumable execution of the v0.4.0 revision protocol.
# Usage: scripts/run_revision.sh --profile full --seeds 30 | --profile demo | --help
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY="${PYTHON:-python}"
[ -x "$ROOT/.venv/bin/python" ] && PY="$ROOT/.venv/bin/python"
cd "$ROOT"
exec "$PY" scripts/run_revision.py "$@"
