#!/usr/bin/env bash
set -euo pipefail
# Safe Code Ocean default: minimal end-to-end DEMO.
exec "$(cd "$(dirname "$0")" && pwd)/run_demo.sh"
