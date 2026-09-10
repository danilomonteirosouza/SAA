#!/usr/bin/env bash
set -euo pipefail
python -m saa_xai run --config configs/full.yaml "$@"
