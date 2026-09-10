#!/usr/bin/env bash
set -euo pipefail
cd "$(cd "$(dirname "$0")/.." && pwd)"
python -m saa_xai run --config configs/code_ocean_demo.yaml
