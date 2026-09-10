#!/usr/bin/env bash
set -euo pipefail
cd "$(cd "$(dirname "$0")/.." && pwd)"
python -m saa_xai publication-preflight --config configs/code_ocean.yaml
python -m saa_xai protocol-cost --config configs/code_ocean.yaml
python -m saa_xai run --config configs/code_ocean.yaml
