#!/usr/bin/env bash
set -euo pipefail
# Publication FULL (v0.4.0): seeds 1..30, all stages, resumable. Outputs under /results.
cd "$(cd "$(dirname "$0")/.." && pwd)"
python -m saa_xai publication-preflight --config configs/code_ocean.yaml
python -m saa_xai protocol-cost --config configs/code_ocean.yaml
python scripts/run_revision.py --profile full --seeds 30 --output-dir /results "$@"
