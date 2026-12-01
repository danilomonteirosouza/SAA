#!/usr/bin/env bash
set -euo pipefail
# Minimal end-to-end DEMO of the v0.4.0 revision protocol (CPU; a few minutes).
# Exercises every stage of the FULL at toy scale: main run (shards + merge), gate-cal
# scaling, Monte Carlo study, post-execution analyses and paper artifacts.
# Extra arguments are forwarded, e.g.  ./run_demo.sh --seeds 2
cd "$(cd "$(dirname "$0")/.." && pwd)"
python scripts/run_revision.py --profile demo --output-dir /results/saa_demo_v040 "$@"
