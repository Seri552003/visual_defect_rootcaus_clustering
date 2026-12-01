#!/usr/bin/env bash
# Layer 2: root-cause clustering + validation against ground-truth defect subtypes.
# Uses cached detection outputs from scripts/run_baseline.sh.
set -euo pipefail
cd "$(dirname "$0")/.."
python -m src.clustering.run_clustering --method patchcore "$@"
