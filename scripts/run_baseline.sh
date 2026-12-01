#!/usr/bin/env bash
# Layer 1 + Layer 3: PatchCore detection on all 5 categories, metrics, PR curves,
# operating points. Pass extra flags through, e.g. --device cpu or --force.
set -euo pipefail
cd "$(dirname "$0")/.."
python -m src.evaluation.run_baseline --method patchcore "$@"
# Secondary comparison (Week 2 method selection). Skip with SKIP_PADIM=1.
if [ "${SKIP_PADIM:-0}" != "1" ]; then
  python -m src.evaluation.run_baseline --method padim "$@"
fi
