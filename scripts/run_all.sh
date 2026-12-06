#!/usr/bin/env bash
# Full pipeline end to end, then regenerate results/RESULTS.md and the README
# results section from the metric files.
set -euo pipefail
cd "$(dirname "$0")/.."
python -m src.data.download_mvtec --validate-only
python -m src.data.eda --root data/mvtec_ad --out results
bash scripts/run_baseline.sh "$@"
bash scripts/run_clustering.sh
bash scripts/run_transfer_experiment.sh
python -m src.report --update-readme
python -m src.dashboard_data
