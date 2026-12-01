#!/usr/bin/env bash
# Cross-category transfer: clustering pipeline selected/fitted on screw, metal_nut,
# carpet, tile; applied frozen to the held-out bottle category.
set -euo pipefail
cd "$(dirname "$0")/.."
python -m src.transfer.cross_category_transfer --method patchcore "$@"
