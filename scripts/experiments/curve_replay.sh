#!/usr/bin/env bash
# Keep both hash-locked runtime.sh files intact. Only this adapter resolves host paths.
set -euo pipefail
source "$(dirname -- "$(realpath -e -- "${BASH_SOURCE[0]}")")/../curve_paths.sh"
curve_load_env
export ML_WS ML_REPO ML_OUTPUT_ROOT ML_MORAI_WORKBENCH_CACHE ML_MORAI_ARCHIVE_ROOT
export PERCEPTION_CKPT_ROOT
exec python3 -B "$ML_REPO/scripts/experiments/curve_replay.py" "$@"
