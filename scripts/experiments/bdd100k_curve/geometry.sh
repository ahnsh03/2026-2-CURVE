#!/usr/bin/env bash
set -euo pipefail
cd "$(realpath -e "$(dirname "$0")/../../..")"
P=scripts/experiments/bdd100k_curve
C="${RUN:?experiment root}/00_control"
export PYTHONPATH="$PWD/src" OPENBLAS_NUM_THREADS=3 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2
PY=${PY:-python3}
stage=geometry
if [[ "${1:-}" == --grid ]]; then stage=grid; fi
exec 9>"$C/geometry.lock"
flock -n 9 || exit 1
"$PY" "$P/geometry_design.py" "$@"
if [[ ! -s "$C/${stage}_val.done" ]]; then bash "$P/compute.sh" geometry_extract.py "$@"; fi
env -u DATA "$PY" "$P/geometry_rank.py" "$@"
"$PY" "$P/geometry_eval.py" "$@"

"$PY" "$P/geometry_check.py" "$@"
