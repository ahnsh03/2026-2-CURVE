#!/usr/bin/env bash
# Run after geometry.sh --grid. Each cohort is independently locked and replayable.
set -euo pipefail
cd "$(realpath -e -- "$(dirname "$0")/../../..")"
export RUN="$(realpath -e -- "${RUN:?existing BDD run directory}")"
[[ -d "$RUN/10_grid" && -f "$RUN/00_control/grid_rank.done" ]]
P=scripts/experiments/bdd100k_curve
export PYTHONPATH="$PWD/src" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=3 OMP_NUM_THREADS=2
PY=${PY:-python3}
exec 7>"$RUN/00_control/role.lock"
flock -n 7 || exit 1
stage=role
dir="$RUN/11_role"
flag=()
if [[ "${1:-}" == "--stage" ]]; then
  stage=stage
  dir="$RUN/12_stage"
  flag=(--stage)
  shift
fi
if [[ "${1:-}" == "--verify" ]]; then
  [[ -f "$dir/evaluated.done" && -f "$dir/rank.done" ]]
else
  [[ $# -eq 0 && -d "${DATA:?BDD100K}/archives" ]]
  "$PY" "$P/${stage}_plan.py"
  if [[ ! -f "$dir/rank.done" ]]; then
    bash "$P/role_gpu.sh" "${flag[@]}"
    if [[ "$stage" == role ]]; then
      env -u DATA "$PY" "$P/role_fit.py"
    fi
    env -u DATA "$PY" "$P/${stage}_rank.py"
  fi
  if [[ "$stage" == role ]]; then
    "$PY" "$P/role_truth.py"
    "$PY" "$P/role_eval.py"
    "$PY" "$P/role_intervals.py"
  else
    "$PY" "$P/stage_eval.py"
  fi
fi
env -u DATA "$PY" "$P/${stage}_rank.py" --replay | tee "$dir/replay.log.tmp"
mv "$dir/replay.log.tmp" "$dir/replay.log"
env -u DATA "$PY" "$P/role_audit.py" "${flag[@]}"
