#!/usr/bin/env bash
set -euo pipefail
cd "$(realpath -e "$(dirname "$0")/../../..")"
P=scripts/experiments/bdd100k_curve
export PYTHONPATH="$PWD/src" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=3 OMP_NUM_THREADS=2
export PYTHONUNBUFFERED=1 MPLBACKEND=Agg
C="${RUN:?run directory}/00_control"
PY=${PY:-python3}
exec 9>"$C/report.lock"
flock -n 9 || { echo "Reporting in progress"; exit 1; }
if [[ ${1:-} == --wait ]]; then
  until [[ -s "$C/transfer_evaluated.done" ]]; do
    if ! tmux has-session -t =bdd_main 2>/dev/null && [[ -s "$C/bdd_evaluated.done" ]]; then break;fi
    if [[ "$(TZ=Asia/Seoul date +%H%M)" > 0925 ]]; then break; fi
    sleep 15
  done
fi
[[ -f "$C/bdd_evaluated.done" ]]
for step in verify_results diagnostics support plots cases; do
  echo "$(date -Is) start $step"
  "$PY" "$P/$step.py"
  echo "$(date -Is) completed $step"
done
if [[ -s "$C/refit_evaluated.done" ]]; then "$PY" "$P/supplement.py"; fi
