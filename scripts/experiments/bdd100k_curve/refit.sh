#!/usr/bin/env bash
set -euo pipefail
cd "$(realpath -e "$(dirname "$0")/../../..")"
P=scripts/experiments/bdd100k_curve
C="${RUN:?experiment root}/00_control"
export PYTHONPATH="$PWD/src" OPENBLAS_NUM_THREADS=3 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2
PY=${PY:-python3}
exec 9>"$C/refit.lock"
flock -n 9 || exit 1
[[ -s "$C/transfer_sealed.done" ]]
if [[ ! -s "$C/transfer_gp.done" ]];then bash "$P/compute.sh" refit_features.py;fi
env -u DATA "$PY" "$P/refit.py" rank
[[ -s "$C/transfer_evaluated.done" ]]
"$PY" "$P/refit.py" evaluate
