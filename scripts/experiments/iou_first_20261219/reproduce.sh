#!/usr/bin/env bash
# Run from the ML repository root. Read the existing image cache, write only under a fresh OUT.
set -euo pipefail
: "${OUT:?set OUT to a fresh experiment directory}"
dir=scripts/experiments/iou_first_20261219
features=scripts/experiments/quality_inputs_20261219
previous=scripts/experiments/disagreement_20261219
export PYTHONPATH="src:$dir:$features:$previous"
export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
py="${PYTHON:-python3}"
outputs="${OUTPUTS:-../outputs}"
work="${WORK:-$outputs/quality_inputs_20261219}"
runs="${RUNS:-${ML_OUTPUT_ROOT:?set RUNS to the experiment volume}}"
workers="${WORKERS:-8}"
test -s "$work/plan.json"
test -s "$work/features/fixed/GP3.npz"
mkdir "$OUT"
mkdir "$OUT/report"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$OUT/plot-cache}"
args=(--runs "$runs" --outputs "$outputs" --work "$work" --out "$OUT" --report "$OUT/report" --workers "$workers")
"$py" -m pytest -q -p no:cacheprovider "$dir/test_iou_first.py" "$features/test_inputs.py" "$previous/test_experiment.py"
for stage in iou_cv tune_gp review_policy ablate; do
    "$py" -u "$dir/$stage.py" "${args[@]}"
done
export OPENBLAS_NUM_THREADS=3 OMP_NUM_THREADS=3
for stage in lock_lists reload_check; do
    "$py" -u "$dir/$stage.py" "${args[@]}"
done
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for stage in evaluate_locked paired_sessions error_profile target_distribution; do
    "$py" -u "$dir/$stage.py" "${args[@]}"
done
"$py" "$dir/figures.py" "$OUT/report"
"$py" "$dir/validate.py" "$OUT/report"
