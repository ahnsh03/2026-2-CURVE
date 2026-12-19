#!/usr/bin/env bash
# Run from the ML repository root. Point WORK and REPORT to fresh private output directories.
set -euo pipefail
: "${RUNS:?set RUNS}" "${WORK:?set WORK}" "${REPORT:?set REPORT}"
export OUTPUTS="${OUTPUTS:-../outputs}"
export PYTHONDONTWRITEBYTECODE=1
experiment=scripts/experiments/quality_inputs_20261219
previous=scripts/experiments/disagreement_20261219
export PYTHONPATH="src:$experiment:$previous"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/curve-mpl-1219}"
python_bin="${PYTHON:-python3}"
args=(--runs "$RUNS" --outputs "$OUTPUTS" --work "$WORK")
workers="${WORKERS:-5}"
if [[ -e "$WORK/plan.json" || -e "$REPORT/plan.json" ]]; then
    echo "Choose a new WORK and REPORT to preserve previous results" >&2
    exit 1
fi
mkdir -p "$WORK" "$REPORT/results"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
"$python_bin" -m pytest -q -p no:cacheprovider "$experiment/test_inputs.py" "$previous/test_experiment.py"
if [[ -n "${CACHED_FEATURES:-}" ]]; then
    # The CPU-only replay consumes the previous measurement files, including the timing log.
    test -f "$CACHED_FEATURES/benchmark.csv"
    test -f "$CACHED_FEATURES/fixed/GP3.npz"
    ln -sT "$(realpath -e "$CACHED_FEATURES")" "$WORK/features"
else
    bash "$experiment/extract.sh" --stage dev
fi
for model in B0 GP1 GP2; do
    "$python_bin" "$experiment/dataset.py" "${args[@]}" "$model"
done
"$python_bin" "$experiment/geometry.py" "${args[@]}" --stage dev
"$python_bin" "$experiment/search.py" "${args[@]}" --workers "$workers"
for stage in extend compact roads; do
    "$python_bin" "$experiment/refine.py" "${args[@]}" "$stage" --workers "$workers"
done
"$python_bin" "$experiment/freeze.py" "${args[@]}"
cp "$WORK/plan.json" "$REPORT/plan.json"
cp "$WORK"/{ranking,dev-compact,dev-roads}.csv "$REPORT/results/"
export OPENBLAS_NUM_THREADS=3 OMP_NUM_THREADS=3
"$python_bin" "$experiment/diagnostics.py" "${args[@]}" --report "$REPORT/results"
if [[ -z "${CACHED_FEATURES:-}" ]]; then
    for stage in main extra; do
        bash "$experiment/extract.sh" --stage "$stage"
    done
fi
"$python_bin" "$experiment/geometry.py" "${args[@]}" --stage eval
"$python_bin" "$experiment/blind.py" "${args[@]}"
"$python_bin" "$experiment/assess.py" "${args[@]}" --report "$REPORT/results"
"$python_bin" "$experiment/sensitivity.py" "${args[@]}" --report "$REPORT/results"
"$python_bin" "$experiment/budget_check.py" "${args[@]}" --report "$REPORT/results"
"$python_bin" "$experiment/export20.py" "${args[@]}" --report "$REPORT/results"
if [[ -z "${CACHED_FEATURES:-}" ]]; then bash "$experiment/extract.sh" --benchmark; fi
cp "$WORK/features/benchmark.csv" "$REPORT/results/"
# Separate 2,160-image transfer check, using the historical RGB-only environment thresholds.
if [[ -z "${CACHED_FEATURES:-}" ]]; then bash "$experiment/extract.sh" --fixed; fi
for phase in lock evaluate; do
    "$python_bin" "$experiment/fixed_check.py" "${args[@]}" --report "$REPORT/results" "$phase"
done
"$python_bin" "$experiment/export20.py" "${args[@]}" --report "$REPORT/results" --variant drop_P
"$python_bin" "$experiment/export20.py" "${args[@]}" --report "$REPORT/results" --variant with_NF
"$python_bin" "$experiment/fixed_paired.py" "${args[@]}" --report "$REPORT/results"
"$python_bin" "$experiment/plots.py" "$REPORT/results"
