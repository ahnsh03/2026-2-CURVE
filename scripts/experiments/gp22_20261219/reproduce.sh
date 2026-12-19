#!/usr/bin/env bash
# From the ML repository root, use a fresh output directory for each reproduction.
set -euo pipefail
: "${OUT:?Specify a new OUT directory}"
RUNS=${RUNS:-${ML_OUTPUT_ROOT:?set RUNS to the experiment volume}}
OUTPUTS=${OUTPUTS:-../outputs}
WORK=${WORK:-$OUTPUTS/quality_inputs_20261219}
PYTHON=${PYTHON:-python3}
Z=scripts/experiments/gp22_20261219
X=scripts/experiments/iou_first_20261219
E=scripts/experiments/quality_inputs_20261219
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$Z:$X:src:$E:scripts/experiments/disagreement_20261219"
mkdir "$OUT"
mkdir "$OUT/report"
export MPLCONFIGDIR="$OUT/plot-cache"
"$PYTHON" -m pytest -q -p no:cacheprovider "$Z/test_gp22.py" "$X/test_iou_first.py" "$E/test_inputs.py" scripts/experiments/disagreement_20261219/test_experiment.py
if [[ -n "${CACHED_GPU:-}" ]]; then
    ln -sT "$(realpath -e "$CACHED_GPU")" "$OUT/gpu"
else
    OUT="$OUT" RUNS="$RUNS" bash "$Z/gpu.sh"
fi
args=(--runs "$RUNS" --outputs "$OUTPUTS" --work "$WORK" --out "$OUT" --report "$OUT/report" --workers "${WORKERS:-8}")
for stage in pool22 enrich policy22 lock22 score22 verify22 tails22; do
    if [[ "$stage" == lock22 || "$stage" == verify22 ]]; then export OPENBLAS_NUM_THREADS=3; else export OPENBLAS_NUM_THREADS=1; fi
    echo "$(date -Is) $stage"
    "$PYTHON" -u "$Z/$stage.py" "${args[@]}"
done

"$PYTHON" "$Z/plot22.py" "$OUT/report"
