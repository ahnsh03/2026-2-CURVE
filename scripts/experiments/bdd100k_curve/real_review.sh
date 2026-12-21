#!/usr/bin/env bash
# Continue from the frozen Medium study. Never retrain a detector or change a deployment profile.
set -euo pipefail
root=$(realpath -e -- "$(git rev-parse --show-toplevel)")
cd "$root"
p=scripts/experiments/bdd100k_curve
[[ -d "$root/src" && -f "$p/review_plan.py" ]]
RUN=$(realpath -e -- "${RUN:?Set RUN to the existing BDD100K run}")
DATA=$(realpath -e -- "${DATA:?Set DATA to the BDD data directory}")
export RUN DATA
[[ -f "$RUN/13_medium/verify.done" && -d "$DATA/archives" ]]
export PYTHONPATH="$root/src" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
PY=${PY:-python3}
exec 9>"$RUN/00_control/offline-review.lock"
flock -n 9 || { echo 'Another real_review.sh is active in this run.' >&2; exit 1; }
run_review_stage() {
  printf '%s  %s\n' "$(date -Is)" "$*"
  "$PY" "$p/$1.py" "${@:2}"
}
run_review_tests() {
  "$PY" -m unittest discover -s "$p" -p 'test_*.py'
}
verify_review() {
  run_review_stage review_verify
  run_review_stage review_integrity
  run_review_stage review_audit
  run_review_stage compact_check
  run_review_stage compact_single verify
  run_review_stage compact_recount
  run_review_stage compact_diagnostics
  run_review_stage compact_ledger
  run_review_stage compact_groups
}
case "${1:---run}" in
  --run)
    run_review_tests
    run_review_stage review_plan
    if [[ ! -f "$RUN/14_review/fresh12960_inputs.done" ]]; then
      bash "$p/review_gpu.sh"
    fi
    for stage in review_inputs review_queue review_truth review_score review_paired review_verify \
      review_blocks review_guard review_repeat_guard context_plan; do
      run_review_stage "$stage"
    done
    if [[ ! -f "$RUN/17_context/verified.done" ]]; then
      bash "$p/context_gpu.sh"
    fi
    for stage in context_eval context_repeat review_robust review_shift shift_summary \
      review_transfer transfer_summary review_alarm alarm_summary review_acquisition \
      review_spatial spatial_repeat review_weather source_protocol; do
      run_review_stage "$stage"
    done
    if [[ ! -f "$RUN/26_source/inputs.done" ]]; then
      bash "$p/review_gpu.sh" --source
    fi
    for stage in source_rank source_eval review_modalities review_integrity review_audit review_compact compact_check compact_plan; do
      run_review_stage "$stage"
    done
    if [[ ! -f "$RUN/29_single/rank.done" ]]; then
      bash "$p/review_gpu.sh" --single
    fi
    for mode in fits rank score verify; do
      run_review_stage compact_single "$mode"
    done
    run_review_stage compact_recount
    run_review_stage compact_diagnostics
    run_review_stage compact_ledger
    run_review_stage compact_groups
    run_review_stage review_visuals
    ;;
  --verify)
    run_review_tests
    verify_review
    ;;
  --replay)
    if [[ ! -f "$RUN/23_replay/gpu.done" ]]; then
      bash "$p/review_gpu.sh" --replay
    fi
    run_review_stage review_replay gpu
    run_review_stage review_replay refit
    ;;
  --blind)
    run_review_stage review_blind
    [[ -f "$RUN/30_blind/checked.done" ]]
    ;;
  --quality)
    run_review_stage compact_quality
    run_review_stage review_mask_support
    run_review_stage compact_span_plot
    ;;
  --raw)
    run_review_stage review_raw
    ;;
  --controls)
    run_review_stage compact_replay
    ;;
  --audit)
    run_review_stage review_manifest
    (cd "$RUN" && sha256sum --check --quiet 24_report/artifacts.sha256)
    ;;
  --figures)
    run_review_stage review_visuals
    ;;
  *)
    echo "Use --run, --verify, --replay, --blind, --quality, --raw, --controls, --audit or --figures." >&2
    exit 2
    ;;
esac
