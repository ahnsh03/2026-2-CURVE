#!/usr/bin/env bash
# Local scratch experiment. The older 4-epoch pilot stays independent.
set -euo pipefail
repo="$(cd "$(dirname "$0")/../../.." && pwd -P)"
name=we-meet-5class-scratch-v1
plan="${PLAN_DIR:-$repo/../outputs/$name}"
if [[ -f "$repo/config/local.env" ]]; then
  source "$repo/config/local.env"
fi
py=scripts/experiments/road_sign_5
mode="${1:-check}"
if [[ "$mode" != unit ]]; then
  out="${RUN_DIR:-${ML_OUTPUT_ROOT:?set RUN_DIR}/$name}"
  cache="${CACHE_DIR:-}"
  if [[ -z "$cache" ]]; then
    : "${ML_MORAI_WORKBENCH_ROOT:?set CACHE_DIR}"
    cache="$(dirname "$(dirname "$ML_MORAI_WORKBENCH_ROOT")")/$name"
  fi
fi
case "$mode" in
  prepare)
    proposal="${SPLIT_DIR:-$repo/../outputs/we_meet_scratch_proposal_20261219}"
    index="${DATASET_INDEX:-$repo/../outputs/lane_gt_40m_20261209/dataset.sqlite}"
    python3 -Bu "$repo/$py/scratch_cache.py" "$proposal" "$index" "$plan" "$cache" \
      --python "${WINDOWS_PYTHON:?set WINDOWS_PYTHON to Windows Python 3.14}" \
      --archive "${ARCHIVE_ROOT:?set ARCHIVE_ROOT to the Windows dataset path}"
    exec python3 -B "$repo/$py/scratch_plan.py" "$plan" \
      "$repo/$py/allocation.csv"
    ;;
  unit|check|smoke|train|resume|test|report|full|continue) ;;
  *) echo 'use prepare, unit, check, smoke, train, resume, test, report, full or continue' >&2; exit 2 ;;
esac
image="$(docker image inspect "${PERCEPTION_IMAGE_RTX50:-ml-perception:rtx50-cu128}" --format '{{.Id}}')"
code="${SNAPSHOT:-$repo}"
args=(--pull=never --network none --read-only --cap-drop ALL --security-opt no-new-privileges
      --shm-size=2g --tmpfs /tmp:rw,size=512m -e HOME=/tmp -e MPLCONFIGDIR=/tmp/mpl
      -e IMAGE_ID="$image" -e PYTHONDONTWRITEBYTECODE=1 -e OMP_NUM_THREADS=2
      -w "/code/$py")
for part in src ros/src/data_collection/src third_party/TwinLiteNetPlus \
    .git/modules/third_party/TwinLiteNetPlus/HEAD config/perception_target_policy_v3_actor_negative.json "$py"; do
  test -e "$code/$part"
  args+=(-v "$code/$part:/code/$part:ro")
done
if [[ "$mode" == unit ]]; then
  exec docker run --rm "${args[@]}" -v "$repo/tests:/tests:ro" \
    -e PYTHONPATH=/tests:/code/src:/code/ros/src/data_collection/src \
    --entrypoint python "$image" -B -m unittest -v test_pilot test_scratch \
      test_perception_adaptation test_adaptation_objective
fi
test -d "$cache" && test -f "$plan/cache.json" && test -f "$plan/schedule.json" || exit 1
mkdir -p "$out"
args+=(--gpus all -v "$cache:/cache:ro" -v "$plan:/plan:ro" -v "$out:/outputs:rw")
case "$mode" in
  full|continue|test)
    base=models/perception/m-v6-r4-20261202
    args+=(-v "$repo/$base:/code/$base:ro") ;;
esac
case "$mode" in
  full|continue|train|resume)
    args+=(-d --name "$name-$(date -u +%Y%m%d%H%M%S)") ;;
  *) args+=(--rm) ;;
esac
case "$mode" in
  full) set -- train test ;;
  continue) set -- resume test ;;
  *) set -- "$mode" ;;
esac
exec docker run "${args[@]}" --entrypoint /bin/bash "$image" -ec \
  'for stage in "$@"; do python -Bu scratch.py "$stage"; done' scratch "$@"
