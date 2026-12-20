#!/usr/bin/env bash
# Run at repository root, with only the frozen B2 artifacts and the recorder calibration.
set -euo pipefail
args=()
if [[ $# == 1 && $1 == --example ]]; then
  args=(--example)
  shift
fi
rules=$(realpath -e "${2:-scripts/experiments/b2_drive/candidate_policy.json}")
if [[ $# == 0 ]]; then
  model="$PWD/models/perception/b2-5c-30m-20261221"
  protocol="$PWD/docs/experiments/b1-30m/control/protocol.json"
  gp="$PWD/models/review/b2-gp22-30m-20261221/primary"
  ref=reference.json
else
  run=$(realpath -e "$1")
  model="$run/B1-C5"
  protocol="$run/protocol.json"
  gp="$run/gp22"
  ref=GP_cal.npz
fi
for artifact in "$rules" "$protocol" "$model"/{complete.json,checkpoint.pt} "$gp"/{joint_gp.npz,calibration.json,"$ref"}; do
  [[ -f "$artifact" && -r "$artifact" ]] || { echo "Missing B2 artifact: $artifact" >&2; exit 1; }
done
src=/repo/scripts/experiments
paths="/repo/src:/repo/ros/src/data_collection/src:$src/b2_drive:$src/b2_review:$src/b1_30m:$src/quality_inputs_20261219:$src/disagreement_20261219:$src/iou_first_20261219:$src/gp22_20261219"
exec docker run --rm --pull=never --network none --gpus all --read-only --cap-drop ALL \
  --security-opt=no-new-privileges --user "$(id -u):$(id -g)" --tmpfs /tmp:rw,size=512m \
  -i -w /repo -v "$PWD:/repo:ro" -v "$rules:/rules/candidate_policy.json:ro" \
  -v "$protocol:/runout/protocol.json:ro" -v "$model:/runout/B1-C5:ro" \
  -v "$gp/joint_gp.npz:/gp/joint_gp.npz:ro" -v "$gp/$ref:/gp/$ref:ro" \
  -v "$gp/calibration.json:/gp/calibration.json:ro" \
  -e HOME=/tmp -e OMP_NUM_THREADS=2 -e OPENBLAS_NUM_THREADS=2 -e PYTHONPATH="$paths" \
  "${B2_GPU_IMAGE:-ml-perception:rtx50-cu128}" python3 -Bu "$src/b2_drive/b2_worker.py" "${args[@]}"
