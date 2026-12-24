#!/usr/bin/env bash
# Run with only the frozen B2 artifacts and the recorder calibration.
set -euo pipefail
source "$(dirname -- "$(realpath -e -- "${BASH_SOURCE[0]}")")/../../curve_paths.sh"
args=()
if [[ $# == 1 && $1 == --example ]]; then
  args=(--example)
  shift
fi
rules=$(realpath -e "${2:-$ML_REPO/scripts/experiments/b2_drive/candidate_policy.json}")
if [[ $# == 0 ]]; then
  model="$ML_REPO/models/perception/b2-5c-30m-20261221"
  protocol="$ML_REPO/docs/experiments/b1-30m/control/protocol.json"
  gp="$ML_REPO/models/review/b2-gp22-30m-20261221/primary"
  ref=reference.json
else
  run=$(realpath -e "$1")
  model="$run/B1-C5"
  protocol="$run/protocol.json"
  gp="$run/gp22"
  ref=GP_cal.npz
fi
mounts=()
mount_input() {
  local path
  path=$(realpath -e -- "$1")
  if [[ "$3" == d ]]; then
    [[ -d "$path" && -x "$path" ]]
  else
    [[ -f "$path" && -r "$path" ]]
  fi
  mounts+=(--mount "type=bind,src=$path,dst=$2,readonly")
}
[[ -f "$ML_REPO/scripts/experiments/b2_drive/b2_worker.py" ]]
[[ -f "$model/checkpoint.pt" && -r "$model/checkpoint.pt" ]]
[[ -f "$model/complete.json" && -r "$model/complete.json" ]]
mount_input "$ML_REPO" /repo d
mount_input "$rules" /rules/candidate_policy.json f
mount_input "$protocol" /runout/protocol.json f
mount_input "$model" /runout/B1-C5 d
for file in joint_gp.npz calibration.json "$ref"; do
  mount_input "$gp/$file" "/gp/$file" f
done
src=/repo/scripts/experiments
paths="/repo/src:/repo/ros/src/data_collection/src:$src/b2_drive:$src/b2_review:$src/b1_30m:$src/quality_inputs_20261219:$src/disagreement_20261219:$src/iou_first_20261219:$src/gp22_20261219"
exec docker run --rm --pull=never --network none --gpus all --read-only --cap-drop ALL \
  --security-opt=no-new-privileges --user "$(id -u):$(id -g)" --tmpfs /tmp:rw,size=512m \
  -e B2_CUDA_GRAPH="${B2_CUDA_GRAPH:-1}" \
  -i -w /repo "${mounts[@]}" \
  -e HOME=/tmp -e OMP_NUM_THREADS=2 -e OPENBLAS_NUM_THREADS=2 -e PYTHONPATH="$paths" \
  "${B2_GPU_IMAGE:-ml-perception:rtx50-cu128}" python3 -Bu "$src/b2_drive/b2_worker.py" "${args[@]}"
