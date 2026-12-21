#!/usr/bin/env bash
set -eu -o pipefail
repo=$(realpath -e "$(dirname "$0")/../../..")
run=$(realpath -e "${RUN:?experiment directory}")
[[ -f "$repo/src/twinlite_morai/tasks.py" && -d "$repo/third_party/TwinLiteNetPlus/model" && -d "$run/00_control" ]]
source "$repo/scripts/gpu_profiles.sh"
ml_resolve_gpu_profile rtx50
mounts=(--mount "type=bind,src=$run,dst=/runout")
if [[ "${1:-}" == predict.py || "${1:-}" == refit_features.py || "${1:-}" == check_live.py || "${1:-}" == geometry_extract.py ]]; then
  mounts=()
  for name in 00_control 03_features; do
    dir=$(realpath -e "$run/$name")
    [[ -d "$dir" ]]
    mounts+=(--mount "type=bind,src=$dir,dst=/runout/$name")
  done
  if [[ "$1" == geometry_extract.py ]]; then
    if [[ "${2:-}" == --grid ]]; then sources=(gp val gridtest); else sources=(gp val holdout); fi
    dir=$(realpath -e "$run/02_baseline")
    [[ -d "$dir" ]]
    mounts+=(--mount "type=bind,src=$dir,dst=/runout/02_baseline,readonly")
  elif [[ "$1" == check_live.py ]]; then
    sources=(qa)
  elif [[ "$1" == refit_features.py ]]; then
    sources=(gp qa)
  elif [[ "${2:-}" == --transfer ]]; then
    sources=(val)
  else
    sources=(qa dev gp val)
    [[ -d "$run/02_baseline" ]]
    mounts+=(--mount "type=bind,src=$run/02_baseline,dst=/runout/02_baseline,readonly")
  fi
  for split in "${sources[@]}"; do
    for ext in csv jpgs; do
      file=$(realpath -e "$run/01_dataset/$split.$ext")
      [[ -f "$file" ]]
      mounts+=(--mount "type=bind,src=$file,dst=/runout/01_dataset/$split.$ext,readonly")
    done
  done
fi
exec docker run --rm -i --name curve-bdd100k-gpu --gpus all --network none --ipc=private --shm-size=1g --pull=never \
 --mount "type=bind,src=$repo,dst=/repo,readonly" "${mounts[@]}" \
 -e RUN=/runout -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONPATH=/repo/src -e OPENBLAS_NUM_THREADS=1 \
 -e OMP_NUM_THREADS=1 -e PYTHONUNBUFFERED=1 -w /repo/scripts/experiments/bdd100k_curve \
 "$ML_RESOLVED_IMAGE" python "$@"
