#!/usr/bin/env bash
set -euo pipefail
repo=$(git rev-parse --show-toplevel)
repo=$(realpath -e -- "$repo")
[[ -d "$repo" && -d "$repo/third_party/TwinLiteNetPlus/model" && -f "$repo/src/twinlite_morai/tasks.py" && -f "$repo/scripts/experiments/bdd100k_curve/review_extract.py" ]]
run=$(realpath -e -- "${RUN:?}")
[[ -f "$run/14_review/plan.done" && -d "$run/01_dataset" ]]
source "$repo/scripts/gpu_profiles.sh"
ml_resolve_gpu_profile rtx50
script=review_extract.py
dest=/runout/14_review/features
inputs=(13_medium/medium.pth 00_control/trained.done 00_control/experiment.json 01_dataset/gp.{csv,jpgs})
if [[ "${1:-extract}" != --source ]]; then
  inputs+=(02_baseline/BDD-B0-s15000.pt 01_dataset/val.{csv,jpgs} 14_review/fresh12960.{csv,jpgs})
fi
case "${1:-extract}" in
  --single)
    [[ -f "$run/29_single/plan.done" && -f "$repo/scripts/experiments/bdd100k_curve/compact_single_gpu.py" ]]
    script=compact_single_gpu.py
    target=29_single/features
    inputs=(13_medium/medium.pth 02_baseline/BDD-B0-s15000.pt 00_control/trained.done 00_control/experiment.json 01_dataset/val.{csv,jpgs})
    dest=/runout/29_single/features ;;
  --source)
    [[ -f "$run/26_source/plan.done" && -f "$repo/scripts/experiments/bdd100k_curve/source_gpu.py" ]]
    script=source_gpu.py
    target=26_source/features
    dest=/runout/26_source/features ;;
  extract) target=14_review/features ;;
  --replay)
    [[ -f "$run/14_review/verify.done" ]]
    target=23_replay/gpu ;;
  *) echo 'Usage: review_gpu.sh [--replay|--source|--single]' >&2; exit 2 ;;
esac
mkdir -p "$run/$target"
out=$(realpath -e -- "$run/$target")
[[ "$out" = "$run/$target" ]]
[[ -d "$out" ]]
mounts=(--mount "type=bind,src=$out,dst=$dest")
for input in "${inputs[@]}"; do
 file=$(realpath -e -- "$run/$input")
 [[ -f "$file" ]]
 mounts+=(--mount "type=bind,src=$file,dst=/runout/$input,readonly")
done
exec docker run --rm -i --name curve-bdd-review-study --gpus all --network none --ipc=private --shm-size=1g --pull=never \
 --mount "type=bind,src=$repo,dst=/repo,readonly" "${mounts[@]}" \
 -e RUN=/runout -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONPATH=/repo/src -e OPENBLAS_NUM_THREADS=1 \
 -e OMP_NUM_THREADS=1 -e PYTHONUNBUFFERED=1 -w /repo/scripts/experiments/bdd100k_curve \
 "$ML_RESOLVED_IMAGE" python "$script"
