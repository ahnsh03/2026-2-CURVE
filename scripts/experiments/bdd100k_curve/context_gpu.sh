#!/usr/bin/env bash
set -euo pipefail
repo=$(git rev-parse --show-toplevel)
repo=$(realpath -e -- "$repo")
[[ -d "$repo" && -d "$repo/third_party/TwinLiteNetPlus/model" && -f "$repo/src/twinlite_morai/tasks.py" && -f "$repo/scripts/experiments/bdd100k_curve/context_extract.py" ]]
run=$(realpath -e -- "${RUN:?}")
[[ -f "$run/17_context/plan.done" && -d "$run/01_dataset" ]]
source "$repo/scripts/gpu_profiles.sh"
ml_resolve_gpu_profile rtx50
mkdir -p "$run/17_context/features"
out=$(realpath -e -- "$run/17_context/features")
[[ -d "$out" ]]
mounts=(--mount "type=bind,src=$out,dst=/runout/17_context/features")
for input in 13_medium/medium.pth 02_baseline/BDD-B0-s15000.pt 00_control/trained.done 00_control/experiment.json 01_dataset/{gp,val}.{csv,jpgs} 14_review/fresh12960.{csv,jpgs}; do
 file=$(realpath -e -- "$run/$input")
 [[ -f "$file" ]]
 mounts+=(--mount "type=bind,src=$file,dst=/runout/$input,readonly")
done
exec docker run --rm -i --name curve-bdd-frozen-context --gpus all --network none --ipc=private --shm-size=1g --pull=never \
 --mount "type=bind,src=$repo,dst=/repo,readonly" "${mounts[@]}" \
 -e RUN=/runout -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONPATH=/repo/src -e OPENBLAS_NUM_THREADS=1 \
 -e OMP_NUM_THREADS=1 -e PYTHONUNBUFFERED=1 -w /repo/scripts/experiments/bdd100k_curve \
 "$ML_RESOLVED_IMAGE" python context_extract.py
