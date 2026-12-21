#!/usr/bin/env bash
set -euo pipefail
repo=$(git rev-parse --show-toplevel)
repo=$(realpath -e -- "$repo")
[[ -d "$repo" && -d "$repo/third_party/TwinLiteNetPlus/model" && -f "$repo/src/twinlite_morai/tasks.py" ]]
run=$(realpath -e -- "${RUN:?}")
study=11_role
program=role_features.py
splits=(gp val)
extra=role10k
if [[ "${1:-}" == --stage ]]; then
 study=12_stage
 program=stage_features.py
 splits=(gp)
 extra=stage10k
fi
[[ -f "$run/$study/plan.done" && -d "$run/01_dataset" ]]
source "$repo/scripts/gpu_profiles.sh"
ml_resolve_gpu_profile rtx50
mkdir -p "$run/$study/features"
out=$(realpath -e -- "$run/$study/features")
[[ -d "$out" ]]
mounts=(--mount "type=bind,src=$out,dst=/runout/$study/features")
input_file(){
 local file
 file=$(realpath -e -- "$run/$1")
 [[ -f "$file" ]]
 mounts+=(--mount "type=bind,src=$file,dst=/runout/$2,readonly")
}
input_file 02_baseline/BDD-B0-s15000.pt 02_baseline/BDD-B0-s15000.pt
if [[ "$study" == 12_stage ]]; then
 for step in 5000 10000; do
  input_file "02_baseline/BDD-B0-s$step.pt" "02_baseline/BDD-B0-s$step.pt"
 done
fi
input_file 00_control/trained.done 00_control/trained.done
input_file 00_control/experiment.json 00_control/experiment.json
for ext in csv jpgs; do
 for split in "${splits[@]}"; do
  input_file "01_dataset/$split.$ext" "01_dataset/$split.$ext"
 done
 input_file "$study/$extra.$ext" "01_dataset/$extra.$ext"
done
exec docker run --rm -i --name curve-bdd-role-gpu --gpus all --network none --ipc=private --shm-size=1g --pull=never \
 --mount "type=bind,src=$repo,dst=/repo,readonly" "${mounts[@]}" \
 -e RUN=/runout -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONPATH=/repo/src -e OPENBLAS_NUM_THREADS=1 \
 -e OMP_NUM_THREADS=1 -e PYTHONUNBUFFERED=1 -w /repo/scripts/experiments/bdd100k_curve \
 "$ML_RESOLVED_IMAGE" python "$program"
