#!/usr/bin/env bash
set -euo pipefail
: "${OUT:?OUT}" "${RUNS:?RUNS}"
mkdir -p "$OUT/gpu"
root="$RUNS/b0-40m-rd-gp-30m-15k-20261209"
mounts=()
for parent in B0 GP1 GP2 GP3; do
    if [[ "$parent" == GP3 ]]; then root="$RUNS/pooled30-replay20k-s15k-20261210"; fi
    mounts+=(-v "$root/models/$parent/checkpoint.pt:/checkpoints/$parent/checkpoint.pt:ro")
done
docker run --rm --pull=never --network none --cap-drop ALL --security-opt=no-new-privileges \
    --gpus all --user "$(id -u):$(id -g)" -v "$PWD:/repo:ro" "${mounts[@]}" \
    -v "$RUNS/range40-cumulative-15k-20261209/cache/GP_fit:/fit:ro" \
    -v "$(realpath -e "$OUT/gpu"):/extra" \
    -e PYTHONPATH=/repo/src:/repo/ros/src/data_collection/src:/repo/scripts/experiments/disagreement_20261219:/repo/scripts/experiments/quality_inputs_20261219 \
    -e MPLCONFIGDIR=/tmp/mpl -e PYTHONDONTWRITEBYTECODE=1 -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=2 \
    ml-perception:rtx50-cu128 python3 -u /repo/scripts/experiments/gp22_20261219/extra_features.py
