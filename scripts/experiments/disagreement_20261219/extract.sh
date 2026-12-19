#!/usr/bin/env bash
# From the ML repository. Mount only the two frozen runs, locked manifests, code and new output.
set -euo pipefail
: "${RUNS:?set RUNS to the experiment runs directory}"
: "${WORK:?set WORK to a new offline experiment directory}"
outputs="${OUTPUTS:-../outputs}"
mkdir -p "$WORK/maps"
mounts=()
for bank in range40-cumulative-15k-20261209 b0-40m-rd-gp-30m-15k-20261209; do
    name="${bank//-/_}"
    mounts+=(-v "$(realpath -e "$RUNS/$bank"):/runs/$bank:ro"
             -v "$(realpath -e "$outputs/$name/locked"):/outputs/$name/locked:ro")
done
docker run --rm --pull=never --network none --cap-drop ALL --security-opt=no-new-privileges \
    --gpus all --user "$(id -u):$(id -g)" -v "$PWD:/repo:ro" "${mounts[@]}" \
    -v "$(realpath -e "$WORK/maps"):/maps" -e PYTHONPATH=/repo/src:/repo/ros/src/data_collection/src \
    -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e PYTHONDONTWRITEBYTECODE=1 \
    -e MPLCONFIGDIR=/tmp/mpl "${PERCEPTION_IMAGE_RTX50:-ml-perception:rtx50-cu128}" \
    python3 -u /repo/scripts/experiments/disagreement_20261219/extract.py \
    --runs /runs --outputs /outputs --maps /maps
