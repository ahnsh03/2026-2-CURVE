#!/usr/bin/env bash
set -euo pipefail
: "${RUNS:?set RUNS}" "${WORK:?set WORK}"
entry=extract_features.py
if [[ "${1:-}" = "--benchmark" ]]; then entry=benchmark.py; shift; fi
if [[ "${1:-}" = "--fixed" ]]; then entry=fixed_extract.py; shift; fi
outputs="${OUTPUTS:-../outputs}"
mkdir -p "$WORK/features"
mounts=()
for bank in range40-cumulative-15k-20261209 b0-40m-rd-gp-30m-15k-20261209 \
            pooled30-replay20k-s15k-20261210 pooled30-extra-r4-tn10k-20261210; do
    name="${bank//-/_}"
    mounts+=(-v "$(realpath -e "$RUNS/$bank"):/runs/$bank:ro"
             -v "$(realpath -e "$outputs/$name/locked"):/outputs/$name/locked:ro")
done
manifest=transition_night_10k_20261210
mounts+=(-v "$(realpath -e "$outputs/$manifest"):/outputs/$manifest:ro")
docker run --rm --pull=never --network none --cap-drop ALL --security-opt=no-new-privileges \
    --gpus all --user "$(id -u):$(id -g)" -v "$PWD:/repo:ro" "${mounts[@]}" \
    -v "$(realpath -e "$WORK/features"):/work/features" \
    -e PYTHONPATH=/repo/src:/repo/ros/src/data_collection/src:/repo/scripts/experiments/disagreement_20261219 \
    -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 -e PYTHONDONTWRITEBYTECODE=1 \
    -e MPLCONFIGDIR=/tmp/mpl "${PERCEPTION_IMAGE_RTX50:-ml-perception:rtx50-cu128}" \
    python3 -u /repo/scripts/experiments/quality_inputs_20261219/"$entry" \
    --runs /runs --outputs /outputs --work /work "$@"
