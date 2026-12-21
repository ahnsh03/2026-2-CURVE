#!/usr/bin/env bash
# Resumable experiment supervisor. DATA is not mounted in the GPU runner.
set -Eeuo pipefail
cd "$(realpath -e "$(dirname "$0")/../../..")"
P=scripts/experiments/bdd100k_curve
export PYTHONPATH="$PWD/src" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=3 OMP_NUM_THREADS=2
export PYTHONUNBUFFERED=1
PY=${PY:-python3}
: "${RUN:?run folder}" "${DATA:?data folder}"
C="$RUN/00_control"
mkdir -p "$RUN"/{00_control,01_dataset,02_baseline,03_features,04_gp,05_selection,06_analysis,07_figures,08_report} "$DATA"/{archives,manifests}
exec 9>"$C/supervisor.lock"
flock -n 9 || { echo "Another supervisor holds this experiment"; exit 1; }
log() { echo "$(date -Is) $*" | tee -a "$C/recovery.log"; }
stage(){
 local label="$1"
 shift
 if [[ -f "$C/$label.done" ]]; then log "Reuse $label"; return; fi
 local attempt code t
 for attempt in 1 2 3; do
   log "Start $label attempt $attempt"
   if "$@" >>"$C/$label.log" 2>&1; then
      [[ -e "$C/$label.done" ]] || { log "Missing marker $label"; return 1; }
      log "Complete $label"; return
   else code=$?; fi
   log "Failed $label code $code"
   tail -15 "$C/$label.log"
   sleep "$((10*attempt))"
 done
 log "Needs diagnosis $label"
 return 1
}
"$PY" "$P/protocol.py"
"$PY" "$P/test_protocol.py" >> "$C/tests.log" 2>&1
if [[ ! -e "$C/prepare.done" ]]; then
 while tmux has-session -t =bdd_download 2>/dev/null; do sleep 10; done
 for name in bdd100k_images_100k ll_seg_annotations da_seg_annotations det20; do
    if [[ ! -e "$DATA/archives/$name.json" ]]; then
       log "Resume download checks"
       python3 "$P/download.py" >>"$C/download.log" 2>&1; break
    fi
 done
fi
stage prepare "$PY" "$P/prepare.py"
log 'Verify QA file'
while [[ ! -f "$C/QA_pass.json" ]]; do sleep 5; done
stage trained bash "$P/compute.sh" train.py
stage val bash "$P/compute.sh" predict.py
stage bdd_sealed env -u DATA "$PY" "$P/rank.py"
stage bdd_evaluated "$PY" "$P/evaluate.py"
log 'Primary comparison complete'
if [[ "${TRANSFER:-1}" == 1 ]]; then
 stage transfer bash "$P/compute.sh" predict.py --transfer
 stage transfer_sealed env -u DATA "$PY" "$P/rank.py" --transfer
 stage transfer_evaluated "$PY" "$P/evaluate.py" --transfer
fi
log 'Numerical evaluation complete'
