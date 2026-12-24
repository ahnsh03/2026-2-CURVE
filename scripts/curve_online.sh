#!/usr/bin/env bash
# CURVE event-only monitor stack. Starting the bridge does not start recording.
set -euo pipefail
source "$(dirname -- "$(realpath -e -- "${BASH_SOURCE[0]}")")/curve_paths.sh"
source "$ML_REPO/scripts/gpu_profiles.sh"
case "${1:-}" in
  check|up|status|stop) ;;
  *) echo "Usage: $0 check|up|status|stop" >&2; exit 2 ;;
esac
[[ $# == 1 ]] || exit 2
curve_load_env
ml_resolve_gpu_profile "${ML_GPU_PROFILE:-auto}"
service=inference${ML_RESOLVED_PROFILE#rtx}
file=$(curve_file "$ML_REPO/docker/compose.online.yaml")
env_file=$(curve_file "$CURVE_ENV")
: "${ML_SHADOW_ROOT:?Set ML_SHADOW_ROOT in the local environment}"
if [[ $1 == up || $1 == check ]]; then
  ML_SHADOW_ROOT=$(curve_dir "$ML_SHADOW_ROOT")
  [[ -w "$ML_SHADOW_ROOT" ]] || { echo 'Session directory is not writable.' >&2; exit 1; }
  curve_file "$ML_REPO/ros/src/ml_quality_monitor/launch/online.launch" >/dev/null
  curve_file "$ML_REPO/third_party/TwinLiteNetPlus/model/model.py" >/dev/null
fi
export ML_SHADOW_ROOT
unset COMPOSE_PROFILES
compose=(docker compose -p ml-quality-online --env-file "$env_file" -f "$file"
         --profile "$ML_RESOLVED_PROFILE" --profile ros)
verify=(python3 -B "$ML_REPO/scripts/curve_online_check.py")
if [[ $1 == up || $1 == check ]]; then
  "${verify[@]}" inputs
  "${compose[@]}" config --format json | "${verify[@]}" config "$service"
  [[ $1 != check ]] || exit 0
fi

monitor=data-flywheel-monitor
if [[ $1 != status ]] && [[ $(docker inspect -f '{{.State.Running}}' "$monitor" 2>/dev/null || :) == true ]]; then
  processes=$(docker top "$monitor" -eo pid,args)
  if grep -Eq 'quality_monitor_node\.py|roslaunch .*ml_quality_monitor' <<< "$processes"; then
    echo 'Stop the active monitor with Ctrl+C in its roslaunch terminal first.' >&2
    exit 1
  fi
fi
case "$1" in
  up)
    "${compose[@]}" up -d --no-build --pull never "$service" ros
    "${verify[@]}" ready
    echo 'To open the monitor: docker exec -it data-flywheel-monitor bash'
    echo 'Inside the container: roslaunch ml_quality_monitor online.launch'
    ;;
  status)
    "${compose[@]}" ps -a "$service" ros
    "${verify[@]}" status ;;
  stop)
    "${compose[@]}" stop -t 30 ros "$service" ;;
esac
