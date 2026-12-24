#!/usr/bin/env bash
# Source this file from a CURVE entry point. Do not infer the checkout from $PWD.
curve_dir() {
  local path
  if [[ -z "$1" ]] || ! path=$(realpath -e -- "$1") || [[ ! -d "$path" ]]; then
    printf 'CURVE directory missing or invalid: %s\n' "$1" >&2
    return 1
  fi
  printf '%s\n' "$path"
}

curve_file() {
  local path
  if [[ -z "$1" ]] || ! path=$(realpath -e -- "$1") || [[ ! -f "$path" ]]; then
    printf 'CURVE file missing or invalid: %s\n' "$1" >&2
    return 1
  fi
  printf '%s\n' "$path"
}

curve_paths() {
  local helper checkout root common
  helper=$(curve_file "${BASH_SOURCE[0]}") || return 1
  checkout=$(dirname -- "$(dirname -- "$helper")")
  if command -v git >/dev/null; then
    root=$(git -C "$checkout" rev-parse --show-toplevel) || return 1
    ML_REPO=$(curve_dir "$root") || return 1
    common=$(git -C "$checkout" rev-parse --path-format=absolute --git-common-dir) || return 1
    common=$(curve_dir "$common") || return 1
    CURVE_MAIN=$(dirname -- "$common")
  elif [[ -f /.dockerenv && -e "$checkout/.git" ]]; then
    # The CPU test image has a read-only checkout and no Git executable.
    ML_REPO=$(curve_dir "$checkout") || return 1
    CURVE_MAIN=$ML_REPO
  else
    echo 'Git is required to locate the CURVE checkout.' >&2
    return 1
  fi
  if [[ "$ML_REPO" != "$checkout" || ! -f "$ML_REPO/scripts/gpu_profiles.sh" || ! -d "$ML_REPO/src/quality_estimation" ]]; then
    echo "Not a CURVE checkout: $checkout" >&2
    return 1
  fi
  ML_WS=$(curve_dir "${ML_WS:-$(dirname -- "$CURVE_MAIN")}") || return 1
}

curve_load_env() {
  local checkout=$ML_REPO workspace=$ML_WS profile=${ML_GPU_PROFILE:-} sessions=${ML_SHADOW_ROOT:-}
  local archive=${ML_MORAI_ARCHIVE_ROOT:-}
  CURVE_ENV=${ML_LOCAL_ENV:-$ML_REPO/config/local.env}
  if [[ -z "${ML_LOCAL_ENV:-}" && ! -e "$CURVE_ENV" ]]; then
    CURVE_ENV=$CURVE_MAIN/config/local.env
  fi
  if [[ -f "$CURVE_ENV" ]]; then
    CURVE_ENV=$(curve_file "$CURVE_ENV") || return 1
    set -a
    # shellcheck disable=SC1090
    source "$CURVE_ENV"
    set +a
  fi
  ML_REPO=$checkout
  ML_WS=$workspace
  [[ -z "$profile" ]] || ML_GPU_PROFILE=$profile
  [[ -z "$sessions" ]] || ML_SHADOW_ROOT=$sessions
  [[ -z "$archive" ]] || ML_MORAI_ARCHIVE_ROOT=$archive
}

curve_paths
