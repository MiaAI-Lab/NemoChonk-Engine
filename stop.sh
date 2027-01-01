#!/usr/bin/env bash
# Stop whichever NemoChonk variant is running on this machine.
#
# Usage:
#   ./stop.sh               Stop the local engine and any Spark cluster that is up
#   STOP_NFS=1 ./stop.sh    Also remove that variant's NFS-Ganesha sidecar
#   CLEAN_VOLUMES=1 ./stop.sh
#                           Also remove worker Docker NFS volumes (implies STOP_NFS=1)
#   ./stop.sh -h|--help     Show this help
#
# Local Nano (and a --local-p2p pair) is always stopped. A Spark stack is stopped
# when its container, HTTP unit, live pidfile, socket, or NFS sidecar is present.
# Nano TP=2 and Flash use different container names, so both are stopped when both
# are up. STOP_NFS / CLEAN_VOLUMES are forwarded to the cluster stopper.
set -euo pipefail

ROOT="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd)"
STATE_ROOT="${NC_STATE_ROOT:-${ROOT}}"

usage() {
  awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"
}

unit_active() {
  local unit="$1"
  command -v systemctl >/dev/null 2>&1 || return 1
  systemctl --user is-active --quiet "${unit}" 2>/dev/null
}

pid_alive() {
  local pid_file="$1"
  local pid
  [[ -f "${pid_file}" ]] || return 1
  pid="$(tr -d '[:space:]' < "${pid_file}")"
  [[ "${pid}" =~ ^[1-9][0-9]*$ ]] && kill -0 "${pid}" 2>/dev/null
}

container_exists() {
  local name="$1"
  command -v docker >/dev/null 2>&1 || return 1
  docker container inspect "${name}" >/dev/null 2>&1
}

stack_marked() {
  local run_dir="$1"
  local unit="$2"
  local socket="$3"
  shift 3
  unit_active "${unit}" && return 0
  pid_alive "${run_dir}/http.pid" && return 0
  pid_alive "${run_dir}/engine.pid" && return 0
  [[ -S "${socket}" ]] && return 0
  local name
  for name in "$@"; do
    container_exists "${name}" && return 0
  done
  return 1
}

case "${1:-}" in
  -h|--help|help)
    usage
    exit 0
    ;;
esac

declare -a STOP_PLAN=()
STOP_PLAN+=(local)

if stack_marked "${STATE_ROOT}/run-nano-tp2" nemochonk-nano-tp2-http \
     "${STATE_ROOT}/run-nano-tp2/nemochonk_nano_tp2.sock" \
     nemochonk-nano-tp2 nemochonk-nano-tp2-nfs; then
  STOP_PLAN+=(nano-tp2)
fi

flash_marked=0
fitq_nfs=0
plain_nfs=0
if stack_marked "${STATE_ROOT}/run-tp4" nemochonk-flash-tp4-http \
     "${STATE_ROOT}/run-tp4/nemochonk_flash_tp4.sock" \
     nemochonk-flash-tp4; then
  flash_marked=1
fi
container_exists nemochonk-flash-fitq-nfs && fitq_nfs=1
container_exists nemochonk-flash-tp4-nfs && plain_nfs=1
if (( flash_marked == 1 || fitq_nfs == 1 || plain_nfs == 1 )); then
  if (( fitq_nfs == 1 )); then
    STOP_PLAN+=(flash-fitq)
  fi
  if (( plain_nfs == 1 || fitq_nfs == 0 )); then
    STOP_PLAN+=(flash)
  fi
fi

if [[ "${NC_STOP_PRINT:-0}" == "1" ]]; then
  printf '%s\n' "${STOP_PLAN[@]}"
  exit 0
fi

rc=0
"${ROOT}/scripts/stop.sh" || rc=$?

for step in "${STOP_PLAN[@]}"; do
  case "${step}" in
    local) ;;
    nano-tp2)
      env -u FITQ -u DERISKED -u QUANT -u NC_DERISKED_FITQ NANO_TP2=1 \
        "${ROOT}/stop-flash-tp4.sh" || rc=$?
      ;;
    flash-fitq)
      env -u NANO_TP2 -u DERISKED -u QUANT -u NC_DERISKED_FITQ FITQ=1 \
        "${ROOT}/stop-flash-tp4.sh" || rc=$?
      ;;
    flash)
      env -u NANO_TP2 -u FITQ -u DERISKED -u QUANT -u NC_DERISKED_FITQ \
        "${ROOT}/stop-flash-tp4.sh" || rc=$?
      ;;
  esac
done

exit "${rc}"
