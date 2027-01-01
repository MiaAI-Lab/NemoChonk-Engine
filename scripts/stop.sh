#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
# shellcheck source=scripts/config.sh
source "${ROOT}/scripts/config.sh"

mkdir -p "${RUN_DIR}"
if [[ "${NC_HOLDING_LOCK:-0}" != "1" ]]; then
  exec 9>"${LOCK_FILE}"
  if ! flock -n 9; then
    echo "[ERROR] Another start/stop is already in progress (lock: ${LOCK_FILE})." >&2
    exit 1
  fi
fi

if command -v systemctl >/dev/null 2>&1 && systemctl --user is-system-running >/dev/null 2>&1; then
  systemctl --user stop nemochonk-http nemochonk-engine 2>/dev/null || true
  systemctl --user reset-failed nemochonk-http nemochonk-engine 2>/dev/null || true
fi

stop_pid_file() {
  local pid_file="$1"
  local label="$2"
  local PID
  if [[ ! -f "${pid_file}" ]]; then
    return 0
  fi
  PID="$(tr -d '[:space:]' < "${pid_file}")"
  if [[ ! "${PID}" =~ ^[1-9][0-9]*$ ]]; then
    echo "[stop] Ignoring invalid PID in ${pid_file}: ${PID}" >&2
    rm -f "${pid_file}"
    return 0
  fi
  if kill -0 "${PID}" 2>/dev/null; then
    echo "[stop] Stopping ${label} (PID ${PID})..."
    kill "${PID}" 2>/dev/null || true
    for _ in $(seq 1 15); do
      if ! kill -0 "${PID}" 2>/dev/null; then
        break
      fi
      sleep 1
    done
    if kill -0 "${PID}" 2>/dev/null; then
      echo "[stop] Force-killing ${label} (PID ${PID})..."
      kill -9 "${PID}" 2>/dev/null || true
    fi
  fi
  rm -f "${pid_file}"
}

for svc in http engine; do
  stop_pid_file "${RUN_DIR}/${svc}.pid" "${svc}"
done
shopt -s nullglob
for pid_file in "${RUN_DIR}"/engine-rank*.pid; do
  stop_pid_file "${pid_file}" "$(basename "${pid_file}" .pid)"
done
shopt -u nullglob
rm -f "${SOCK_PATH}"
echo "[stop] Stopped."
