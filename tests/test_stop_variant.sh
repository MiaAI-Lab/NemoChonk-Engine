#!/usr/bin/env bash
# ./stop.sh chooses every stack that is actually up. NC_STOP_PRINT does not stop anything.
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
STOP="${ROOT}/stop.sh"

fail() {
  printf 'FAIL: %s\n' "$*" >&2
  exit 1
}

tmp="$(mktemp -d)"
trap 'rm -rf "${tmp}"' EXIT

cat > "${tmp}/docker" <<'EOF'
#!/usr/bin/env bash
name="${*: -1}"
[[ -n "${DOCKER_PRESENT:-}" && -f "${DOCKER_PRESENT}/${name}" ]]
EOF
chmod +x "${tmp}/docker"

plan() {
  local present="$1"
  shift
  mkdir -p "${present}"
  PATH="${tmp}:${PATH}" DOCKER_PRESENT="${present}" NC_STATE_ROOT="${tmp}/state" \
    NC_STOP_PRINT=1 "${STOP}" > "${tmp}/out"
  printf '%s' "$(cat "${tmp}/out")"
}

expect() {
  local want="$1"
  shift
  local got
  got="$(plan "$@")"
  [[ "${got}" == "${want}" ]] || fail "got [${got}] want [${want}]"
}

expect $'local' "${tmp}/none"

mkdir -p "${tmp}/state/run-nano-tp2"
echo $$ > "${tmp}/state/run-nano-tp2/http.pid"
expect $'local\nnano-tp2' "${tmp}/none"

rm -rf "${tmp}/state"
mkdir -p "${tmp}/present"
touch "${tmp}/present/nemochonk-flash-tp4"
expect $'local\nflash' "${tmp}/present"

rm -f "${tmp}/present/nemochonk-flash-tp4"
touch "${tmp}/present/nemochonk-flash-fitq-nfs"
expect $'local\nflash-fitq' "${tmp}/present"

touch "${tmp}/present/nemochonk-flash-tp4-nfs"
expect $'local\nflash-fitq\nflash' "${tmp}/present"

touch "${tmp}/present/nemochonk-nano-tp2"
expect $'local\nnano-tp2\nflash-fitq\nflash' "${tmp}/present"

help_text="$("${STOP}" -h)"
grep -q "Stop whichever NemoChonk variant is running" <<<"${help_text}" || fail "help missing"

echo "ok"
