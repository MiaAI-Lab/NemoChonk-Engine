#!/usr/bin/env bash
# Selector contract for ./start.sh. NC_LAUNCH_PRINT stops before any engine or cluster command.
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
START="${ROOT}/start.sh"

fail() {
  printf 'FAIL: %s\n' "$*" >&2
  exit 1
}

# Drop variant selectors inherited from the developer shell.
unset MODEL QUANT TP FITQ DERISKED NANO_TP2 NC_LOCAL_P2P MODEL_DIR HF_REPO_ID \
  NC_VARIANT_LOCAL_P2P NC_LAUNCH_PRINT || true

run_print() {
  env -u MODEL -u QUANT -u TP -u FITQ -u DERISKED -u NANO_TP2 -u NC_LOCAL_P2P \
    -u MODEL_DIR -u HF_REPO_ID -u NC_VARIANT_LOCAL_P2P \
    NC_LAUNCH_PRINT=1 "$@"
}

expect() {
  local want="$1"
  shift
  local got
  got="$(run_print "${START}" "$@")"
  [[ "${got}" == "${want}" ]] || fail "$* -> [${got}] want [${want}]"
}

expect_env() {
  local want="$1"
  shift
  local got
  got="$(NC_LAUNCH_PRINT=1 "$@")"
  [[ "${got}" == "${want}" ]] || fail "env $* -> [${got}] want [${want}]"
}

expect_fail() {
  local status=0
  run_print "${START}" "$@" >/dev/null 2>&1 || status=$?
  [[ "${status}" != "0" ]] || fail "expected failure: $*"
}

expect "impl=original" 
expect "impl=original" status
expect "impl=original" restart
expect "impl=original" banner

expect_env "impl=original" env TP=4 "${START}"
expect_env "impl=original" env NC_LOCAL_P2P=1 "${START}"

expect "impl=single action=start model=nano quant= tp=1 local=0 nano=0 quant_env=" nano
expect "impl=cluster action=start model=nano quant= tp=2 local=0 nano=1 quant_env=" nano --tp 2
expect "impl=cluster action=start model=nano quant= tp=2 local=0 nano=1 quant_env=" --tp 2
expect "impl=cluster action=status model=nano quant= tp=2 local=0 nano=1 quant_env=" nano --tp 2 status

expect "impl=cluster action=start model=flash quant=lossless tp=4 local=0 nano=0 quant_env=lossless" flash
expect "impl=cluster action=start model=flash quant=fitq tp=2 local=0 nano=0 quant_env=fitq" flash --quant fitq
expect "impl=cluster action=start model=flash quant=fitq tp=4 local=0 nano=0 quant_env=fitq" flash --quant fitq --tp 4
expect "impl=cluster action=start model=flash quant=derisked tp=4 local=0 nano=0 quant_env=derisked" flash --quant derisked
expect "impl=cluster action=start model=flash quant=derisked-fitq tp=2 local=0 nano=0 quant_env=derisked-fitq" flash --quant derisked-fitq
expect "impl=cluster action=start model=flash quant=lossless tp=2 local=0 nano=0 quant_env=lossless" flash --tp 2 --model-dir /tmp/custom-weights
expect "impl=local action=start model=flash quant=fitq tp=2 local=1 nano=0 quant_env=" flash --quant fitq --local-p2p
expect "impl=local action=start model=flash quant=derisked-fitq tp=2 local=1 nano=0 quant_env=" flash --quant derisked-fitq --local-p2p

expect_env "impl=cluster action=start model=flash quant=fitq tp=4 local=0 nano=0 quant_env=fitq" \
  env QUANT=fitq TP=4 "${START}"
expect_env "impl=cluster action=start model=flash quant=derisked tp=4 local=0 nano=0 quant_env=derisked" \
  env QUANT=fitq "${START}" flash --quant derisked
expect_env "impl=cluster action=start model=nano quant= tp=2 local=0 nano=1 quant_env=" \
  env NANO_TP2=1 "${START}"
expect_env "impl=cluster action=start model=flash quant=fitq tp=2 local=0 nano=0 quant_env=fitq" \
  env FITQ=1 "${START}"
expect_env "impl=local action=start model=flash quant=fitq tp=2 local=1 nano=0 quant_env=fitq" \
  env MODEL=flash QUANT=fitq NC_LOCAL_P2P=1 "${START}"

expect_fail --tp 4
expect_fail flash --quant derisked --tp 2
expect_fail flash --tp 2
expect_fail flash --local-p2p
expect_fail nano --quant fitq
expect_fail --not-a-flag

help_text="$(env NC_LAUNCH_PRINT= "${START}" -h)"
grep -q "Start (or restart)" <<<"${help_text}" || fail "original help text missing"
grep -q "derisked-fitq" <<<"${help_text}" || fail "variant help text missing"

(
  cd "${ROOT}"
  # shellcheck disable=SC1091
  eval "$(NC_NO_LOCAL=1 QUANT=derisked-fitq TP=2 bash -c 'source scripts/tp4_config.sh; printf "repo=%s\ntp=%s\npages=%s\n" "$HF_REPO_ID" "$TP" "$NC_KV_POOL_PAGES"')"
  [[ "${repo}" == "Mia-AiLab/NemoChonk-Flash-422B-A24B-Derisked-FITQ2-3.5bpw" ]] || fail "derisked-fitq repo ${repo}"
  [[ "${tp}" == "2" ]] || fail "derisked-fitq tp ${tp}"
  [[ "${pages}" == "6400" ]] || fail "derisked-fitq pages ${pages}"
)

(
  cd "${ROOT}"
  eval "$(NC_NO_LOCAL=1 QUANT=fitq TP=4 bash -c 'source scripts/tp4_config.sh; printf "repo=%s\npages=%s\n" "$HF_REPO_ID" "$NC_KV_POOL_PAGES"')"
  [[ "${repo}" == "Mia-AiLab/NemoChonk-Flash-422B-A24B-Preview-FITQ2-3.5bpw" ]] || fail "fitq tp4 repo ${repo}"
  [[ "${pages}" == "23296" ]] || fail "fitq tp4 pages ${pages}"
)

echo "ok"
