#!/usr/bin/env bash
# Launch NemoChonk-Flash-422B-A24B-Preview FITQ 2.0 (3.5 bpw) at TP=2 on spark5 + spark6.
# Weights are exported read-only over ConnectX-7 NFSv4.2 from spark5 (:2053) to spark6.
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd -P)"
export FITQ="${FITQ:-1}"
export TP="${TP:-2}"
# Do not export capacity defaults here: an exported value beats scripts/local.sh and .env.
# The TP=2 FITQ defaults live in scripts/tp4_config.sh.
# PCA lookup happens in start-flash-tp4.sh after MODEL_DIR is known.
# Do not pin PCA_SIDECAR to the Preview path here: a Derisked FITQ stand
# bind-mounts its own model dir, so a Preview-only path is invisible in /model.
exec "${ROOT}/start-flash-tp4.sh" "$@"
