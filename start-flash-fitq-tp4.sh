#!/usr/bin/env bash
# Launch NemoChonk-Flash-422B-A24B-Preview FITQ 2.0 (3.5 bpw) at TP=4 on spark5..spark8.
# Weights (~170 GiB total, ~46 GiB/rank) are exported read-only over ConnectX-7 NFSv4.2
# from spark5 (:2053) to spark6, spark7, and spark8.
# Defaults: FP8 KV+Idx cache, 1M context, 5.96M pooled KV tokens (23296 pages), 16 concurrent slots.
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd -P)"
export FITQ="${FITQ:-1}"
export TP="${TP:-4}"
# Do not export capacity defaults here: an exported value beats scripts/local.sh and .env.
# The TP=4 FITQ defaults live in scripts/tp4_config.sh.
exec "${ROOT}/start-flash-tp4.sh" "$@"
