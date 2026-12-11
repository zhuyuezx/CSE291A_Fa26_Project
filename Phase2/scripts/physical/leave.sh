#!/usr/bin/env bash
# Devices leave: each WORKER gets no new request from its index on; its queued work drains.
#   usage (from Phase2/): scripts/physical/leave.sh FLEET "WORKER@INDEX ..." POLICY...
#   e.g.  scripts/physical/leave.sh gpu "L4B@500" ect goodserve ro-g ro-s
#         scripts/physical/leave.sh six "L4B@300 C3@600" ect ro-s
# Uses trace 1. Results: results/physical/FLEET-fleet/leave-WORKER[-WORKER...]/<policy>/
set -euo pipefail
source "$(dirname "$0")/fleets.sh"
fleet=$1; events=$2; shift 2
fleet_args "$fleet" trace1
flags=(); names=()
for e in $events; do flags+=(--leave "$e"); names+=("${e%@*}"); done
out=results/physical/$fleet-fleet/leave-$(IFS=-; echo "${names[*]}")
oracle_args "$@"
python -u -m ros.live.dispatch "${FROZEN[@]}" "${ARGS[@]}" "${ORACLE[@]}" "${flags[@]}" --out "$out" --policies "$@"
