#!/usr/bin/env bash
# Devices join: each WORKER receives no request before its index, then joins the fleet.
#   usage (from Phase2/): scripts/physical/join.sh FLEET "WORKER@INDEX ..." POLICY...
#   e.g.  scripts/physical/join.sh gpu "L4B@500" ect goodserve ro-g ro-s
#         scripts/physical/join.sh six "C3@300 L4B@600" ect ro-s
# Uses trace 1. Results: results/physical/FLEET-fleet/join-WORKER[-WORKER...]/<policy>/
set -euo pipefail
source "$(dirname "$0")/fleets.sh"
fleet=$1; events=$2; shift 2
fleet_args "$fleet" trace1
flags=(); names=()
for e in $events; do flags+=(--join "$e"); names+=("${e%@*}"); done
out=results/physical/$fleet-fleet/join-$(IFS=-; echo "${names[*]}")
oracle_args "$@"
python -u -m ros.live.dispatch "${FROZEN[@]}" "${ARGS[@]}" "${ORACLE[@]}" "${flags[@]}" --out "$out" --policies "$@"
