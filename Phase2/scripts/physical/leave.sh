#!/usr/bin/env bash
# A device leaves: WORKER gets no new request from request AT on; its queued work drains.
#   usage (from Phase2/): scripts/physical/leave.sh FLEET WORKER AT POLICY...
#   e.g.  scripts/physical/leave.sh gpu L4B 500 ect goodserve ro-g ro-s
# Uses trace 1. Results: results/physical/FLEET-fleet/leave-WORKER/<policy>/
set -euo pipefail
source "$(dirname "$0")/fleets.sh"
fleet=$1; worker=$2; at=$3; shift 3
fleet_args "$fleet" trace1
python -u -m ros.live.dispatch "${FROZEN[@]}" "${ARGS[@]}" --leave-at "$at" --leaving-worker "$worker" \
    --out "results/physical/$fleet-fleet/leave-$worker" --policies "$@"
