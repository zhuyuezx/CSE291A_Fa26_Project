#!/usr/bin/env bash
# Fixed fleet: every device available for the whole trace.
#   usage (from Phase2/): scripts/physical/fixed.sh FLEET TRACE POLICY...     (TRACE: trace1 | trace2)
#   e.g.  scripts/physical/fixed.sh gpu trace1 ect goodserve ro-g ro-s
#         scripts/physical/fixed.sh cpu trace2 ect ro-s     (CPU trace 1 is the earlier cpu-chat plan)
# Results: results/physical/FLEET-fleet/fixed-TRACE/<policy>/; CPU trace 1 in results/physical/cpu-fleet/fixed/
set -euo pipefail
source "$(dirname "$0")/fleets.sh"
fleet=$1; trace=$2; shift 2
fleet_args "$fleet" "$trace"
out=results/physical/$fleet-fleet/fixed-$trace; [ "$fleet" = cpu ] && [ "$trace" != trace2 ] && out=results/physical/cpu-fleet/fixed
oracle_args "$@"
python -u -m ros.live.dispatch "${FROZEN[@]}" "${ARGS[@]}" "${ORACLE[@]}" --out "$out" --policies "$@"
