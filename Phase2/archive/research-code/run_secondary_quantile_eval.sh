#!/usr/bin/env bash
# Optional independent follow-up. Start only after the original frozen tables
# and cost estimate are checked against the approved $35 experiment cap.
set -euo pipefail

bundle=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
python=/opt/fleet/venv/bin/python
primary="$bundle/models/phase2/fengfei-final-frozen-20261125"
case "${1:-original}" in
    original)
        secondary="$bundle/models/phase2/fengfei-secondary-holdout-20261125"
        root="$bundle/models/phase2/fengfei-final-eval-20261125/secondary-quantile"
        data="$bundle/models/phase2/workloads-expanded" ;;
    chat)
        secondary="$bundle/models/phase2/fengfei-secondary-chat-20261125"
        root="$bundle/models/phase2/fengfei-final-eval-20261125/secondary-chat-quantile"
        data="$bundle/models/phase2/workloads-secondary-chat" ;;
    *) echo 'Usage: run_secondary_quantile_eval.sh [original|chat]' >&2; exit 2 ;;
esac
fleet_lock="$bundle/models/phase2/fengfei-final-eval-20261125/fleet.lock"

mkdir -p "$root"
exec 9>"$fleet_lock"
flock -n 9 || { echo 'Another fleet replay holds the lock.' >&2; exit 1; }
for required in "$python" "$data/pool.jsonl" "$secondary/plan.json" \
    "$secondary/quantile-candidate.json" "$primary/shared-and-sota.json" \
    "$primary/capability.json"; do
    test -r "$required" || { echo "Missing $required" >&2; exit 1; }
done

common=(--data "$data" --plan "$secondary/plan.json"
        --models "$primary/shared-and-sota.json"
        --endpoint C1=http://172.31.61.18:8080
        --endpoint C2=http://172.31.41.144:8080
        --endpoint C3=http://172.31.55.63:8080
        --timeout 5400 --max-inflight 256)

"$python" -u "$bundle/Phase2/dispatch_benchmark.py" run \
    "${common[@]}" --out "$root/baseline" --policies ect

"$python" -u "$bundle/Phase2/secondary_quantile_benchmark.py" \
    "${common[@]}" --candidate-models "$secondary/quantile-candidate.json" \
    --capability-model "$primary/capability.json" \
    --reference-manifest "$root/baseline/experiment.json" \
    --out "$root/candidates" \
    --policies tail-capability-prior quantile-ect quantile-capability-prior
