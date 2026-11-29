#!/usr/bin/env bash
# Sequential, resumable physical CPU join and graceful-leave evaluations.
# The join uses the original 0.18 rps frozen plan; the leave uses a separately
# frozen 0.10 rps plan because the remaining two CPUs overload at 0.18 rps.
set -euo pipefail

stage=${1:?Usage: bash run_frozen_churn_eval.sh STAGE [policy ...]}
shift
bundle=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
python=/opt/fleet/venv/bin/python
plan_dir="$bundle/models/phase2/fengfei-final-frozen-20261125"
root="$bundle/models/phase2/fengfei-final-eval-20261125"
data="$bundle/models/phase2/workloads-expanded"
models="$plan_dir/shared-and-sota.json"
candidate="$plan_dir/direct.json"
capability="$plan_dir/capability.json"
anchor="$plan_dir/c4-quick-anchor.json"

mkdir -p "$root"
exec 9>"$root/fleet.lock"
flock -n 9 || { echo 'Another frozen fleet replay holds the lock.' >&2; exit 1; }
for required in "$python" "$models" "$candidate" "$data/pool.jsonl"; do
    test -r "$required" || { echo "Missing $required" >&2; exit 1; }
done

common=(--data "$data" --models "$models"
    --endpoint C1=http://172.31.61.18:8080
    --endpoint C2=http://172.31.41.144:8080
    --endpoint C3=http://172.31.55.63:8080
    --timeout 5400 --max-inflight 256)

case "$stage" in
    join-baseline|join-learned|join-capability)
        test -r "$anchor" || { echo "Missing $anchor" >&2; exit 1; }
        plan="$plan_dir/plan.json"
        root="$root/join-c4-at501"
        common+=(--endpoint C4=http://172.31.51.214:8080
                 --join-at 501 --joining-anchor "$anchor"
                 --joining-anchor-mode quick)
        ;;
    leave-baseline|leave-learned|leave-capability)
        plan="$plan_dir/leave1000-rate10-plan.json"
        root="$root/leave-c3-at501-rate10"
        common+=(--leave-at 501 --leaving-worker C3)
        ;;
    *) echo "Unknown stage: $stage" >&2; exit 2 ;;
esac
test -r "$plan" || { echo "Missing $plan" >&2; exit 1; }

case "$stage" in
    *-baseline)
        if (( $# == 0 )); then set -- ect fifo round-robin goodserve-dispatch; fi
        "$python" -u "$bundle/Phase2/dispatch_benchmark.py" run \
            "${common[@]}" --plan "$plan" --out "$root/baselines" --policies "$@"
        ;;
    *-learned)
        if (( $# == 0 )); then set -- tail-direct-prior tail-direct-online; fi
        reference="$root/baselines/experiment.json"
        test -r "$reference" || { echo "Missing baseline manifest: $reference" >&2; exit 1; }
        "$python" -u "$bundle/Phase2/dispatch_tail_shape.py" \
            "${common[@]}" --plan "$plan" --out "$root/learned" \
            --candidate-models "$candidate" --reference-manifest "$reference" \
            --policies "$@"
        ;;
    *-capability)
        if (( $# == 0 )); then set -- tail-capability-prior tail-capability-online; fi
        reference="$root/baselines/experiment.json"
        test -r "$reference" || { echo "Missing baseline manifest: $reference" >&2; exit 1; }
        test -r "$capability" || { echo "Missing capability model: $capability" >&2; exit 1; }
        "$python" -u "$bundle/Phase2/dispatch_tail_shape.py" \
            "${common[@]}" --plan "$plan" --out "$root/capability" \
            --candidate-models "$capability" --reference-manifest "$reference" \
            --policies "$@"
        ;;
esac
