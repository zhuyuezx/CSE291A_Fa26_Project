#!/usr/bin/env bash
# Sequential physical evaluation on the already qualified C1/C2/C3 CPU fleet.
# Run on the AWS router after copying the frozen models and this source tree.
set -euo pipefail

stage=${1:?Usage: bash run_frozen_tail_eval.sh STAGE [policy ...]}
shift
bundle=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
python=/opt/fleet/venv/bin/python
plan_dir="$bundle/models/phase2/fengfei-final-frozen-20261125"
evaluation="$bundle/models/phase2/fengfei-final-eval-20261125"
data="$bundle/models/phase2/workloads-expanded"
models="$plan_dir/shared-and-sota.json"
candidate="$plan_dir/direct.json"
capability="$plan_dir/capability.json"

mkdir -p "$evaluation"
exec 9>"$evaluation/fleet.lock"
flock -n 9 || { echo 'Another frozen fleet replay holds the lock.' >&2; exit 1; }

for required in "$python" "$models" "$plan_dir/plan.json" "$data/pool.jsonl"; do
    test -r "$required" || { echo "Missing $required" >&2; exit 1; }
done

common=(--data "$data" --models "$models"
    --endpoint C1=http://172.31.61.18:8080
    --endpoint C2=http://172.31.41.144:8080
    --endpoint C3=http://172.31.55.63:8080
    --timeout 5400 --max-inflight 256)

case "$stage" in
    main-baseline)
        if (( $# == 0 )); then set -- ect fifo round-robin goodserve-dispatch; fi
        "$python" -u "$bundle/Phase2/dispatch_benchmark.py" run \
            "${common[@]}" --plan "$plan_dir/plan.json" \
            --out "$evaluation/main-baselines" --policies "$@"
        ;;
    main-learned)
        if (( $# == 0 )); then set -- tail-direct-prior tail-direct-online; fi
        test -r "$candidate" || { echo "Missing $candidate" >&2; exit 1; }
        test -r "$evaluation/main-baselines/experiment.json" || {
            echo 'The main baseline manifest must exist first.' >&2; exit 1;
        }
        "$python" -u "$bundle/Phase2/dispatch_tail_shape.py" \
            "${common[@]}" --plan "$plan_dir/plan.json" \
            --candidate-models "$candidate" \
            --reference-manifest "$evaluation/main-baselines/experiment.json" \
            --out "$evaluation/main-learned" --policies "$@"
        ;;
    main-capability)
        if (( $# == 0 )); then set -- tail-capability-prior tail-capability-online; fi
        test -r "$capability" || { echo "Missing $capability" >&2; exit 1; }
        test -r "$evaluation/main-baselines/experiment.json" || {
            echo 'The main baseline manifest must exist first.' >&2; exit 1;
        }
        "$python" -u "$bundle/Phase2/dispatch_tail_shape.py" \
            "${common[@]}" --plan "$plan_dir/plan.json" \
            --candidate-models "$capability" \
            --reference-manifest "$evaluation/main-baselines/experiment.json" \
            --out "$evaluation/main-capability" --policies "$@"
        ;;
    prefix-sota)
        if (( $# == 0 )); then set -- lodestar-ttft freshness-risk quartz-ttft; fi
        test -r "$plan_dir/prefix400-plan.json" || {
            echo 'The frozen 400-request prefix plan is missing.' >&2; exit 1;
        }
        "$python" -u "$bundle/Phase2/dispatch_benchmark.py" run \
            "${common[@]}" --plan "$plan_dir/prefix400-plan.json" \
            --out "$evaluation/prefix-sota" --policies "$@"
        ;;
    *)
        echo "Unknown stage: $stage" >&2
        exit 2
        ;;
esac
