#!/usr/bin/env bash
# Run the frozen GoodServe dispatch adaptation after the primary learned prior.
set -euo pipefail

bundle=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
evaluation="$bundle/models/phase2/fengfei-final-eval-20261125"
prior_result="$evaluation/main-capability/tail-capability-prior/result.json"
deadline=$((SECONDS + 14400))

while [[ ! -r "$prior_result" ]]; do
    if (( SECONDS >= deadline )); then
        echo 'Timed out waiting for the frozen capability-prior result.' >&2
        exit 1
    fi
    sleep 20
done

/opt/fleet/venv/bin/python - "$prior_result" <<'PY'
import json
import sys

result = json.load(open(sys.argv[1], encoding="utf-8"))
if (result.get("policy") != "tail-capability-prior" or
        result["overall"]["attempts"] != 1000 or
        result["overall"]["successful"] != 1000):
    raise SystemExit("Capability-prior result incomplete; GoodServe replay not started")
PY

flock -w 180 "$evaluation/fleet.lock" true
bash "$bundle/Phase2/run_frozen_tail_eval_v2.sh" \
    main-baseline goodserve-dispatch
