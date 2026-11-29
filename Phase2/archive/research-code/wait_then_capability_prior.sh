#!/usr/bin/env bash
# Keep the CPU fleet busy after the frozen ECT baseline completes successfully.
set -euo pipefail

bundle=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
evaluation="$bundle/models/phase2/fengfei-final-eval-20261125"
ect_result="$evaluation/main-baselines/ect/result.json"
deadline=$((SECONDS + 10800))

while [[ ! -r "$ect_result" ]]; do
    if (( SECONDS >= deadline )); then
        echo 'Timed out waiting for the frozen ECT result.' >&2
        exit 1
    fi
    sleep 20
done

/opt/fleet/venv/bin/python - "$ect_result" <<'PY'
import json
import sys

result = json.load(open(sys.argv[1], encoding="utf-8"))
if (result.get("policy") != "ect" or
        result["overall"]["attempts"] != 1000 or
        result["overall"]["successful"] != 1000):
    raise SystemExit("ECT result incomplete; capability replay not started")
PY

flock -w 180 "$evaluation/fleet.lock" true
bash "$bundle/Phase2/run_frozen_tail_eval_v2.sh" \
    main-capability tail-capability-prior
