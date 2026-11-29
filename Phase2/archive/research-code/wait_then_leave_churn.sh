#!/usr/bin/env bash
# Run the graceful C3 withdrawal comparison after all fixed-fleet runs.
set -euo pipefail

bundle=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
evaluation="$bundle/models/phase2/fengfei-final-eval-20261125"
last="$evaluation/main-learned/tail-direct-online/result.json"
deadline=$((SECONDS + 108000))

while [[ ! -r "$last" ]]; do
    if (( SECONDS >= deadline )); then
        echo 'Timed out waiting for the fixed-fleet comparison.' >&2
        exit 1
    fi
    sleep 30
done

/opt/fleet/venv/bin/python - "$evaluation" <<'PY'
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
groups = {
    "main-baselines": (1000, ("ect", "fifo", "round-robin",
                              "goodserve-dispatch", "goodserve-request-weakest")),
    "main-capability": (1000, ("tail-capability-prior",
                               "tail-capability-online")),
    "main-learned": (1000, ("tail-direct-prior", "tail-direct-online")),
    "prefix-sota": (400, ("lodestar-ttft", "freshness-risk", "quartz-ttft")),
}
for group, (expected, policies) in groups.items():
    for policy in policies:
        result = json.loads((root / group / policy / "result.json").read_text())
        if (result.get("policy") != policy or
                result["overall"]["attempts"] != expected or
                result["overall"]["successful"] != expected):
            raise SystemExit(f"Incomplete main result: {group}/{policy}")
print("All fixed-fleet and SOTA prefix runs completed successfully", flush=True)
PY

flock -w 180 "$evaluation/fleet.lock" true
bash "$bundle/Phase2/run_frozen_churn_eval.sh" leave-baseline \
    ect fifo round-robin goodserve-dispatch
bash "$bundle/Phase2/run_frozen_churn_eval.sh" leave-capability \
    tail-capability-prior tail-capability-online
