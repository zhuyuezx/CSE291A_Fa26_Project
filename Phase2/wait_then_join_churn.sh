#!/usr/bin/env bash
# Wait for the leave comparison, then for the user-started C4 service.
# One fresh quick anchor is shared by all scored join policies.
set -euo pipefail

bundle=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
evaluation="$bundle/models/phase2/fengfei-final-eval-20261125"
frozen="$bundle/models/phase2/fengfei-final-frozen-20261125"
leave="$evaluation/leave-c3-at501-rate10"
anchor="$frozen/c4-quick-anchor.json"
deadline=$((SECONDS + 259200))

while [[ ! -r "$leave/capability/tail-capability-online/result.json" ]]; do
    if (( SECONDS >= deadline )); then
        echo 'Timed out waiting for the graceful-leave comparison.' >&2
        exit 1
    fi
    sleep 30
done

/opt/fleet/venv/bin/python - "$leave" <<'PY'
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
for group, policies in {
    "baselines": ("ect", "fifo", "round-robin", "goodserve-dispatch"),
    "capability": ("tail-capability-prior", "tail-capability-online"),
}.items():
    for policy in policies:
        result = json.loads((root / group / policy / "result.json").read_text())
        if result.get("policy") != policy or \
                result["overall"]["attempts"] != 1000 or \
                result["overall"]["successful"] != 1000:
            raise SystemExit(f"Incomplete leave result: {group}/{policy}")
print("All six leave policies completed successfully", flush=True)
PY

while ! curl --silent --fail --max-time 3 \
        http://172.31.51.214:8080/health >/dev/null; do
    if (( SECONDS >= deadline )); then
        echo 'Timed out waiting for C4; start it from CloudShell when ready.' >&2
        exit 1
    fi
    sleep 30
done

flock -w 180 "$evaluation/fleet.lock" true
if [[ ! -e "$anchor" ]]; then
    /opt/fleet/venv/bin/python "$bundle/Phase2/collect_quick_cpu_anchor.py" \
        --endpoint http://172.31.51.214:8080 --out "$anchor"
fi

bash "$bundle/Phase2/run_frozen_churn_eval.sh" join-baseline \
    ect fifo round-robin goodserve-dispatch
bash "$bundle/Phase2/run_frozen_churn_eval.sh" join-capability \
    tail-capability-prior tail-capability-online
