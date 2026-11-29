#!/usr/bin/env bash
# Independent replication on the never-run secondary chat plan, started only
# after all six C4-join policies completed successfully. The frozen ECT and
# 14-coefficient prior are compared on 1,000 new requests (100 unseen chat);
# the runner also includes the separately frozen q80 quantile variants.
# Launch only with the user's explicit approval.
set -euo pipefail

bundle=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
evaluation="$bundle/models/phase2/fengfei-final-eval-20261125"
join="$evaluation/join-c4-at501"
deadline=$((SECONDS + 172800))

while [[ ! -r "$join/capability/tail-capability-online/result.json" ]]; do
    if (( SECONDS >= deadline )); then
        echo 'Timed out waiting for the C4 join comparison.' >&2
        exit 1
    fi
    sleep 60
done

/opt/fleet/venv/bin/python - "$join" <<'PY'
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
            raise SystemExit(f"Incomplete join result: {group}/{policy}")
print("All six join policies completed successfully", flush=True)
PY

# Wait for the join runner to release the fleet lock, then run.
flock -w 600 "$evaluation/fleet.lock" true
bash "$bundle/Phase2/run_secondary_quantile_eval.sh" chat
