#!/usr/bin/env bash
# Continue the frozen matched main comparison after the online ablation.
# Launch only after the experimental budget increase is authorized.
set -euo pipefail

bundle=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
evaluation="$bundle/models/phase2/fengfei-final-eval-20261125"
online_result="$evaluation/main-capability/tail-capability-online/result.json"
deadline=$((SECONDS + 14400))

while [[ ! -r "$online_result" ]]; do
    if (( SECONDS >= deadline )); then
        echo 'Timed out waiting for the capability-online result.' >&2
        exit 1
    fi
    sleep 20
done

/opt/fleet/venv/bin/python - "$online_result" <<'PY'
import json
import sys

result = json.load(open(sys.argv[1], encoding="utf-8"))
if (result.get("policy") != "tail-capability-online" or
        result["overall"]["attempts"] != 1000 or
        result["overall"]["successful"] != 1000):
    raise SystemExit("Online result incomplete; remaining runs not started")
PY

runner="$bundle/Phase2/run_frozen_tail_eval_v2.sh"
flock -w 180 "$evaluation/fleet.lock" true

bash "$runner" main-baseline fifo round-robin goodserve-request-weakest
bash "$runner" prefix-sota lodestar-ttft freshness-risk quartz-ttft
bash "$runner" main-learned tail-direct-prior tail-direct-online
