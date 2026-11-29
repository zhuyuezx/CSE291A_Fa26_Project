#!/usr/bin/env bash
# ROX_GATE.md day-3 physical RO-S chain (preregistered before any request):
#   1. CPU fixed fleet (C1, C2, C3), frozen secondary-chat plan: RO-S, then a same-day ECT control.
#   2. Mixed fleet (C2, C3, T4), second arrival trace: ECT, RO-S, GoodServe.
# Sequential because C2 and C3 are shared. Embeddings come from the T4G (:8081).
set -uo pipefail
B=/home/ubuntu/fengfei-prior-1000-7b06b518
PY=/opt/fleet/venv/bin/python
R=$B/models/phase2/fengfei-rog-20261127
X=$B/models/phase2/fengfei-mixed-fleet-20261127
POOL=$R/ro-pool.json
FROZEN=(--models $B/models/phase2/fengfei-final-frozen-20261125/shared-and-sota.json
        --capability-model $B/models/phase2/fengfei-final-frozen-20261125/capability.json
        --ro-pool $POOL --ro-beta 0.25 --timeout 5400)
SEQ=(--ro-seq-q 4 --ro-seq-m 1)
ok() { curl -s -m 4 "$1/health" | grep -q ok; }
cd $B/Phase2

until ok http://172.31.61.18:8080 && ok http://172.31.41.144:8080 && ok http://172.31.55.63:8080 \
      && curl -s -m 4 -o /dev/null -w "%{http_code}" http://172.31.12.153:8081/health | grep -q 200; do sleep 30; done
echo "$(date -u) CPU fixed: RO-S, then same-day ECT"
$PY -u dispatch_fleet_seq.py "${FROZEN[@]}" "${SEQ[@]}" --data $B/models/phase2/workloads-secondary-chat \
    --plan $B/models/phase2/fengfei-secondary-chat-20261125/plan.json --ep-bundle $R/ep-bundle-cpu-t4g.json \
    --endpoint C1=http://172.31.61.18:8080 --endpoint C2=http://172.31.41.144:8080 --endpoint C3=http://172.31.55.63:8080 \
    --anchor $R/anchor-cpu-c1-c2.json --anchor $R/anchor-cpu-c3-c4.json \
    --out $R/cpu-fixed-ros --policies ro-seq ect
echo "$(date -u) CPU fixed complete"

until ok http://172.31.11.54:8080; do sleep 30; done
echo "$(date -u) mixed trace 2: ECT, RO-S, GoodServe"
$PY -u dispatch_fleet_seq.py "${FROZEN[@]}" "${SEQ[@]}" --data $B/models/phase2/workloads-gpu-holdout-20261127 \
    --plan $X/trace2/plan.json --ep-bundle $X/trace2/ep-bundle-mixed.json \
    --endpoint C2=http://172.31.41.144:8080 --endpoint C3=http://172.31.55.63:8080 --endpoint T4=http://172.31.11.54:8080 \
    --anchor $X/anchor-cpu-c1-c2.json --anchor $X/anchor-cpu-c3-c4.json --anchor $X/anchor-t4.json \
    --out $X/trace2-fixed --policies ect ro-seq goodserve-dispatch
echo "$(date -u) day-3 RO-S chain complete"
