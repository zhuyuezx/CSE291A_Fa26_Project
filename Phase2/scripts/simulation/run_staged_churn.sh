#!/usr/bin/env bash
# Staged churn on the six-device fleet: two devices leave (or join) one after the other.
#   usage (from Phase2/): scripts/simulation/run_staged_churn.sh OUT_DIR "SEEDS" "METHODS"
#   e.g.  scripts/simulation/run_staged_churn.sh results/simulation/staged-churn "1237 1249" "ect-embed ro-g ro-s"
# Leave: L4B at request 120, C3 at 240 (of 400; 300 and 600 of 1,000 on hardware). Join: the reverse.
set -euo pipefail
OUT=$1; SEEDS=$2; METHODS=$3
D=data/measurements
COMMON="--old-measurements $D/cpu-400 --new-plan $D/cpu-666/plan.json --new-root $D/cpu-666/collection
        --data data/workloads/train-pool --oof data/length-predictor/oof-predictions.json --seeds $SEEDS --methods $METHODS
        --scenarios churn"
SIX="--device C1=cpu:C1 --device C2=cpu:C2 --device C3=cpu:C3
     --device T4=$D/gpu/T4.jsonl --device L4A=$D/gpu/L4A.jsonl --device L4B=$D/gpu/L4B.jsonl"
mkdir -p "$OUT"
export PYTHONUTF8=1
python -m ros.sim.run $COMMON $SIX --events leave:L4B@120 leave:C3@240 --out "$OUT/six-leave.json" > /dev/null
python -m ros.sim.run $COMMON $SIX --events join:C3@120 join:L4B@240 --out "$OUT/six-join.json" > /dev/null
echo "wrote $OUT"
