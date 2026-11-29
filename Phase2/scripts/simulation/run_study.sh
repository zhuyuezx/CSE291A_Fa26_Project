#!/usr/bin/env bash
# Simulate METHODS on the five fleet settings and write one JSON per setting into OUT_DIR.
#   usage: scripts/simulation/run_study.sh OUT_DIR "SEEDS" "METHODS"      (run from Phase2/)
#   RO-S gate:  scripts/simulation/run_study.sh results/simulation/gate "1129 1151" "ro-g ro-s"
#   ablation:   scripts/simulation/run_study.sh results/simulation/ablation "1171 1181" \
#                 "ect-embed ect-queue ro-e ro-g ro-s-unlimited ro-s ro-s-oracle"
set -euo pipefail
OUT=$1; SEEDS=$2; METHODS=$3
D=data/measurements
COMMON="--old-measurements $D/cpu-400 --new-plan $D/cpu-666/plan.json --new-root $D/cpu-666/collection
        --data data/workloads/train-pool --oof data/length-predictor/oof-predictions.json --seeds $SEEDS --methods $METHODS"
CPU="--device C1=cpu:C1 --device C2=cpu:C2 --device C3=cpu:C3"
GPU="--device T4=$D/gpu/T4.jsonl --device L4A=$D/gpu/L4A.jsonl --device L4B=$D/gpu/L4B.jsonl"
MIXED="--device C2=cpu:C2 --device C3=cpu:C3 --device T4=$D/gpu/T4.jsonl"
mkdir -p "$OUT"
export PYTHONUTF8=1
python -m ros.sim.run $COMMON $CPU   --scenarios fixed join leave --out "$OUT/cpu-fleet.json" > /dev/null
python -m ros.sim.run $COMMON $GPU   --scenarios fixed join leave --out "$OUT/gpu-fleet.json" > /dev/null
python -m ros.sim.run $COMMON $MIXED --scenarios fixed join leave --out "$OUT/mixed-fleet.json" > /dev/null
# slowest device joins/leaves instead of the fastest, at the full fixed-fleet load
python -m ros.sim.run $COMMON $GPU   --scenarios join leave --churn-slot 2 --leave-rate-factor 1.0 --out "$OUT/gpu-fleet-slow-churn.json" > /dev/null
python -m ros.sim.run $COMMON $MIXED --scenarios join leave --churn-slot 1 --leave-rate-factor 1.0 --out "$OUT/mixed-fleet-slow-churn.json" > /dev/null
echo "wrote $OUT"
