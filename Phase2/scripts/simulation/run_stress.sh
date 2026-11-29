#!/usr/bin/env bash
# Stress test: larger fleets built from the six measured devices (replicas reuse a device's measurements).
#   usage (from Phase2/): scripts/simulation/run_stress.sh OUT_DIR "SEEDS" "METHODS"
#   e.g.  scripts/simulation/run_stress.sh results/simulation/stress "1201 1213" "ro-g ro-s"
# Fleets: 6 = C1 C2 C3 T4 L4A L4B; 8 = 6 + C3 + L4A; 10 = 6 + C1 + C3 + T4 + L4B.
# Scenarios: fixed, and the fastest-decoding device joins / leaves at request 200 of 400.
set -euo pipefail
OUT=$1; SEEDS=$2; METHODS=$3
D=data/measurements
COMMON="--old-measurements $D/cpu-400 --new-plan $D/cpu-666/plan.json --new-root $D/cpu-666/collection
        --data data/workloads/train-pool --oof data/length-predictor/oof-predictions.json --seeds $SEEDS --methods $METHODS
        --scenarios fixed join leave"
SIX="--device C1=cpu:C1 --device C2=cpu:C2 --device C3=cpu:C3
     --device T4=$D/gpu/T4.jsonl --device L4A=$D/gpu/L4A.jsonl --device L4B=$D/gpu/L4B.jsonl"
EIGHT="$SIX --device C3b=cpu:C3 --device L4Ab=$D/gpu/L4A.jsonl"
TEN="$SIX --device C1b=cpu:C1 --device C3b=cpu:C3 --device T4b=$D/gpu/T4.jsonl --device L4Bb=$D/gpu/L4B.jsonl"
mkdir -p "$OUT"
export PYTHONUTF8=1
python -m ros.sim.run $COMMON $SIX   --out "$OUT/fleet-6.json" > /dev/null
python -m ros.sim.run $COMMON $EIGHT --out "$OUT/fleet-8.json" > /dev/null
python -m ros.sim.run $COMMON $TEN   --out "$OUT/fleet-10.json" > /dev/null
echo "wrote $OUT"
