#!/usr/bin/env bash
# Load stress test: heavier offered load than the main study (loads .23/.30/.40 instead of .14/.18/.23,
# in units of the three-CPU fleet's capacity, scaled to each fleet), fixed fleets of 3 and 10 devices.
#   usage (from Phase2/): scripts/simulation/run_load_stress.sh OUT_DIR "SEEDS" "METHODS"
#   e.g.  scripts/simulation/run_load_stress.sh results/simulation/load-stress "1223 1231" "ect-embed ro-g ro-s"
set -euo pipefail
OUT=$1; SEEDS=$2; METHODS=$3
D=data/measurements
COMMON="--old-measurements $D/cpu-400 --new-plan $D/cpu-666/plan.json --new-root $D/cpu-666/collection
        --data data/workloads/train-pool --oof data/length-predictor/oof-predictions.json --seeds $SEEDS --methods $METHODS
        --scenarios fixed --rates 0.23 0.30 0.40"
CPU="--device C1=cpu:C1 --device C2=cpu:C2 --device C3=cpu:C3"
GPU="--device T4=$D/gpu/T4.jsonl --device L4A=$D/gpu/L4A.jsonl --device L4B=$D/gpu/L4B.jsonl"
MIXED="--device C2=cpu:C2 --device C3=cpu:C3 --device T4=$D/gpu/T4.jsonl"
TEN="$CPU $GPU --device C1b=cpu:C1 --device C3b=cpu:C3 --device T4b=$D/gpu/T4.jsonl --device L4Bb=$D/gpu/L4B.jsonl"
mkdir -p "$OUT"
export PYTHONUTF8=1
python -m ros.sim.run $COMMON $CPU   --out "$OUT/cpu-fleet.json" > /dev/null
python -m ros.sim.run $COMMON $GPU   --out "$OUT/gpu-fleet.json" > /dev/null
python -m ros.sim.run $COMMON $MIXED --out "$OUT/mixed-fleet.json" > /dev/null
python -m ros.sim.run $COMMON $TEN   --out "$OUT/fleet-10.json" > /dev/null
echo "wrote $OUT"
