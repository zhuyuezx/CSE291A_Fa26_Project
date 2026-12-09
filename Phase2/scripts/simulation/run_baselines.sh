#!/usr/bin/env bash
# Course baselines and held-out class mixes in simulation, on fresh seeds 1259/1277 (fixed fleets).
#   1. every fleet: each device alone, round robin, least outstanding, ECT, GoodServe and RO-S, at four
#      loads (0.05 = the fast device mostly idle, then the three study loads), steady and bursty arrivals;
#   2. every fleet x four held-out class mixes (data/workloads/gpu-test-holdout/mixes.json): RO-S still
#      samples its futures from the declared mix.
#   usage: scripts/simulation/run_baselines.sh OUT_DIR        (run from Phase2/)
set -euo pipefail
OUT=$1
D=data/measurements
COMMON="--old-measurements $D/cpu-400 --new-plan $D/cpu-666/plan.json --new-root $D/cpu-666/collection
        --data data/workloads/train-pool --oof data/length-predictor/oof-predictions.json --seeds 1259 1277"
declare -A FLEET=(
  [cpu]="--device C1=cpu:C1 --device C2=cpu:C2 --device C3=cpu:C3"
  [gpu]="--device T4=$D/gpu/T4.jsonl --device L4A=$D/gpu/L4A.jsonl --device L4B=$D/gpu/L4B.jsonl"
  [mixed]="--device C2=cpu:C2 --device C3=cpu:C3 --device T4=$D/gpu/T4.jsonl")
declare -A ALONE=([cpu]="always-C1 always-C2 always-C3" [gpu]="always-T4 always-L4A always-L4B"
                  [mixed]="always-C2 always-C3 always-T4")
mkdir -p "$OUT/baselines" "$OUT/mixes"
export PYTHONUTF8=1
for f in cpu gpu mixed; do
  python -m ros.sim.run $COMMON ${FLEET[$f]} --rates 0.05 0.14 0.18 0.23 \
    --methods ${ALONE[$f]} round-robin least-outstanding ro-s --out "$OUT/baselines/$f-fleet.json" > /dev/null
  for mix in real-chat rag-enterprise reasoning agent-tools; do
    python -m ros.sim.run $COMMON ${FLEET[$f]} --mix data/workloads/gpu-test-holdout/mixes.json:$mix \
      --methods round-robin least-outstanding ro-s --out "$OUT/mixes/$f-$mix.json" > /dev/null
  done
  echo "$f done"
done
echo "wrote $OUT"
