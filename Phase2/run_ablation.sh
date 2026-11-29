#!/usr/bin/env bash
cd "/c/Users/28185/VSCodeProjects/CSE291A_Fa26_Project/Phase2"
export PYTHONUTF8=1
common="--old-measurements ../models/phase2/fengfei-dispatch-400-20261124-matched/training --new-plan ../models/phase2/fengfei-prior-1000-20261125/plan.json --new-root ../models/phase2/fengfei-prior-1000-20261125/collection --data ../models/phase2/workloads-expanded --models ../models/phase2/fengfei-prior-1000-20261125/tail-risk-crossfold-train-only.json --oof ../models/phase2/length-extension-20261127/preds-embed-all-ridge.json --seeds 1171 1181 --methods ectE ectS roE rog roS4 roS4m1 roS4m1_or"
CPU="--device C1=cpu:C1 --device C2=cpu:C2 --device C3=cpu:C3"; GPU="--device T4=../models/phase2/gpu-prior-20261127/g4dn-requests.jsonl --device L4A=../models/phase2/gpu-prior-20261127/g6f-requests.jsonl --device L4B=../models/phase2/gpu-prior-20261127/g6fxl-requests.jsonl"; MIX="--device C2=cpu:C2 --device C3=cpu:C3 --device T4=../models/phase2/gpu-prior-20261127/g4dn-requests.jsonl"
python rox2_dev.py $common $CPU --scenarios fixed join leave --out ../models/phase2/fengfei-prior-1000-20261125/abl-cpu.json > ../models/phase2/fengfei-prior-1000-20261125/abl-cpu.log 2>&1 && echo cpu
python rox2_dev.py $common $GPU --scenarios fixed join leave --out ../models/phase2/fengfei-prior-1000-20261125/abl-gpu.json > ../models/phase2/fengfei-prior-1000-20261125/abl-gpu.log 2>&1 && echo gpu
python rox2_dev.py $common $MIX --scenarios fixed join leave --out ../models/phase2/fengfei-prior-1000-20261125/abl-mixed.json > ../models/phase2/fengfei-prior-1000-20261125/abl-mixed.log 2>&1 && echo mixed
python rox2_dev.py $common $GPU --scenarios join leave --churn-slot 2 --leave-rate-factor 1.0 --out ../models/phase2/fengfei-prior-1000-20261125/abl-slow-gpu.json > ../models/phase2/fengfei-prior-1000-20261125/abl-slow-gpu.log 2>&1 && echo slowgpu
python rox2_dev.py $common $MIX --scenarios join leave --churn-slot 1 --leave-rate-factor 1.0 --out ../models/phase2/fengfei-prior-1000-20261125/abl-slow-mixed.json > ../models/phase2/fengfei-prior-1000-20261125/abl-slow-mixed.log 2>&1 && echo slowmixed
echo ABLATION_DONE
