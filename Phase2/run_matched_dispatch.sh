#!/usr/bin/env bash
set -euo pipefail
umask 077

stage=${1:?Usage: run_matched_dispatch.sh check|collect|replay RUN_DIRECTORY}
cd -- "${2:?Supply a separate result directory}"
python=/opt/fleet/venv/bin/python
source_dir=$PWD/source/Phase2
prior=$HOME/fengfei-prior-v2-20261122/source/models/phase2
train_data=$HOME/fengfei-prior-v2-20261122/source/Phase2/data/workloads
original=$HOME/fengfei-dispatch-400-20261124/source/models/phase2
data=$original/workloads-expanded
plan=$original/fengfei-dispatch-400-20261124/plan.json
workers=(--endpoint C1=http://172.31.61.18:8080
         --endpoint C2=http://172.31.41.144:8080
         --endpoint C3=http://172.31.55.63:8080)
anchors=(--anchor "$prior/fengfei-prior-4cpu-20261122/anchors-c1-c2.json"
         --anchor "$prior/fengfei-cpu-comparison-20261122/results/calibration/anchors-c3-c4.json")
excluded=$prior/fengfei-prior-4cpu-20261122/results/train-plan.json

export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1

status() {
  printf '%s\n' "$1" > status.next
  mv -f -- status.next status.txt
}

check() {
  command -v fleet-run >/dev/null
  test -x "$python"
  test -s "$plan"
  test -s "$data/pool.jsonl"
  test -s "$train_data/pool.jsonl"
  test -s "$train_data/mixes.json"
  test -s "$excluded"
  test -s "${anchors[1]}"
  test -s "${anchors[3]}"
  "$python" "$source_dir/dispatch_benchmark.py" preflight --help >/dev/null
  "$python" "$source_dir/queue_aware_prior.py" --help >/dev/null
  "$python" "$source_dir/dispatch_live_candidate.py" run --help >/dev/null
}

check
if [[ $stage == check ]]; then
  printf '%s\n' 'Training data, frozen plan, and runner imports verified.'
  exit 0
fi

exec 7>matched-driver.lock
flock -n 7 || { echo 'This comparison already has a running driver' >&2; exit 1; }
trap 'status "failed:$stage"' ERR

case $stage in
  collect)
    status preflight
    fleet-run --wait fengfei-matched-preflight "$python" "$source_dir/dispatch_benchmark.py" \
      preflight "${workers[@]}" --out preflight.json
    status collecting
    fleet-run --wait fengfei-matched-collection "$python" "$source_dir/queue_aware_prior.py" \
      "${workers[@]}" "${anchors[@]}" --data "$train_data" --exclude-plan "$excluded" \
      --disable-thinking --out training
    tar -czf training.tar.gz.part preflight.json training
    mv -f -- training.tar.gz.part training.tar.gz
    status ready_for_local_fit
    ;;
  replay)
    test -s training/observations.json
    test -s baseline-models.json
    test -s candidate-models.json
    common=(--data "$data" --plan "$plan" --models "$PWD/baseline-models.json" "${workers[@]}")
    for policy in ect fifo round-robin goodserve-dispatch lodestar-ttft freshness-risk; do
      status "baseline:$policy"
      fleet-run --wait "fengfei-matched-$policy" "$python" "$source_dir/dispatch_benchmark.py" \
        run "${common[@]}" --out "$PWD/results" --policies "$policy"
    done
    status candidates
    fleet-run --wait fengfei-matched-candidates "$python" "$source_dir/dispatch_live_candidate.py" \
      run "${common[@]}" --candidate-models "$PWD/candidate-models.json" \
      --reference-manifest "$PWD/results/experiment.json" --out "$PWD/candidate-results"
    status complete
    ;;
  *) echo "Unknown stage: $stage" >&2; exit 2 ;;
esac
