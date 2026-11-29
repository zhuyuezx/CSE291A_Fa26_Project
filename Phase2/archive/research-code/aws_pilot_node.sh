#!/usr/bin/env bash
set -euo pipefail
cd "$HOME/cse291a-pilot"
mkdir -p results

case ${1:?Choose router, worker, or measure} in
  router|worker)
    sudo -n cloud-init status --wait
    sudo -n apt-get -q update
    sudo -n env DEBIAN_FRONTEND=noninteractive apt-get -qy install curl libgomp1 libssl3t64 python3-venv
    python3 -m venv .measure
    .measure/bin/python -m pip --disable-pip-version-check install requests psutil matplotlib
    uname -a >results/host.txt
    lscpu >>results/host.txt
    if [[ $1 == worker ]]; then
      ip=${2:?Worker private IP required}
      nohup bash Phase2/start_endpoint.sh "$ip" 8081 4 >results/llama.log 2>&1 </dev/null &
      pid=$!
      for ((i = 0; i < 140; i++)); do
        if curl --silent --fail --max-time 2 "http://$ip:8081/health" >/dev/null; then break; fi
        if ! kill -0 "$pid" 2>/dev/null; then cat results/llama.log; exit 1; fi
        sleep 2
      done
      curl --silent --show-error --fail --max-time 3 "http://$ip:8081/health"
      nohup .measure/bin/python Phase2/probe.py serve --host "$ip" --port 8082 --pid "$pid" \
        >results/probe.log 2>&1 </dev/null &
    fi
    ;;
  measure)
    arm=${2:?Arm private IP required}
    x86=${3:?x86 private IP required}
    py=.measure/bin/python
    endpoints=(--endpoint "arm=http://$arm:8081" --endpoint "x86=http://$x86:8081")
    "$py" Phase2/pilot.py profile "${endpoints[@]}" --reps 3 --out results/profile.json
    "$py" Phase2/pilot.py grid "${endpoints[@]}" --reps 3 --seed 13 --out results/grid.json
    for name in arm x86; do
      ip=$arm
      if [[ $name == x86 ]]; then ip=$x86; fi
      "$py" Phase2/probe.py transfer --url "http://$ip:8082" --reps 5 --out "results/$name-transfer.json"
      "$py" Phase2/probe.py memory --url "http://$ip:8082" --reps 5 --out "results/$name-idle-memory.json"
    done
    background=$("$py" -c 'import json; p=json.load(open("results/profile.json")); print(min(p, key=lambda k: p[k]["service_s"]["short"]))')
    if ! "$py" Phase2/crossover.py --profile results/profile.json --background "$background" \
      --workload short decode --fractions 0 0.7 --reps 2 --out results/crossover.json; then
      echo 'Crossover returned an error or an ineligible pair. Check crossover.json and the measurement log.' >&2
    fi
    "$py" Phase2/capacity.py --profile results/profile.json --mix 4 3 3 \
      --reps 2 --seed 31 --out results/capacity.json
    rate=$("$py" -c 'import json; p=json.load(open("results/capacity.json")); print(.8*p["sum_isolated_serial_rps"])')
    deadline=$("$py" -c 'import json; p=json.load(open("results/profile.json")); s=[v["service_s"] for v in p.values()]; print(2*max(min(t[k] for t in s) for k in s[0]))')
    "$py" Phase2/live_pilot.py --profile results/profile.json --out-dir results/live \
      --n 16 --reps 2 --seed 13 --deadline "$deadline" --mix 4 3 3 \
      --patterns poisson bursty --rate "$rate" --match-trace-rate --audit-routing \
      --policies ect-sparse ect-dense ect-dense-control
    ;;
  *) echo "Unknown node mode: $1" >&2; exit 2 ;;
esac
