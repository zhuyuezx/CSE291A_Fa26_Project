"""Post hoc feasible headroom search on the frozen 1,000-request CPU trace.

Counterfactual service is constructed from ECT's observed output lengths and
train-measured worker throughput. It is a diagnostic, not an online policy,
and its schedules have impossible future knowledge. No result is used to fit
the already frozen primary method.
"""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import median

import numpy as np

from online_experiment import write_json
from oracle_search import WORKERS, evaluate, p95, run


POLICIES = {
    "ect": "main-baselines/ect",
    "fifo": "main-baselines/fifo",
    "prior": "main-capability/tail-capability-prior",
    "online": "main-capability/tail-capability-online",
    "goodserve": "main-baselines/goodserve-dispatch",
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rows(root, folder, plan):
    result = read(root / folder / "result.json")
    requests = read(root / folder / result["attempt"] / "requests.json")["requests"]
    if (len(requests) != len(plan["requests"]) or
            result["overall"]["successful"] != len(requests) or
            any((record["request_id"], record["workload"]) !=
                (index, item["id"]) for index, (record, item) in
                enumerate(zip(requests, plan["requests"])))):
        raise ValueError(f"Incomplete or unmatched physical run: {folder}")
    return requests


def analyze(plan_path, model_path, eval_root, iterations, warm_starts=()):
    plan, model = read(plan_path), read(model_path)
    if len(plan["requests"]) != 1000:
        raise ValueError("Expected the full frozen 1,000-request plan")
    records = {name: rows(eval_root, folder, plan)
               for name, folder in POLICIES.items()}
    hardware = model["hardware"]
    source = records["ect"]
    service = [[r["prompt_tokens"] / hardware[w]["prefill_tps"] +
                r["output_tokens"] / hardware[w]["decode_tps"] +
                hardware[w]["health_rtt_s"] for w in WORKERS]
               for r in source]
    arrivals = [item["arrival_s"] for item in plan["requests"]]
    routes = {name: [WORKERS.index(r["endpoint"]) for r in run_rows]
              for name, run_rows in records.items()}
    modeled = {name: evaluate(route, arrivals, service)
               for name, route in routes.items()}
    physical = {name: {
        "p95_s": p95([r["turnaround_s"] for r in run_rows]),
        "mean_s": float(np.mean([r["turnaround_s"] for r in run_rows]))}
        for name, run_rows in records.items()}
    for field in ("p95_s", "mean_s"):
        if abs(modeled["ect"][field] / physical["ect"][field] - 1) > .05:
            raise ValueError("ECT service-matrix replay differs by over 5%")
    floor_range = {}
    for name in ("ect", "fifo", "prior", "online"):
        matrix = [[r["prompt_tokens"] / hardware[w]["prefill_tps"] +
                   r["output_tokens"] / hardware[w]["decode_tps"] +
                   hardware[w]["health_rtt_s"] for w in WORKERS]
                  for r in records[name]]
        floor_range[name] = p95([min(row) for row in matrix])
    starts = [routes[name] for name in ("ect", "prior", "goodserve")]
    for warm_start in warm_starts:
        previous = read(warm_start)
        if (previous["plan_sha256"] != hashlib.sha256(plan_path.read_bytes()).hexdigest()
                or previous["model_sha256"] != hashlib.sha256(model_path.read_bytes()).hexdigest()):
            raise ValueError("Warm-start result belongs to another trace or model")
        starts.extend([[WORKERS.index(worker) for worker in previous[key]["routes"]]
                       for key in ("free_hindsight", "guarded_hindsight")])
    free, free_history = run(plan, service, starts, modeled["ect"], iterations,
                             constrained=False)
    guarded, guarded_history = run(plan, service, starts, modeled["ect"],
                                   iterations, constrained=True, tail_guard=True)
    return {
        "scope": "Post hoc 1,000-request diagnostic with ECT-run output lengths held fixed for every counterfactual worker; future-known schedules and train-measured hardware; not an attainable online guarantee or exact optimum",
        "plan_sha256": hashlib.sha256(plan_path.read_bytes()).hexdigest(),
        "model_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
        "service_assumptions": {
            "output_source": "ECT physical run; fixed across all counterfactual routes",
            "input_source": "recorded prompt tokens",
            "worker_rates": "train-measured prefill/decode throughput and RTT",
            "single_slot_fifo": True,
            "ignored": ["counterfactual response-text and token-count changes",
                        "time-varying worker throughput", "routing network overhead"],
        },
        "iterations_per_restart": iterations,
        "warm_start_sha256": [hashlib.sha256(path.read_bytes()).hexdigest()
                              for path in warm_starts],
        "physical": physical,
        "modeled_on_ect_fixed_outputs": {
            name: {key: value for key, value in row.items() if key != "response"}
            for name, row in modeled.items()},
        "noqueue_p95_by_observed_output_source_s": floor_range,
        "chosen_worker_service_ratio_median": {
            w: median((r["prefill_ms"] + r["decode_ms"]) / 1000 /
                      service[i][j] for i, r in enumerate(source)
                      if routes["ect"][i] == j)
            for j, w in enumerate(WORKERS)},
        "free_hindsight": free,
        "guarded_hindsight": guarded,
        "free_search_history": free_history,
        "guarded_search_history": guarded_history,
        "guard_definition": "modeled ECT SLO misses, mean, p99, and slowest 20 mean not worsened",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--eval-root", type=Path, required=True)
    parser.add_argument("--iterations", type=int, default=6000)
    parser.add_argument("--warm-start", type=Path, action="append", default=[])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = analyze(args.plan, args.model, args.eval_root,
                     args.iterations, args.warm_start)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.out, result)
    print(json.dumps({
        "physical_ect_p95_s": result["physical"]["ect"]["p95_s"],
        "modeled_ect_p95_s": result["modeled_on_ect_fixed_outputs"]["ect"]["p95_s"],
        "noqueue_floor_p95_s": result["noqueue_p95_by_observed_output_source_s"]["ect"],
        "free_hindsight_p95_s": result["free_hindsight"]["p95_s"],
        "guarded_hindsight_p95_s": result["guarded_hindsight"]["p95_s"],
    }, indent=2))
