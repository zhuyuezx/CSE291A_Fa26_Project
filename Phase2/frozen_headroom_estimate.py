"""Describe the frozen trace's train-model no-queue service floor.

This is conditional on predicted output length and hardware rates. It is not
a feasible schedule or a lower bound on unknown true service times.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from fit_queue_prior import demands_for, read_pool
from online_experiment import write_json


def estimate(plan_path, model_path, data, out):
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    model = json.loads(model_path.read_text(encoding="utf-8"))
    if len(plan["requests"]) != 1000:
        raise ValueError("Expected the complete frozen test plan")
    keys = [row["id"] for row in plan["requests"]]
    if len(set(keys)) != len(keys):
        raise ValueError("Test request IDs must be unique")
    metadata = read_pool(data, "test")
    demand = demands_for(keys, metadata, model["output_model"])
    hardware = model["hardware"]
    workers = ("C1", "C2", "C3")
    service = np.array([[demand[key].inputs / hardware[w]["prefill_tps"] +
                         demand[key].output / hardware[w]["decode_tps"] +
                         hardware[w]["health_rtt_s"] for w in workers]
                        for key in keys])
    fastest = np.min(service, axis=1)
    sensitivity = []
    for output_factor in (.75, 1., 1.25):
        for rate_factor in (.8, 1., 1.2):
            scenario = np.array([[
                demand[key].inputs / (hardware[w]["prefill_tps"] * rate_factor) +
                min(demand[key].cap, demand[key].output * output_factor) /
                (hardware[w]["decode_tps"] * rate_factor) +
                hardware[w]["health_rtt_s"]
                for w in workers] for key in keys])
            sensitivity.append({"output_length_factor": output_factor,
                                "worker_throughput_factor": rate_factor,
                                "predicted_noqueue_p95_s": float(np.quantile(
                                    np.min(scenario, axis=1), .95))})
    result = {
        "interpretation": "No-queue floor conditional on train-only predicted output lengths and frozen hardware rates; ignores capacity and prediction error; not a feasible or true-service bound",
        "plan_sha256": hashlib.sha256(plan_path.read_bytes()).hexdigest(),
        "model_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
        "request_count": len(keys),
        "predicted_min_service_p95_s": float(np.quantile(fastest, .95)),
        "predicted_min_service_p99_s": float(np.quantile(fastest, .99)),
        "predicted_min_service_mean_s": float(fastest.mean()),
        "per_worker_predicted_service_p95_s": {
            w: float(np.quantile(service[:, j], .95)) for j, w in enumerate(workers)},
        "assumed_factor_sensitivity": sensitivity,
        "sensitivity_note": "Factors are illustrative correlated shifts, not estimated probabilities or a confidence interval; output lengths are capped by each request's max_tokens",
    }
    write_json(out, result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(estimate(args.plan, args.model, args.data, args.out))
